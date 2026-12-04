"""Record, replay and score cube placements without connecting hardware."""

import argparse
import csv
from contextlib import ExitStack, contextmanager
from fractions import Fraction
import json
from math import isqrt
from pathlib import Path
import shutil
import time
from uuid import uuid4
import zlib

import mujoco
import numpy as np

from .control import CHANNELS, FPS, RecoveryTeacher, SampledTeacher, run_actions
from .game import BOARD_SIZE, CELLS, COLUMNS, Game, cells_for
from .scene import CAMERAS, DEFAULT_LAYOUT, DEFAULT_WORKCELL, board_cells, load_scene, set_play_view
from .scoring import PlacementJudge


HEIGHT, WIDTH = 480, 640
STATE_TYPE = mujoco.mjtState.mjSTATE_INTEGRATION


def goal_xy(target, cells=CELLS):
    size = isqrt(len(cells))
    row, col = divmod(cells.index(target), size)
    return np.array([col, row], dtype=float) * (2 / (size - 1)) - 1


def recorded_cells(scene):
    """Read the grid size, including 8x8 recordings made before it was saved."""
    return cells_for(scene.get("board_size", 8))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


@contextmanager
def new_run(destination):
    """Publish the whole batch together; existing recordings are never replaced."""
    if destination.exists():
        raise ValueError(f"Output already exists. Choose a new --out directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # An ordinary sibling inherits the workspace ACL on Windows. A Python
    # TemporaryDirectory would publish owner-only files after the rename.
    run = destination.with_name(f".{destination.name}-{uuid4().hex}.partial")
    run.mkdir()
    try:
        yield run
        run.rename(destination)
    finally:
        if run.exists() and run.resolve().parent == destination.parent.resolve():
            shutil.rmtree(run)


def shift_pickup_stone(model, data, xy_offset, yaw=0.):
    """Apply stone jitter, bounded by the pickup outline on the dual-C920e desk."""
    pose = data.joint("stone_free").qpos
    area_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "supply_area")
    if area_id >= 0:
        area = data.body(area_id)
        axes = area.xmat.reshape(3, 3)[:2, :2]
        edges = model.geom_bodyid == area.id
        sizes = model.geom_size[edges, :2]
        inside = (abs(model.geom_pos[edges, :2]) + sizes).max(axis=0) - 2 * sizes.min()
        cube_axes = data.geom("stone").xmat.reshape(3, 3)[:2, :2]
        cube_half = model.geom("stone").size[:2]
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        room = inside - abs(axes.T @ rot @ cube_axes) @ cube_half
        if np.any(room < 0):
            yaw = 0.
            room = inside - abs(axes.T @ cube_axes) @ cube_half
        start = axes.T @ (pose[:2] - area.xpos[:2])
        xy_offset = axes @ (np.clip(start + axes.T @ xy_offset, -room, room) - start)
    delta_quat = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    pose[:2] += xy_offset
    mujoco.mju_mulQuat(pose[3:], delta_quat, pose[3:].copy())
    return xy_offset


def initial_scene(run, occupied, *, seed=0, supply_mm=0., yaw_deg=0., arm_deg=0., recovery=None,
                  layout=DEFAULT_LAYOUT):
    if seed < 0 or not all(np.isfinite(x) and x >= 0 for x in (supply_mm, yaw_deg, arm_deg)):
        raise ValueError("Use a nonnegative seed and finite, nonnegative jitter limits.")
    if recovery not in (None, "offset", "displaced"):
        raise ValueError(f"Unknown recovery condition: {recovery}")
    workcell = DEFAULT_WORKCELL if layout == DEFAULT_LAYOUT else json.loads(
        layout.read_text(encoding="utf-8")
    )["workcell"]
    model, data = load_scene(layout=layout, occupied=occupied, stone_color="white")
    rng = np.random.default_rng(seed)
    xy_offset = rng.uniform(-supply_mm, supply_mm, 2)
    yaw = np.deg2rad(rng.uniform(-yaw_deg, yaw_deg))
    cube_pose = data.joint("stone_free").qpos
    shift_pickup_stone(model, data, xy_offset / 1000, yaw)
    arm_offset = rng.uniform(-arm_deg, arm_deg, 5)
    for name, delta in zip(CHANNELS[:-1], arm_offset, strict=True):
        joint = model.joint("follower_" + name)
        pos = data.joint("follower_" + name).qpos
        pos[:] = np.clip(pos + np.deg2rad(delta), *joint.range)
        data.ctrl[model.actuator("follower_" + name).id] = pos[0]
    mujoco.mj_forward(model, data)
    recovery_details = None
    if recovery is not None:
        # Synthetic missed-approach states, not recorded policy failures.
        nominal_xy = cube_pose[:2].copy()
        angle = rng.uniform(-np.pi, np.pi)
        offset = rng.uniform(.007, .011) * np.array([np.cos(angle), np.sin(angle)])
        if recovery == "displaced":
            offset = shift_pickup_stone(model, data, offset)
            approach_xy = nominal_xy
        else:
            approach_xy = nominal_xy + offset
        teacher = SampledTeacher(model, data)
        joints = teacher.pose(approach_xy, cube_pose[2] + rng.uniform(.018, .024))
        for name, value in zip(CHANNELS, np.r_[joints, .18], strict=True):
            data.joint("follower_" + name).qpos[:] = value
            data.ctrl[model.actuator("follower_" + name).id] = value
        mujoco.mj_forward(model, data)
        recovery_details = {"mode": recovery, "synthetic_initial_state": True,
                            "offset_xy_m": offset.tolist(), "initial_opening_rad": .18}
    state = np.empty(mujoco.mj_stateSize(model, STATE_TYPE))
    mujoco.mj_getState(model, data, state, STATE_TYPE)
    mujoco.mj_saveModel(model, str(run / "scene.mjb"))
    np.save(run / "initial_state.npy", state)
    write_json(run / "scene.json", {
        "format_version": 1, "mujoco": mujoco.__version__, "fps": FPS,
        "physics_timestep_s": model.opt.timestep, "interpolation": "linear",
        "channels": list(CHANNELS), "units": "rad", "cube_color": "white",
        "recovery": recovery_details,
        "seed": seed, "jitter_limits": {"supply_mm": supply_mm, "yaw_deg": yaw_deg, "arm_deg": arm_deg},
        "supply_jitter": "stone_only",
        "supply_pose_xyz_m_quat_wxyz": cube_pose.tolist(),
        "initial_joint_rad": [float(data.joint("follower_" + n).qpos[0]) for n in CHANNELS],
        "occupied": occupied, "cameras": list(CAMERAS), "image_size_wh": [WIDTH, HEIGHT],
        "board_size": BOARD_SIZE, "workcell": workcell,
        "goal_axes": [f"column A=-1 through {COLUMNS[-1]}=+1", f"row 1=-1 through {BOARD_SIZE}=+1"],
    })
    return model, state


def restore(model, state):
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, state, STATE_TYPE)
    mujoco.mj_forward(model, data)
    return data


class CameraRecorder:
    def __init__(self, model, data, directory, stack, prefix_cache=None):
        import av

        self.av = av
        self.data = data
        self.renderer = stack.enter_context(mujoco.Renderer(model, HEIGHT, WIDTH))
        self.model = model
        self.prefix_cache = prefix_cache
        self.videos = {}
        for camera in CAMERAS:
            video = stack.enter_context(av.open(str(directory / f"{camera}.mp4"), "w"))
            stream = video.add_stream("libx264", rate=FPS)
            stream.width, stream.height = WIDTH, HEIGHT
            stream.pix_fmt = "yuv420p"
            stream.options = {"preset": "veryfast", "crf": "17"}
            self.videos[camera] = video, stream
        self.times = []
        self.states = []
        self.actions = []

    def sample(self, tick, timestamp, state, action):
        self.times.append(timestamp)
        self.states.append(state.copy())
        self.actions.append(action.copy())
        # The teacher follows the same pickup trajectory for every target in
        # one fixture. Reuse raw pixels only for bit-identical physics states.
        cacheable = self.prefix_cache is not None and tick < 112
        entry = None
        if cacheable:
            state_buffer = np.empty(mujoco.mj_stateSize(self.model, STATE_TYPE))
            mujoco.mj_getState(self.model, self.data, state_buffer, STATE_TYPE)
            state_key = state_buffer.tobytes()
            entry = self.prefix_cache.get(tick)
        pixels = {}
        for camera, (video, stream) in self.videos.items():
            if entry is not None and entry[0] == state_key:
                rgb = np.frombuffer(zlib.decompress(entry[1][camera]), np.uint8).reshape(HEIGHT, WIDTH, 3)
            else:
                self.renderer.update_scene(self.data, camera=camera)
                rgb = self.renderer.render()
                if cacheable and entry is None:
                    pixels[camera] = zlib.compress(rgb.tobytes(), level=1)
            frame = self.av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = tick, Fraction(1, FPS)
            for packet in stream.encode(frame):
                video.mux(packet)
        if cacheable and entry is None:
            self.prefix_cache[tick] = (state_key, pixels)

    def finish(self, directory, target):
        for video, stream in self.videos.values():
            for packet in stream.encode():
                video.mux(packet)
        np.savez_compressed(directory / "trajectory.npz", time_s=self.times,
                            state_rad=self.states, action_rad=self.actions,
                            goal_xy=np.tile(goal_xy(target, board_cells(self.model)), (len(self.times), 1)))


def record(run, model, initial, occupied, target, *, prefix_cache=None):
    with new_run(run / target) as directory:
        return record_episode(directory, model, initial, occupied, target, prefix_cache)


def record_episode(directory, model, initial, occupied, target, prefix_cache):
    data = restore(model, initial)
    scene = json.loads((directory.parent / "scene.json").read_text())
    teacher_class = RecoveryTeacher if scene.get("recovery") else SampledTeacher
    teacher = teacher_class(model, data)
    with ExitStack() as stack:
        recorder = CameraRecorder(model, data, directory, stack, prefix_cache)
        result = run_actions(model, data, target, occupied, teacher.motion_frames(target, "stone"),
                             on_sample=recorder.sample)
        recorder.finish(directory, target)
    write_json(directory / "episode.json", {
        "target": target, "frames": len(recorder.times), "duration_s": round(data.time, 6),
        "result": result,
    })
    print(f"{target}: {len(recorder.times)} frames, {result['status']}, {result['error_mm']} mm",
          flush=True)
    return result


def replay(directory, watch=False):
    root = directory.parent
    scene = json.loads((root / "scene.json").read_text(encoding="utf-8"))
    if (scene["format_version"], scene["fps"], scene["mujoco"]) != (1, FPS, mujoco.__version__):
        raise ValueError("Replay needs the recording's format, control rate and MuJoCo version.")
    episode = json.loads((directory / "episode.json").read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_binary_path(str(root / "scene.mjb"))
    initial = np.load(root / "initial_state.npy", allow_pickle=False)
    data = restore(model, initial)
    with np.load(directory / "trajectory.npz", allow_pickle=False) as trajectory:
        states, actions = trajectory["state_rad"], trajectory["action_rad"]
        times = trajectory["time_s"]
        goals = trajectory["goal_xy"]
    shape = (episode["frames"], len(CHANNELS))
    if (not shape[0] or states.shape != shape or actions.shape != shape or
            times.shape != (shape[0],) or
            not all(np.isfinite(x).all() for x in (times, states, actions))):
        raise ValueError("Invalid recorded trajectory dimensions or values.")
    if goals.shape != (shape[0], 2) or not np.all(goals == goal_xy(episode["target"], board_cells(model))):
        raise ValueError("The recorded goal labels do not match the episode target.")
    max_error = 0.
    max_time_error = 0.

    def compare(tick, timestamp, state, action):
        nonlocal max_error, max_time_error
        max_error = max(max_error, float(np.max(np.abs(states[tick] - state))))
        max_time_error = max(max_time_error, abs(times[tick] - timestamp))

    with ExitStack() as stack:
        sync = None
        if watch:
            from mujoco import viewer

            display = restore(model, initial)
            window = stack.enter_context(viewer.launch_passive(model, display))
            with window.lock():
                    set_play_view(window.cam)
            start = time.monotonic() - data.time

            def sync(timestamp):
                if not window.is_running():
                    raise ValueError("Replay window closed before the final frame.")
                with window.lock():
                    display.time = timestamp
                    display.qpos[:] = data.qpos
                    display.qvel[:] = data.qvel
                    display.ctrl[:] = data.ctrl
                    mujoco.mj_forward(model, display)
                window.sync()
                time.sleep(max(0., start + timestamp - time.monotonic()))

        result = run_actions(model, data, episode["target"], scene["occupied"], actions,
                             on_sample=compare, after_tick=sync)
    return {"matches_recording": result == episode["result"] and max_error < 1e-8 and max_time_error < 1e-9,
            "frames": len(actions), "max_state_error_rad": max_error,
            "max_time_error_s": max_time_error, "result": result,
            "seating": PlacementJudge(model, data).seating_details("stone")}


def sweep(run, model, initial, occupied):
    grid = []
    results = []
    for row in range(BOARD_SIZE):
        cells = CELLS[BOARD_SIZE * row:BOARD_SIZE * (row + 1)]
        statuses = []
        for target in cells:
            if target in occupied:
                statuses.append("occupied")
                continue
            data = restore(model, initial)
            teacher = SampledTeacher(model, data)
            result = run_actions(model, data, target, occupied, teacher.motion_frames(target, "stone"))
            results.append(result)
            statuses.append(result["status"])
        grid.append([row + 1, *statuses])
        print(f"Row {row + 1}: {' '.join(statuses)}", flush=True)
    with (run / "board.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row", *COLUMNS])
        writer.writerows(grid)
    with (run / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["target", "observed", "success", "status",
                                                  "lifted", "released", "error_mm", "displaced"])
        writer.writeheader()
        for result in results:
            writer.writerow({**result, "displaced": " ".join(result["displaced"])})
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("record", help="Record one white-cube episode per target")
    collect.add_argument("targets", nargs="+", metavar="CELL")
    evaluate = commands.add_parser("sweep", help="Score each unoccupied cell from the same state")
    for subparser in (collect, evaluate):
        subparser.add_argument("--out", type=Path, required=True, help="New output directory")
        subparser.add_argument("--moves", nargs="*", default=[], help="Existing stones, black first")
        subparser.add_argument("--seed", type=int, default=0)
        subparser.add_argument("--supply-mm", type=float, default=0., help="Maximum X/Y supply offset")
        subparser.add_argument("--yaw-deg", type=float, default=0., help="Maximum supply cube rotation")
        subparser.add_argument("--arm-deg", type=float, default=0., help="Maximum initial arm joint offset")
    player = commands.add_parser("replay", help="Run stored commands from the physical snapshot")
    player.add_argument("episode", type=Path)
    player.add_argument("--watch", action="store_true", help="Show replay in the MuJoCo viewer")
    args = parser.parse_args(argv)
    try:
        if args.command == "replay":
            report = replay(args.episode.resolve(), args.watch)
            print(json.dumps(report, indent=2))
            return int(not report["matches_recording"])
        game = Game(args.moves)
        if game.outcome:
            raise ValueError("Choose an unfinished board for placement trials.")
        if args.command == "record":
            targets = [game.validate(cell) for cell in args.targets]
            if len(targets) != len(set(targets)):
                raise ValueError("Use a separate batch for repeated targets.")
        with new_run(args.out) as run:
            model, initial = initial_scene(run, game.board, seed=args.seed, supply_mm=args.supply_mm,
                                          yaw_deg=args.yaw_deg, arm_deg=args.arm_deg)
            if args.command == "record":
                results = [record(run, model, initial, game.board, target) for target in targets]
            else:
                results = sweep(run, model, initial, game.board)
        successes = sum(result["success"] for result in results)
        print(f"{successes}/{len(results)} placed. Saved to {args.out}")
        return int(successes != len(results))
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
