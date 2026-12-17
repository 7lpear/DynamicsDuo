"""Run interactive pick and place on the real SO-101 follower.

The grasp check reads the follower gripper encoder. Thresholds come from the
B2 lelab recordings (gripper.pos, 0 = closed): a cube stops the follower at
5.0-7.3 while an empty close reaches 1.8-3.1. When a full close command ends
empty, the remaining chunk is dropped and the policy restarts from the
current pose with fresh camera images, up to --retries times.

Run with the LeLab Python environment:
    ~/.local/share/uv/tools/lelab/bin/python act_pick_and_place_test.py
Enter a cell from A1 to C3 for each rollout. Enter q or press Ctrl+C to exit.
SmolVLA also needs transformers and num2words in that environment.
"""

import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import urlopen

from label_cells import TASK, goal_xy

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
GRIPPER = "gripper.pos"
STATE = "observation.state"
DEFAULT_POLICY = Path(__file__).resolve().parent / "models/act/act_ttt_9cells_300k_20261216_224707"
TARGETS = tuple(column + row for column in "ABC" for row in "123")  # only cells the policy was trained on work
# Policies whose model skips an image key that is not in the batch.
MISSING_CAMERAS_OK = {"smolvla"}
DEFAULT_PROFILE = Path.home() / ".cache/huggingface/lerobot/robots/so-arm-101.json"
LELAB_URL = "http://127.0.0.1:8000"


class RealGraspMonitor:
    """Checks the first close of an attempt from follower gripper.pos (0 = closed, ~30 = open).

    Phases: approach -> verify_grasp -> grasp_inferred | inconclusive | failed (empty_grasp).
    """

    OPEN_POSITION = 12.      # the gripper must open this far before a close counts
    CLOSE_TARGET = 8.        # a command at or below this starts the check
    FULL_CLOSE_TARGET = 4.   # only commands this closed can tell a cube from nothing
    BLOCKED_POSITION = 4.6   # a cube stops the jaws at 5.0-7.3
    EMPTY_POSITION = 3.7     # empty jaws close to 1.8-3.1
    VERIFY_TIMEOUT_S = 1.
    STABLE_TICKS = 3
    SETTLED_SPEED = 3.       # gripper.pos per second
    SPEED_WINDOW = 5

    def __init__(self, initial_position, mode="stop"):
        if mode not in ("observe", "stop"):
            raise ValueError(f"Unsupported grasp guard mode: {mode}")
        self.mode = mode
        self.time = 0.
        self.initial_position = float(initial_position)
        self.phase = "approach"
        self.open_seen = self.initial_position >= self.OPEN_POSITION
        self.started = None
        self.stable = self.empty_ticks = 0
        self.failure = None
        self.events, self.samples = [], []
        self.history = deque(maxlen=self.SPEED_WINDOW + 1)

    @property
    def stopped(self):
        return self.mode == "stop" and self.failure is not None

    def event(self, name, **details):
        self.events.append(dict(time_s=self.time, event=name, **details))

    def speed(self, timestamp, position):
        """Gripper speed over a short window; one encoder step is too coarse at 30 Hz."""
        self.history.append((timestamp, position))
        (t0, p0), (t1, p1) = self.history[0], self.history[-1]
        return (p1 - p0) / (t1 - t0) if t1 > t0 else 0.

    def before_command(self, timestamp, position, target):
        self.time = float(timestamp)
        if self.phase == "approach" and not self.open_seen and position >= self.OPEN_POSITION:
            self.open_seen = True
            self.event("open_confirmed")
        if self.phase == "approach" and self.open_seen and target <= self.CLOSE_TARGET:
            self.started = self.time
            self.phase = "verify_grasp"
            self.event("close_detected")

    def observe_sample(self, timestamp, position, speed, target):
        now = self.time = float(timestamp)
        if self.phase == "verify_grasp":
            settled = abs(speed) < self.SETTLED_SPEED
            closing = target <= self.FULL_CLOSE_TARGET
            blocked = closing and position >= self.BLOCKED_POSITION
            empty = closing and position <= self.EMPTY_POSITION
            self.stable = self.stable + 1 if settled and blocked else 0
            self.empty_ticks = self.empty_ticks + 1 if settled and empty else 0
            if self.stable >= self.STABLE_TICKS:
                self.phase = "grasp_inferred"
                self.event("grasp_inferred", gripper_position=float(position))
            elif now - self.started >= self.VERIFY_TIMEOUT_S:
                if self.empty_ticks >= self.STABLE_TICKS:
                    self.failure, self.phase = "empty_grasp", "failed"
                    self.event("empty_grasp", gripper_position=float(position))
                else:
                    self.phase = "inconclusive"
                    self.event("grasp_inconclusive", gripper_position=float(position))
        self.samples.append(dict(time_s=now, phase=self.phase, gripper_position=float(position),
                                 gripper_speed=float(speed), gripper_target=float(target)))

    def finish(self, budget_exhausted):
        if self.phase == "verify_grasp":
            self.phase = "inconclusive"
            self.event("attempt_ended_during_verification")
        elif self.phase == "approach":
            self.event("no_close_detected")
        return dict(mode=self.mode, phase=self.phase, failure=self.failure, stopped=self.stopped,
                    initial_gripper_position=self.initial_position, executed_frames=len(self.samples),
                    budget_exhausted=budget_exhausted, events=self.events, samples=self.samples,
                    thresholds=dict(open_position=self.OPEN_POSITION, close_target=self.CLOSE_TARGET,
                                    full_close_target=self.FULL_CLOSE_TARGET,
                                    blocked_position=self.BLOCKED_POSITION,
                                    empty_position=self.EMPTY_POSITION,
                                    verify_timeout_s=self.VERIFY_TIMEOUT_S, stable_ticks=self.STABLE_TICKS,
                                    settled_speed=self.SETTLED_SPEED))


def replay(positions, targets, fps, mode="stop"):
    """Run the monitor over recorded gripper.pos observations and commands."""
    monitor = RealGraspMonitor(positions[0], mode)
    for k in range(len(targets) - 1):
        monitor.before_command(k / fps, positions[k], targets[k])
        now = (k + 1) / fps
        monitor.observe_sample(now, positions[k + 1], monitor.speed(now, positions[k + 1]), targets[k])
        if monitor.failure:
            break
    return monitor.finish(budget_exhausted=False)


def run(robot, policy, *, fps, attempt_frames, retries, guard="retry",
        clock=time.monotonic, sleep=time.sleep, log=print, check_stop=None):
    """Drive the robot at fps; restart the policy after each empty grasp.

    robot: get_observation() -> dict with "gripper.pos"; send_action(dict).
    policy: reset(); act(observation) -> dict of joint targets.
    """
    def new_monitor(position):
        return None if guard == "off" else RealGraspMonitor(position, "observe" if guard == "observe" else "stop")

    attempts, retry, frame = [], 0, 0
    start = deadline = clock()
    observation = robot.get_observation()
    monitor, target, phase = new_monitor(observation[GRIPPER]), None, None
    policy.reset()
    log(f"attempt 1/{retries + 1}")
    while True:
        if check_stop is not None:
            check_stop()
        now = clock() - start
        position = observation[GRIPPER]
        if monitor and target is not None:
            monitor.observe_sample(now, position, monitor.speed(now, position), target)
            if monitor.phase != phase:
                phase = monitor.phase
                if phase in ("grasp_inferred", "inconclusive", "failed"):
                    log(f"  {now:5.1f}s gripper {position:.1f} -> {monitor.failure or phase}")
        if monitor and monitor.stopped:
            attempts.append(monitor.finish(budget_exhausted=False))
            if retry >= retries:
                log(f"empty grasp: no retries left ({retries}); holding the current pose")
                break
            retry += 1
            log(f"empty grasp: retry {retry}/{retries} from the current pose")
            policy.reset()
            monitor, target, phase, frame = new_monitor(position), None, None, 0
        if frame >= attempt_frames:
            if monitor:
                attempts.append(monitor.finish(budget_exhausted=True))
            break
        action = policy.act(observation)
        if check_stop is not None:
            check_stop()
        target = action[GRIPPER]
        if monitor:
            monitor.before_command(now, position, target)
        robot.send_action(action)
        frame += 1
        # After a slow inference tick, restart the 1/fps spacing instead of
        # sending the backlog of actions back to back.
        deadline = max(deadline + 1 / fps, clock())
        sleep(max(0., deadline - clock()))
        observation = robot.get_observation()
    grasped = bool(attempts) and attempts[-1]["phase"] == "grasp_inferred"
    return dict(retries_used=retry, retries_allowed=retries, grasped=grasped,
                stopped_on_empty_grasp=bool(attempts) and attempts[-1]["failure"] == "empty_grasp",
                attempts=attempts)


def joint_positions(observation):
    return {f"{joint}.pos": float(observation[f"{joint}.pos"]) for joint in JOINTS}


def return_to(robot, target, seconds=3., fps=50., clock=time.monotonic, sleep=time.sleep,
              check_stop=None):
    """Move every joint along a straight line in joint space to target over seconds."""
    current = joint_positions(robot.get_observation())
    steps = max(round(seconds * fps), 1)
    start = clock()
    for step in range(1, steps + 1):
        if check_stop is not None:
            check_stop()
        t = step / steps
        robot.send_action({key: current[key] * (1 - t) + target[key] * t for key in target})
        sleep(max(0., start + step / fps - clock()))


class ChunkPolicy:
    """ACT or SmolVLA inference with lerobot's own observation and action conversion."""

    def __init__(self, path, device, task="", available_cameras=None, target=None):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.device = torch.device(device)
        config = PreTrainedConfig.from_pretrained(path)
        if config.type not in ("act", "smolvla"):
            raise ValueError(f"Expected an ACT or SmolVLA checkpoint, got {config.type}")
        self.goal = goal_values(config.type, config.robot_state_feature, target)
        config.device = device
        if config.type == "act":
            config.pretrained_backbone_weights = None  # the checkpoint holds the trained backbone
        self.config, self.task = config, task
        self.cameras, self.skipped_cameras = select_cameras(
            config.type, [key.removeprefix("observation.images.") for key in config.image_features],
            available_cameras)
        self.policy = get_policy_class(config.type).from_pretrained(path, config=config).eval()
        self.pre, self.post = make_pre_post_processors(
            config, pretrained_path=str(path),
            preprocessor_overrides={"device_processor": {"device": device}})

    def reset(self):
        self.policy.reset()

    def set_target(self, target, task):
        self.goal = goal_values(self.config.type, self.config.robot_state_feature, target)
        self.task = task

    def act(self, observation):
        from lerobot.common.control_utils import predict_action
        import numpy as np

        joints = [observation[f"{joint}.pos"] for joint in JOINTS]
        frame = {STATE: np.array([*joints, *self.goal], dtype=np.float32)}
        for camera in self.cameras:
            frame[f"observation.images.{camera}"] = observation[camera]
        action = predict_action(frame, self.policy, self.device, self.pre, self.post,
                                use_amp=False, task=self.task, robot_type="so_follower")
        values = action.reshape(-1).tolist()
        if len(values) != len(JOINTS) or not all(v == v and abs(v) < 1e4 for v in values):
            raise ValueError(f"Invalid policy action: {values}")
        return {f"{joint}.pos": value for joint, value in zip(JOINTS, values)}


def goal_values(policy_type, state_feature, target):
    """Values label_cells.py appended after the joints, or () for a joints-only policy."""
    size = state_feature.shape[0] if state_feature is not None else 0
    if size == len(JOINTS) + 2:
        if target is None:
            raise ValueError("This policy was trained on several cells. Choose one with --target")
        return goal_xy(target)
    if size != len(JOINTS):
        raise ValueError(f"Expected 6 joint values, or 8 with the goal, as observation.state; got {size}")
    if target is not None and policy_type == "act":
        raise ValueError("This ACT policy has no goal input, so it would ignore --target")
    return ()


def select_cameras(policy_type, wanted, available):
    """Cameras to open; SmolVLA may skip ones the rig lacks, as in training without them."""
    if available is None:
        return list(wanted), []
    missing = [name for name in wanted if name not in available]
    if missing and policy_type not in MISSING_CAMERAS_OK:
        raise ValueError(f"Cameras {missing} are missing from the lelab robot profile")
    present = [name for name in wanted if name in available]
    if not present:
        raise ValueError("None of the policy cameras are in the lelab robot profile")
    return present, missing


def resolve_policy(source):
    path = Path(source).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(str(source), repo_type="model"))


def lelab_busy(url=LELAB_URL):
    """Return the lelab activity that is driving the follower, if any."""
    for name in ("teleoperation", "recording", "replay", "inference", "calibration"):
        try:
            with urlopen(f"{url}/{name}-status", timeout=2) as response:
                status = json.load(response)
        except (URLError, OSError, ValueError):
            return None  # lelab is not running
        if status.get(f"{name}_active") or status.get("active"):
            return name
    try:
        with urlopen(f"{url}/cell-placement/status", timeout=2) as response:
            if json.load(response).get("active"):
                return "cell placement"
    except (URLError, OSError, ValueError):
        pass
    return None


def make_robot(profile, port, robot_id, cameras, hold_torque, max_relative_target):
    from lerobot.cameras.configs import Cv2Backends, Cv2Rotation
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    by_name = {camera["name"]: camera for camera in profile.get("cameras", [])}
    configs = {}
    for name in cameras:
        if name not in by_name:
            raise ValueError(f"Camera {name} is missing from the lelab robot profile")
        camera = by_name[name]
        configs[name] = OpenCVCameraConfig(
            index_or_path=camera["camera_index"], fps=camera["fps"], width=camera["width"],
            height=camera["height"], fourcc=camera.get("fourcc"),
            rotation=Cv2Rotation(-90 if camera.get("rotation") == 270 else camera.get("rotation", 0)),
            backend=Cv2Backends[camera.get("backend", "ANY")])
    return SO101Follower(SO101FollowerConfig(
        port=port, id=robot_id, cameras=configs, use_degrees=True,
        disable_torque_on_disconnect=not hold_torque, max_relative_target=max_relative_target))


def read_target():
    while True:
        try:
            target = input("Target cell [A1-C3, q to quit]: ").strip().upper()
        except EOFError:
            return None
        if target in {"Q", "QUIT", "EXIT"}:
            return None
        if target in TARGETS:
            return target
        print("Enter a cell from A1 to C3.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default=str(DEFAULT_POLICY), help="Local pretrained_model folder or Hugging Face repo id")
    parser.add_argument("--target", type=str.upper, choices=TARGETS, help="First cell to fill before prompting")
    parser.add_argument("--task", help="Instruction for SmolVLA (default: the recorded sentence; ACT ignores it)")
    parser.add_argument("--retries", type=int, default=3, help="Retries after an empty grasp (default: 3)")
    parser.add_argument("--attempt-seconds", type=float, default=25., help="Time budget per attempt (default: 25)")
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--grasp-guard", choices=("retry", "observe", "off"), default="retry",
                        help="observe logs grasp checks without retrying")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="lelab robot profile JSON")
    parser.add_argument("--port", help="Follower serial port (default: from the lelab profile)")
    parser.add_argument("--max-relative-target", type=float, help="Limit each joint step, in degrees")
    parser.add_argument("--return-seconds", type=float, default=4.,
                        help="Time to move back to the starting pose after each rollout (default: 4)")
    parser.add_argument("--no-return", action="store_true", help="Stay where each rollout ends")
    parser.add_argument("--release-torque", action="store_true",
                        help="Turn the motors off at the end (default: hold the last pose)")
    parser.add_argument("--out", type=Path, help="Result folder (default: outputs/real_act/<time>)")
    args = parser.parse_args(argv)
    if args.retries < 0 or args.attempt_seconds <= 0 or args.fps <= 0 or args.return_seconds <= 0:
        parser.error("--retries must be >= 0; --attempt-seconds, --fps and --return-seconds > 0")

    busy = lelab_busy()
    if busy:
        parser.error(f"lelab {busy} is driving the follower. Stop it in lelab first.")
    profile = json.loads(args.profile.read_text())
    port = args.port or profile["follower_port"]
    robot_id = Path(profile["follower_config"]).stem

    import torch
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment. Use the lelab tool Python or --device cpu.")
    policy_path = resolve_policy(args.policy)
    print(f"policy {policy_path} on {device}")
    profile_cameras = [camera["name"] for camera in profile.get("cameras", [])]
    try:
        target = args.target or read_target()
    except KeyboardInterrupt:
        print("\nstopped by Ctrl+C")
        return 0
    if target is None:
        return 0
    task = args.task or TASK.format(target)
    try:
        policy = ChunkPolicy(policy_path, device, task, profile_cameras, target)
    except ValueError as error:
        parser.error(str(error))
    if policy.skipped_cameras:
        print(f"{policy.config.type} skips cameras {policy.skipped_cameras}, which the rig does not have")
    robot = make_robot(profile, port, robot_id, policy.cameras, not args.release_torque, args.max_relative_target)
    out = args.out or Path("outputs/real_act") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)

    print(f"{policy.config.type} on follower {port} ({robot_id}), cameras {policy.cameras}; Ctrl+C stops")
    robot.connect()
    try:
        home = joint_positions(robot.get_observation())
        sequence = 1
        while target is not None:
            task = args.task or TASK.format(target)
            policy.set_target(target, task)
            result_path = out / f"{sequence:03d}_{target}.json"
            result = dict(policy=str(policy_path), policy_type=policy.config.type, task=task,
                          target=target, device=device, port=port, robot_id=robot_id,
                          fps=args.fps, attempt_seconds=args.attempt_seconds, grasp_guard=args.grasp_guard,
                          initial_position=joint_positions(robot.get_observation()))
            print(f"running pick and place for {target}")
            try:
                result.update(run(robot, policy, fps=args.fps,
                                  attempt_frames=max(1, round(args.attempt_seconds * args.fps)),
                                  retries=args.retries, guard=args.grasp_guard))
                if not args.no_return:
                    result["returned_to_initial_position"] = False
                    print(f"returning to the session starting pose over {args.return_seconds:g}s")
                    return_to(robot, home, args.return_seconds)
                    result["returned_to_initial_position"] = True
            except KeyboardInterrupt:
                result["interrupted"] = True
                raise
            finally:
                result_path.write_text(json.dumps(result, indent=2, default=float))
            print(f"{target}: grasped={result['grasped']} retries_used={result['retries_used']} -> {result_path}")
            sequence += 1
            target = read_target()
    except KeyboardInterrupt:
        print("\nstopped by Ctrl+C")
    finally:
        robot.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
