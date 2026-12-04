"""Build resumable, scene-disjoint pilot and full ACT demonstration batches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
from hashlib import sha256
import filecmp
import os
from pathlib import Path

import mujoco
import numpy as np
import av

from .demos import CAMERAS, FPS, HEIGHT, WIDTH, initial_scene, new_run, record, replay, write_json
from .game import BOARD_SIZE, CELLS
from .scene import DEFAULT_LAYOUT, DEFAULT_WORKCELL


DEFAULT_ROOT = Path("outputs/mujoco/act_prep_tictactoe")
DEFAULT_TARGET = "B2"
SINGLE_COUNTS = {"train": 50, "validation": 10, "test": 10}
RECOVERY_COUNTS = {"train": 20}
FULL_FOLDER = "full_50_20"
FULL_STONE_JITTER_MM = 5.
FULL_BASIC_PER_CELL = SINGLE_COUNTS["train"]
FULL_RECOVERY_PER_CELL = RECOVERY_COUNTS["train"]
FULL_COUNTS = {"train": FULL_BASIC_PER_CELL + FULL_RECOVERY_PER_CELL, "test": 10}


def board_for(target, kind, rng):
    if kind == "empty":
        return {}
    row, col = divmod(CELLS.index(target), BOARD_SIZE)
    distance = 2 if kind == "clear" else 1
    candidates = [cell for i, cell in enumerate(CELLS)
                  if max(abs(i // BOARD_SIZE - row), abs(i % BOARD_SIZE - col)) == distance]
    return {str(rng.choice(candidates)): "black"}


def plan(stage, seed, target=DEFAULT_TARGET):
    if stage == "recovery":
        if target not in CELLS:
            raise ValueError(f"Unknown target: {target}")
        return [dict(name=f"recovery-train-{i:03d}", split="train",
                     seed=seed + 1000000 + i, kind="empty", occupied={}, targets=[target],
                     supply_mm=3., yaw_deg=5., arm_deg=0.,
                     recovery=("offset", "displaced")[i % 2])
                for i in range(RECOVERY_COUNTS["train"])]
    if stage == "single":
        if target not in CELLS:
            raise ValueError(f"Unknown target: {target}")
        groups = []
        for split, count in SINGLE_COUNTS.items():
            for index in range(count):
                groups.append(dict(name=f"single-{split}-{index:03d}", split=split,
                    seed=seed + 10000 + len(groups), kind="empty", occupied={}, targets=[target],
                    supply_mm=3., yaw_deg=5., arm_deg=2.))
        return groups
    if stage == "pilot":
        # The arm and board are identical between these groups. Only the
        # supply pose changes, while goals vary within both groups.
        return [dict(name=f"pilot-{i}", split="pilot", seed=seed + i, kind="empty",
                     occupied={}, targets=list(CELLS), supply_mm=3. * i, yaw_deg=5. * i, arm_deg=0.)
                for i in range(2)]
    groups = []
    for split, count in FULL_COUNTS.items():
        for repeat in range(count):
            is_recovery = split == "train" and repeat >= FULL_BASIC_PER_CELL
            for index, cell in enumerate(CELLS):
                scene_seed = seed + 100 + len(groups)
                condition_offset = 0 if split == "train" else index + (split == "test")
                kind = ("empty", "clear", "neighbor")[(repeat + condition_offset) % 3]
                if is_recovery or (kind == "clear" and cell == DEFAULT_TARGET):
                    kind = "empty"
                spec = dict(name=f"full-{split}-{cell}-{repeat:02d}", split=split,
                            seed=scene_seed, kind=kind, targets=[cell], supply_mm=FULL_STONE_JITTER_MM,
                            yaw_deg=5., arm_deg=0. if is_recovery else 2.,
                            occupied=board_for(cell, kind, np.random.default_rng(scene_seed)))
                if is_recovery:
                    spec["recovery"] = ("offset", "displaced")[(repeat - FULL_BASIC_PER_CELL) % 2]
                groups.append(spec)
    return groups


def share_model_snapshot(root, folder, snapshot="shared_scene.mjb"):
    """Hard-link identical models while keeping every episode path valid."""
    model = folder / "scene.mjb"
    shared = root / snapshot
    try:
        os.link(model, shared)
    except FileExistsError:
        if os.path.samefile(model, shared) or not filecmp.cmp(model, shared, shallow=False):
            return
        link = folder / ".shared_scene.mjb"
        try:
            os.link(shared, link)
            os.replace(link, model)
        finally:
            link.unlink(missing_ok=True)


def collect_group(job):
    root, spec = job
    folder = root / spec["name"]
    occupied = spec["occupied"]
    if not folder.exists():
        with new_run(folder) as staging:
            initial_scene(staging, occupied, recovery=spec.get("recovery"),
                          layout=Path(spec.get("layout", DEFAULT_LAYOUT)),
                          **{k: spec[k] for k in ("seed", "supply_mm", "yaw_deg", "arm_deg")})
            write_json(staging / "condition.json", spec)
    if json.loads((folder / "condition.json").read_text()) != spec:
        raise ValueError(f"Existing scene differs from the requested condition: {folder}")
    scene = json.loads((folder / "scene.json").read_text())
    if scene["cameras"] != list(CAMERAS):
        raise ValueError(f"Existing scene has a different camera setup: {folder}. Choose a new --root.")
    if scene.get("board_size") != BOARD_SIZE:
        raise ValueError(f"Existing scene has a different board size: {folder}. Choose a new --root.")
    if scene.get("supply_jitter") != "stone_only":
        raise ValueError(f"Existing scene uses a different supply randomization: {folder}. Choose a new --root.")
    if scene.get("workcell") != spec.get("workcell", DEFAULT_WORKCELL):
        raise ValueError(f"Existing scene uses another physical workcell: {folder}. Choose a new --root.")
    if spec["name"].startswith(("single-", "recovery-")):
        share_model_snapshot(root, folder)
    if spec["name"].startswith("full-"):
        layout = json.dumps(occupied, sort_keys=True).encode()
        share_model_snapshot(root, folder, f"shared_scene_{sha256(layout).hexdigest()}.mjb")
    model = mujoco.MjModel.from_binary_path(str(folder / "scene.mjb"))
    initial = np.load(folder / "initial_state.npy", allow_pickle=False)
    rows = []
    prefix_cache = {}
    for target in spec["targets"]:
        directory = folder / target
        if not directory.exists():
            record(folder, model, initial, occupied, target, prefix_cache=prefix_cache)
        episode = json.loads((directory / "episode.json").read_text())
        report = replay(directory)
        if not report["matches_recording"]:
            raise ValueError(f"Replay failed: {directory}: {report}")
        recovery_metadata = {"recovery": spec["recovery"]} if "recovery" in spec else {}
        rows.append(dict(scene=spec["name"], target=target, split=spec["split"], kind=spec["kind"],
                         seed=spec["seed"], frames=episode["frames"], replay_verified=True,
                         **recovery_metadata,
                         **{k: v for k, v in report["result"].items() if k != "target"}))
    return rows


def check_pilot(root, rows):
    # Check alignment, both counterfactuals and both fixed-camera video streams
    # before spending time on the full acquisition.
    for name in ("pilot-0", "pilot-1"):
        first_images = {}
        for row in (r for r in rows if r["scene"] == name):
            ep = root / name / row["target"]
            for camera in CAMERAS:
                count = 0
                with av.open(str(ep / f"{camera}.mp4")) as video:
                    for count, frame in enumerate(video.decode(video=0), start=1):
                        if (frame.pts * frame.time_base != Fraction(count - 1, FPS)
                                or (frame.width, frame.height) != (WIDTH, HEIGHT)):
                            raise ValueError(f"Pilot frame misalignment: {ep}/{camera}")
                        if count == 1:
                            image = frame.to_ndarray(format="rgb24")
                            previous = first_images.setdefault(camera, image)
                            if np.abs(previous.astype(float) - image).mean() > 1:
                                raise ValueError(f"Pilot initial images differ between goals: {ep}")
                if count != row["frames"]:
                    raise ValueError(f"Incomplete pilot video: {ep}/{camera}")
    scenes = [json.loads((root / name / "scene.json").read_text()) for name in ("pilot-0", "pilot-1")]
    if (scenes[0]["initial_joint_rad"] != scenes[1]["initial_joint_rad"]
            or scenes[0]["supply_pose_xyz_m_quat_wxyz"] == scenes[1]["supply_pose_xyz_m_quat_wxyz"]):
        raise ValueError("Pilot pair must change supply pose and preserve the initial arm pose")


def collect(root, stage, seed, workers, target=DEFAULT_TARGET, layout=None):
    folder = f"{stage}_{target}" if stage in ("single", "recovery") else stage
    root = root / (FULL_FOLDER if stage == "full" else folder)
    root.mkdir(parents=True, exist_ok=True)
    specs = plan(stage, seed, target)
    layout_info = {}
    if layout is not None:
        layout = layout.resolve(strict=True)
        content = layout.read_bytes()
        layout_info = dict(layout=str(layout), layout_sha256=sha256(content).hexdigest(),
                           workcell=json.loads(content)["workcell"])
        for spec in specs:
            spec.update(layout_info)
    if stage != "pilot":
        counts = {"single": SINGLE_COUNTS, "recovery": RECOVERY_COUNTS, "full": FULL_COUNTS}[stage]
        profile = dict(stage=stage, targets=list(CELLS) if stage == "full" else [target],
                       counts_per_target=counts, seed=seed, **layout_info)
        if stage == "full":
            profile["recovery_per_target"] = FULL_RECOVERY_PER_CELL
        profile_path = root / "plan.json"
        if profile_path.exists() and json.loads(profile_path.read_text()) != profile:
            raise ValueError(f"Existing collection plan differs: {profile_path}. Choose a new --root.")
        write_json(profile_path, profile)
    jobs = [(root, spec) for spec in specs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for group in pool.map(collect_group, jobs) for row in group]
        # Preserve first attempts, then replace only failed trials in the same
        # split with a fresh supply and arm pose and the same occupied cells.
        for retry in range(1, 13):
            failed = {(r["target"], r["split"], r["scene"].split("-retry")[0])
                      for r in rows if not r["success"]}
            successful = {(r["target"], r["split"], r["scene"].split("-retry")[0])
                          for r in rows if r["success"]}
            missing = failed - successful
            if not missing:
                break
            replacements = []
            for spec in specs:
                targets = [t for t in spec["targets"] if (t, spec["split"], spec["name"]) in missing]
                if targets:
                    retry_seed = spec["seed"] + retry * 1000
                    occupied = spec["occupied"]
                    if retry > 3:
                        occupied = board_for(targets[0], spec["kind"], np.random.default_rng(retry_seed))
                    replacements.append((root, dict(spec, targets=targets,
                        name=f"{spec['name']}-retry{retry}", seed=retry_seed, occupied=occupied)))
            rows.extend(row for group in pool.map(collect_group, replacements) for row in group)
    if stage == "pilot":
        check_pilot(root, rows)
    write_json(root / "manifest.json", rows)
    expected = sum(len(spec["targets"]) for spec in specs)
    passed = sum(r["success"] for r in rows)
    print(f"{stage}: {passed}/{expected} successful slots in {len(rows)} attempts", flush=True)
    if passed != expected:
        raise RuntimeError(f"Unfilled slots remain in {root / 'manifest.json'}")


def status(root):
    stages = [("pilot", 2 * len(CELLS)), (FULL_FOLDER, sum(FULL_COUNTS.values()) * len(CELLS))]
    stages.extend((p.name, sum(SINGLE_COUNTS.values())) for p in sorted(root.glob("single_*")) if p.is_dir())
    stages.extend((p.name, RECOVERY_COUNTS["train"]) for p in sorted(root.glob("recovery_*")) if p.is_dir())
    for stage, expected in stages:
        files = [p for p in (root / stage).glob("*/*/episode.json")
                 if not p.parent.name.startswith(".")]
        results = [json.loads(p.read_text())["result"] for p in files]
        successes = sum(r["success"] for r in results)
        print(f"{stage}: {successes}/{expected} successful slots, "
              f"{len(files)} recorded attempts, {len(files) - successes} failed")
        if files:
            latest = max(files, key=lambda p: p.stat().st_mtime)
            print(f"  latest: {latest.parent.relative_to(root)}")
        if stage.startswith("single_"):
            for split, expected_count in SINGLE_COUNTS.items():
                count = sum(json.loads(p.read_text())["result"]["success"] for p in files
                            if p.parent.parent.name.startswith(f"single-{split}-"))
                print(f"  {split}: {count}/{expected_count}")
            dataset = root / f"lerobot_{stage.removeprefix('single_')}"
            print(f"  LeRobot export: {'ready' if (dataset / 'train_config.json').is_file() else 'pending'}")
    dataset = root / "lerobot"
    print(f"{len(CELLS)}-cell LeRobot export: {'ready' if (dataset / 'train_config.json').is_file() else 'pending'}")
    print(f"{len(CELLS)}-cell ACT batch check: {'ready' if (dataset / 'act_check.json').is_file() else 'pending'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "full", "single", "recovery", "status"])
    parser.add_argument("--target", choices=CELLS, default=DEFAULT_TARGET,
                        help=f"Fixed target for single/recovery (default: {DEFAULT_TARGET})")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seed", type=int, default=8101)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--layout", type=Path, help="Workcell layout JSON to use for collection")
    args = parser.parse_args()
    if args.stage == "status":
        status(args.root)
    else:
        collect(args.root, args.stage, args.seed, args.workers, args.target, args.layout)


if __name__ == "__main__":
    main()
