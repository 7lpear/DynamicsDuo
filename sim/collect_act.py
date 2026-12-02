"""Build resumable, scene-disjoint pilot and full ACT demonstration batches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
import filecmp
import os
from pathlib import Path

import mujoco
import numpy as np
import av

from .demos import CAMERAS, FPS, HEIGHT, WIDTH, initial_scene, new_run, record, replay, write_json
from .game import CELLS, Game


DEFAULT_ROOT = Path("outputs/mujoco/act_prep_white_fixed")
PILOT = ["A1", "H1", "A8", "H8", "A4", "H5", "D4", "E5"]
SINGLE_COUNTS = {"train": 50, "validation": 10, "test": 10}
RECOVERY_COUNTS = {"train": 20}


def board_for(targets, kind, rng):
    if kind == "empty":
        return {}
    indices = np.array([divmod(CELLS.index(t), 8) for t in targets])
    candidates = [c for c in CELLS if c not in targets]
    distances = {c: np.abs(indices - divmod(CELLS.index(c), 8)).max(axis=1) for c in candidates}
    far = [c for c in candidates if distances[c].min() >= 2]
    if kind == "clear":
        return Game(rng.choice(far, size=5, replace=False).tolist()).board
    # Put a neighbor beside each target. Alternating colors and an unfinished
    # position keep the board compatible with a white robot turn.
    for _ in range(100):
        neighbors = set()
        for i in range(len(targets)):
            near = [c for c in candidates if distances[c][i] == 1]
            neighbors.add(str(rng.choice(near)))
        moves = sorted(neighbors)
        if len(moves) % 2 == 0:
            moves.append(str(rng.choice(far)))
        rng.shuffle(moves)
        try:
            game = Game(moves)
        except ValueError:
            continue
        if not game.outcome:
            return game.board
    raise ValueError("Could not construct an unfinished neighboring board")


def plan(stage, seed, target="E5"):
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
                     occupied={}, targets=PILOT, supply_mm=3. * i, yaw_deg=5. * i, arm_deg=0.)
                for i in range(2)]
    groups = []
    for repeat, split in enumerate(("train", "train", "train", "validation", "test")):
        for index in range(8):
            targets = list(CELLS[8 * index:8 * index + 8] if repeat % 2 == 0 else CELLS[index::8])
            scene_seed = seed + 100 + repeat * 8 + index
            kind = ("empty", "clear", "neighbor")[(repeat if repeat < 3 else repeat + index) % 3]
            groups.append(dict(name=f"{split}-{repeat}-{index}", split=split, seed=scene_seed,
                               kind=kind, targets=targets, supply_mm=3., yaw_deg=5., arm_deg=2.,
                               occupied=board_for(targets, kind, np.random.default_rng(scene_seed))))
    return groups


def share_model_snapshot(root, folder):
    """Hard-link identical empty-board models while keeping every episode path valid."""
    model = folder / "scene.mjb"
    shared = root / "shared_scene.mjb"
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
                          **{k: spec[k] for k in ("seed", "supply_mm", "yaw_deg", "arm_deg")})
            write_json(staging / "condition.json", spec)
    if json.loads((folder / "condition.json").read_text()) != spec:
        raise ValueError(f"Existing scene differs from the requested condition: {folder}")
    scene = json.loads((folder / "scene.json").read_text())
    if scene["cameras"] != list(CAMERAS):
        raise ValueError(f"Existing scene has a different camera setup: {folder}. Choose a new --root.")
    if spec["name"].startswith(("single-", "recovery-")):
        share_model_snapshot(root, folder)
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
        rows.append(dict(scene=spec["name"], target=target, split=spec["split"], kind=spec["kind"],
                         seed=spec["seed"], frames=episode["frames"], replay_verified=True,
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


def collect(root, stage, seed, workers, target="E5"):
    root = root / (f"{stage}_{target}" if stage in ("single", "recovery") else stage)
    root.mkdir(parents=True, exist_ok=True)
    specs = plan(stage, seed, target)
    if stage in ("single", "recovery"):
        counts = SINGLE_COUNTS if stage == "single" else RECOVERY_COUNTS
        profile = dict(stage=stage, targets=[target], counts_per_target=counts, seed=seed)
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
                        occupied = board_for(spec["targets"], spec["kind"], np.random.default_rng(retry_seed))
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
    stages = [("pilot", 16), ("full", 320)]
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
    print(f"64-cell LeRobot export: {'ready' if (dataset / 'train_config.json').is_file() else 'pending'}")
    print(f"64-cell ACT batch check: {'ready' if (dataset / 'act_check.json').is_file() else 'pending'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "full", "single", "recovery", "status"])
    parser.add_argument("--target", choices=CELLS, default="E5", help="Fixed target for single/recovery (default: E5)")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seed", type=int, default=8101)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "status":
        status(args.root)
    else:
        collect(args.root, args.stage, args.seed, args.workers, args.target)


if __name__ == "__main__":
    main()
