"""Export verified simulator recordings to LeRobot v3 and dry-run an ACT batch."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import shutil

import av
import numpy as np

from .collect_act import DEFAULT_ROOT, FULL_FOLDER, RECOVERY_COUNTS, SINGLE_COUNTS
from .control import CHANNELS, FPS
from .demos import CAMERAS, HEIGHT, WIDTH, goal_xy, new_run, recorded_cells, replay, write_json
from .game import CELLS


VIEWS = CAMERAS
SPLITS = ("train", "validation", "test")
STATE = "observation.state"
CHUNK = 30


def video_stats(path, n, stats=True):
    from lerobot.datasets.compute_stats import auto_downsample_height_width, get_feature_stats, sample_indices

    chosen = set(sample_indices(n)) if stats else set()
    images = []
    count = 0
    with av.open(str(path)) as container:
        for count, frame in enumerate(container.decode(video=0), start=1):
            if ((frame.width, frame.height) != (WIDTH, HEIGHT) or
                    frame.pts * frame.time_base != Fraction(count - 1, FPS)):
                raise ValueError(f"Misaligned video at frame {count}: {path}")
            if count - 1 in chosen:
                rgb = frame.to_ndarray(format="rgb24").transpose(2, 0, 1)
                images.append(auto_downsample_height_width(rgb).copy())
    if count != n:
        raise ValueError(f"Expected {n} frames, found {count}: {path}")
    if stats:
        summary = get_feature_stats(np.stack(images), axis=(0, 2, 3), keepdims=True)
        summary = {k: np.squeeze(v / 255., axis=0) for k, v in summary.items() if k != "count"}
        summary["count"] = np.array([n])
        return summary


def placement_task(target):
    return f"Place the white cube in {target}."


def feature_spec():
    features = {STATE: {"dtype": "float32", "shape": (8,), "names": [*CHANNELS, "goal_col", "goal_row"]},
                "action": {"dtype": "float32", "shape": (6,), "names": list(CHANNELS)}}
    for camera in VIEWS:
        features["observation.images." + camera] = {
            "dtype": "video", "shape": (HEIGHT, WIDTH, 3), "names": ["height", "width", "channels"]}
    return features


def scene_path(source, row):
    stage = row.get("source_stage", source.name)
    if Path(stage).name != stage or stage in (".", ".."):
        raise ValueError(f"Invalid source stage: {stage}")
    return source.parent / stage / row["scene"]


def validate_rows(source, rows, required_counts, targets=CELLS):
    scenes = {}
    used_slots = set()
    for row in rows:
        if row["split"] not in required_counts:
            raise ValueError(f"Unexpected split: {row['split']}")
        if not row["success"] or not row["replay_verified"] or row["observed"] != row["target"]:
            raise ValueError(f"Unverified training episode: {row}")
        slot = (row["scene"].split("-retry")[0], row["target"])
        if slot in used_slots:
            raise ValueError(f"Duplicate successful slot: {slot}")
        used_slots.add(slot)
        scene = json.loads((scene_path(source, row) / "scene.json").read_text())
        if scene["cameras"] != list(CAMERAS):
            raise ValueError(f"Recording camera setup differs from {CAMERAS}: {row['scene']}. Collect a new dataset.")
        fingerprint = json.dumps([scene["supply_pose_xyz_m_quat_wxyz"], scene["initial_joint_rad"],
                                  scene["occupied"]], sort_keys=True)
        if scenes.setdefault(fingerprint, row["split"]) != row["split"]:
            raise ValueError(f"An initial scene is shared across dataset splits: {row['scene']}")
    for split, required in required_counts.items():
        counts = Counter(r["target"] for r in rows if r["split"] == split)
        if counts != Counter(dict.fromkeys(targets, required)):
            raise ValueError(f"Incomplete cell coverage in {split}: {counts}")


def export_split(source, output, rows):
    from datasets import Dataset
    import pyarrow.parquet as pq
    from lerobot.datasets.compute_stats import compute_episode_stats
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.feature_utils import get_hf_features_from_features

    features = feature_spec()
    meta = LeRobotDatasetMetadata.create(f"local/gomoku_act_{output.name}", FPS, features,
                                         robot_type="so101_follower", root=output)
    sources = []
    try:
        for index, row in enumerate(rows):
            target = row["target"]
            ep = scene_path(source, row) / target
            scene = json.loads((ep.parent / "scene.json").read_text())
            goal = goal_xy(target, recorded_cells(scene))
            task = placement_task(target)
            n = row["frames"]
            meta.save_episode_tasks([task])
            with np.load(ep / "trajectory.npz", allow_pickle=False) as tr:
                if (tr["state_rad"].shape != (n, 6) or tr["action_rad"].shape != (n, 6) or
                        tr["goal_xy"].shape != (n, 2) or not np.all(tr["goal_xy"] == goal) or
                        not np.allclose(tr["time_s"], np.arange(n) / FPS, atol=.00101, rtol=0)):
                    raise ValueError(f"Misaligned trajectory: {ep}")
                data = {STATE: np.column_stack([tr["state_rad"], tr["goal_xy"]]).astype("float32"),
                        "action": tr["action_rad"].astype("float32"),
                        "timestamp": np.arange(n, dtype="float32") / FPS, "frame_index": np.arange(n),
                        "episode_index": np.full(n, index), "index": meta.total_frames + np.arange(n),
                        "task_index": np.full(n, meta.get_task_index(task))}
            if not all(np.isfinite(x).all() for x in data.values()):
                raise ValueError(f"Non-finite observation/action: {ep}")
            table = Dataset.from_dict(data, features=get_hf_features_from_features(meta.features))
            chunk, file = divmod(index, meta.chunks_size)
            file_ids = {"chunk_index": chunk, "file_index": file}
            path = output / meta.data_path.format(**file_ids)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table.data.table, path, compression="snappy")
            stats = compute_episode_stats(data, meta.features)
            storage = {"data/chunk_index": chunk, "data/file_index": file}
            for camera in CAMERAS:
                video = ep / f"{camera}.mp4"
                channel_stats = video_stats(video, n, stats=camera in VIEWS)
                if camera in VIEWS:
                    key = "observation.images." + camera
                    dest = output / meta.video_path.format(video_key=key, **file_ids)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(video, dest)
                    stats[key] = channel_stats
                    for field, value in dict(**file_ids, from_timestamp=0., to_timestamp=n/FPS).items():
                        storage[f"videos/{key}/{field}"] = value
            if index == 0:
                meta.update_video_info()
            meta.save_episode(index, n, [task], stats, storage)
            sources.append({"episode_index": index, "source_stage": source.name, **row})
            if (index + 1) % 16 == 0:
                print(f"{output.name}: exported {index + 1}/{len(rows)}", flush=True)
    finally:
        meta.finalize()
    write_json(output / "sources.json", sources)


def export(source, destination):
    attempts = json.loads((source / "manifest.json").read_text())
    rows = [r for r in attempts if r["success"]]
    profile_path = source / "plan.json"
    if profile_path.is_file():
        profile = json.loads(profile_path.read_text())
        if profile["stage"] == "recovery":
            raise ValueError("Recovery is train-only. Use augment with the original single-target recordings.")
        counts = profile["counts_per_target"]
        validate_rows(source, rows, counts, profile["targets"])
        if "recovery_per_target" in profile:
            recovery = [r for r in rows if r.get("recovery")]
            expected = Counter(dict.fromkeys(profile["targets"], profile["recovery_per_target"]))
            if (any(r["split"] != "train" for r in recovery)
                    or Counter(r["target"] for r in recovery) != expected):
                raise ValueError("Expected the planned recovery count for every target in train only.")
    else:
        cells = CELLS
        if rows:
            scene = json.loads((scene_path(source, rows[0]) / "scene.json").read_text())
            cells = recorded_cells(scene)
        counts = {"train": 3, "validation": 1, "test": 1}
        validate_rows(source, rows, counts, cells)
    with new_run(destination) as staging:
        for split in counts:
            export_split(source, staging / split, [r for r in rows if r["split"] == split])
        write_train_config(staging, destination)
        failures = []
        for row in attempts:
            if not row["success"]:
                report = replay(source / row["scene"] / row["target"])
                failures.append({**row, "seating": report["seating"]})
        write_json(staging / "collection_report.json", {
            "attempts": len(attempts), "accepted": len(rows),
            "accepted_per_target": dict(sorted(Counter(r["target"] for r in rows).items())),
            "accepted_per_split": dict(Counter(r["split"] for r in rows)),
            "accepted_per_condition": dict(Counter(r["kind"] for r in rows)),
            "failures": failures,
        })


def augment(source, recovery, destination):
    source, recovery = (p.expanduser().resolve() for p in (source, recovery))
    destination = destination.expanduser()
    if source.parent != recovery.parent:
        raise ValueError("Original and recovery recordings must share the same parent directory.")
    base_profile = json.loads((source / "plan.json").read_text())
    recovery_profile = json.loads((recovery / "plan.json").read_text())
    targets = base_profile["targets"]
    if (base_profile["stage"] != "single" or recovery_profile["stage"] != "recovery"
            or recovery_profile["targets"] != targets):
        raise ValueError("Use single-target recordings and matching recovery targets.")
    rows = []
    for folder, counts in ((source, SINGLE_COUNTS), (recovery, RECOVERY_COUNTS)):
        accepted = [r for r in json.loads((folder / "manifest.json").read_text()) if r["success"]]
        validate_rows(folder, accepted, counts, targets)
        rows.extend({**r, "source_stage": folder.name} for r in accepted)
    counts = {**SINGLE_COUNTS, "train": SINGLE_COUNTS["train"] + RECOVERY_COUNTS["train"]}
    validate_rows(source, rows, counts, targets)
    with new_run(destination) as staging:
        for split in SPLITS:
            export_split(source, staging / split, [r for r in rows if r["split"] == split])
        write_train_config(staging, destination)
        config_path = staging / "train_config.json"
        config = json.loads(config_path.read_text())
        config["output_dir"] = "outputs/train/gomoku_act_recovery_v1"
        config["job_name"] = "gomoku_act_recovery"
        write_json(config_path, config)
        write_json(staging / "collection_report.json", {
            "accepted": len(rows), "accepted_per_split": dict(Counter(r["split"] for r in rows)),
            "original_source": source.name, "recovery_source": recovery.name,
            "synthetic_recovery_initial_states": True,
        })


def write_train_config(folder, destination):
    write_json(folder / "train_config.json", {
        "dataset": {"repo_id": "local/gomoku_act_train", "root": (destination / "train").as_posix(),
                    "video_backend": "pyav", "use_imagenet_stats": False, "eval_split": 0.0},
        "policy": {"type": "act", "chunk_size": CHUNK, "n_action_steps": 5, "push_to_hub": False,
                   "pretrained_backbone_weights": "ResNet18_Weights.IMAGENET1K_V1"},
        "output_dir": "outputs/train/gomoku_act_v1",
        "batch_size": 4, "num_workers": 0, "steps": 10000, "save_freq": 1000,
        "env_eval_freq": 0, "job_name": "gomoku_act", "seed": 8101,
    })


def check(destination):
    import torch
    from torch.utils.data import DataLoader, Subset
    from lerobot.datasets import LeRobotDataset
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_dataset
    from lerobot.policies.factory import make_policy
    from lerobot.policies.act.processor_act import make_act_pre_post_processors
    from lerobot.scripts.lerobot_train import _preprocess_dataset_batch

    torch.manual_seed(8101)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    local_hub = destination.parent / "torch_cache" / "hub"
    if local_hub.exists():
        torch.hub.set_dir(str(local_hub))
    cfg = TrainPipelineConfig.from_pretrained(destination / "train_config.json", local_files_only=True)
    cfg.policy.device = "cpu"
    # A forward-only check must remain usable after the configured training run exists.
    cfg.output_dir = None
    cfg.validate()
    report = {"optimizer_steps": 0, "backbone_for_check": cfg.policy.pretrained_backbone_weights,
              "camera_inputs": list(VIEWS), "splits": {}}
    for split in SPLITS:
        if split == "validation" and not (destination / split).exists():
            continue
        if split == "train":
            dataset = make_dataset(cfg)
            policy = make_policy(cfg.policy, ds_meta=dataset.meta).eval()
            preprocess, _ = make_act_pre_post_processors(cfg.policy, dataset_stats=dataset.meta.stats)
        else:
            dataset = LeRobotDataset(f"local/gomoku_act_{split}", root=destination / split, video_backend="pyav",
                                     delta_timestamps={"action": [i / FPS for i in cfg.policy.action_delta_indices]})
        last = dataset.meta.episodes[0]["length"] - 1
        batch = next(iter(DataLoader(Subset(dataset, [0, last]), batch_size=2, num_workers=0)))
        with torch.inference_mode():
            processed = _preprocess_dataset_batch(batch, dataset.meta.camera_keys, {}, preprocess)
            for camera in VIEWS:
                image = processed["observation.images." + camera]
                if image.shape != (2, 3, HEIGHT, WIDTH) or not image.isfinite().all():
                    raise ValueError(f"Invalid {split} {camera} input")
            mask = processed["action_is_pad"]
            if (processed[STATE].shape != (2, 8) or processed["action"].shape != (2, CHUNK, 6)
                    or mask[0].any() or mask[1, 0] or not mask[1, 1:].all()):
                raise ValueError(f"Invalid states, actions or cross-episode padding in {split}")
            loss, _ = policy(processed)
            prediction = policy.predict_action_chunk(processed)
            if not loss.isfinite() or not prediction.isfinite().all() or prediction.shape != (2, CHUNK, 6):
                raise ValueError(f"ACT forward failed in {split}")
        report["splits"][split] = {"episodes": dataset.num_episodes, "frames": len(dataset),
                                   "state_shape": list(processed[STATE].shape),
                                   "action_shape": list(prediction.shape), "finite_forward": True}
    write_json(destination / "act_check.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["export", "augment", "check"])
    parser.add_argument("--source", type=Path, default=DEFAULT_ROOT / FULL_FOLDER)
    parser.add_argument("--recovery", type=Path, help="Recovery recordings for augment")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_ROOT / "lerobot")
    args = parser.parse_args()
    if args.operation == "export":
        export(args.source, args.dataset)
    elif args.operation == "augment":
        if args.recovery is None:
            parser.error("augment requires --recovery")
        augment(args.source, args.recovery, args.dataset)
    else:
        check(args.dataset)


if __name__ == "__main__":
    main()
