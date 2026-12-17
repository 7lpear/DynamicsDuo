"""Merge per-cell lelab recordings into one dataset labelled with the target cell.

Each episode gets the goal column and row appended to observation.state (for
ACT, same -1..1 values as sim.demos.goal_xy) and a task sentence naming the
cell (for SmolVLA). Episodes whose task is DELETE (marked in lelab) are left
out, as are episodes listed after the name (C1=7lpear/NAME:27,31). Source
datasets are only read.

    ~/.local/share/uv/tools/lelab/bin/python label_cells.py --out DynamicsDuo/B2_C3_clean \\
        B2=local/B2_clean_20261206_145015 C3=7lpear/C3_clean50_20261215_150318
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np

HOME = Path.home() / ".cache/huggingface/lerobot"
STATE = "observation.state"
DELETE_TASK = "DELETE"
GOAL_NAMES = ["goal_col", "goal_row"]
TASK = "Pick up the cube from the supply area and place it in cell {}."


def goal_xy(cell):
    """A1 -> (-1, -1), B2 -> (0, 0), C3 -> (1, 1)."""
    if len(cell) != 2 or cell[0] not in "ABC" or cell[1] not in "123":
        raise ValueError(f"Unknown cell {cell!r}; use A1 to C3")
    return float("ABC".index(cell[0]) - 1), float("123".index(cell[1]) - 1)


def parse_source(text):
    cell, _, name = text.partition("=")
    name, _, skipped = name.partition(":")
    skipped = [int(number) for number in skipped.split(",")] if skipped else []
    goal_xy(cell)
    root = Path(name).expanduser()
    root = root if root.is_absolute() else HOME / name
    if not (root / "meta/info.json").is_file():
        raise ValueError(f"No LeRobot dataset at {root}")
    return cell, name, root, skipped


def marked_episodes(tasks):
    """Indices of the episodes marked for deletion, from each episode's task list."""
    return [index for index, names in enumerate(tasks) if DELETE_TASK in list(names)]


def match_time_base(root, reference):
    """Rewrite trimmed videos (no re-encoding) with the time base of the recording.

    delete_episodes changes it, and merge_datasets joins files as if all were
    equal, which would shift every frame after the first trimmed video.
    """
    import av

    for path in sorted((root / "videos").rglob("*.mp4")):
        with av.open(str(reference / path.relative_to(root))) as video:
            time_base = video.streams.video[0].time_base
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            if stream.time_base == time_base:
                continue
            fixed = path.with_suffix(".fixed.mp4")
            with av.open(str(fixed), mode="w", options={"movflags": "faststart"}) as output:
                copy = output.add_stream_from_template(stream, opaque=True)
                copy.time_base = time_base
                for packet in video.demux(stream):
                    if packet.size:
                        packet.stream = copy
                        output.mux(packet)
        with av.open(str(fixed)) as video:
            if video.streams.video[0].time_base != time_base:
                raise RuntimeError(f"Could not restore the time base of {path}")
        fixed.replace(path)


def add_goals(root, cells):
    """Append each episode's goal to observation.state and refresh its statistics."""
    import pandas as pd
    from lerobot.datasets.compute_stats import compute_episode_stats
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.dataset_tools import _write_parquet
    from lerobot.datasets.io_utils import write_info

    meta = LeRobotDatasetMetadata(root.name, root=root)
    feature = meta.info.features[STATE]
    if tuple(feature["shape"]) != (6,):
        raise ValueError(f"Expected six joint values, got {feature['shape']}")
    feature["shape"] = (8,)
    feature["names"] = [*feature["names"], *GOAL_NAMES]
    write_info(meta.info, root)

    stats = {}
    for path in sorted((root / "data").rglob("*.parquet")):
        frame = pd.read_parquet(path)
        goals = np.array([goal_xy(cells[episode]) for episode in frame["episode_index"]], np.float32)
        state = np.hstack([np.stack(frame[STATE].to_numpy()), goals]).astype(np.float32)
        frame[STATE] = list(state)
        _write_parquet(frame, path, meta)
        for episode in frame["episode_index"].unique():
            rows = state[(frame["episode_index"] == episode).to_numpy()]
            stats[episode] = compute_episode_stats({STATE: rows}, {STATE: feature})[STATE]
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        frame = pd.read_parquet(path)
        for key in next(iter(stats.values())):
            column = f"stats/{STATE}/{key}"
            if column in frame:
                frame[column] = [np.asarray(stats[episode][key]) for episode in frame["episode_index"]]
        frame.to_parquet(path, index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+", metavar="CELL=DATASET[:SKIP,...]")
    parser.add_argument("--out", required=True, help="New dataset name, for example DynamicsDuo/B2_C3_clean")
    args = parser.parse_args(argv)
    try:
        sources = [parse_source(text) for text in args.sources]
    except ValueError as error:
        parser.error(str(error))
    out = HOME / args.out
    if out.exists():
        parser.error(f"{out} already exists")

    from lerobot.datasets.dataset_tools import delete_episodes, merge_datasets, modify_tasks, recompute_stats
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    with tempfile.TemporaryDirectory(prefix=".label_cells_", dir=HOME) as temporary:
        datasets = []
        for number, (cell, name, root, skipped) in enumerate(sources):
            data = LeRobotDataset(name, root=root)
            marked = sorted({*skipped, *marked_episodes(data.meta.episodes["tasks"])})
            if marked:
                print(f"{cell}: leaving out episodes {marked} of {name}")
                data = delete_episodes(data, marked, Path(temporary) / str(number), f"kept/{number}")
                match_time_base(Path(temporary) / str(number), root)
            datasets.append(data)
        cells = [cell for (cell, *_), data in zip(sources, datasets) for _ in range(data.meta.total_episodes)]
        merged = merge_datasets(datasets, args.out, out)
    modify_tasks(merged, episode_tasks={i: TASK.format(cell) for i, cell in enumerate(cells)})
    add_goals(out, cells)
    recompute_stats(LeRobotDataset(args.out, root=out))
    print(f"{len(cells)} episodes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
