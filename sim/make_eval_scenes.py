"""Generate held-out MuJoCo start states for ACT rollout, without demonstrations."""

import argparse
from pathlib import Path

import numpy as np

from .collect_act import DEFAULT_ROOT, DEFAULT_TARGET, FULL_STONE_JITTER_MM, board_for, share_model_snapshot
from .demos import FPS, initial_scene, new_run, write_json
from .game import CELLS


def generate(destination, per_cell, seed, frames):
    if per_cell < 1 or seed < 0 or frames < 1:
        raise ValueError("Use a positive scene count and frame budget, and a nonnegative seed.")
    sources = []
    with new_run(destination) as staging:
        for index, cell in enumerate(CELLS):
            for repeat in range(per_cell):
                scene_seed = seed + len(sources)
                kind = ("empty", "clear", "neighbor")[(repeat + index) % 3]
                if kind == "clear" and cell == DEFAULT_TARGET:
                    kind = "empty"
                occupied = board_for(cell, kind, np.random.default_rng(scene_seed))
                name = f"eval-{cell}-{repeat:03d}"
                folder = staging / name
                folder.mkdir()
                initial_scene(folder, occupied, seed=scene_seed, supply_mm=FULL_STONE_JITTER_MM,
                              yaw_deg=5., arm_deg=2.)
                # Board layouts contain at most one pre-placed black cube.
                layout = next(iter(occupied), "empty")
                share_model_snapshot(staging, folder, f"shared_scene_{layout}.mjb")
                sources.append(dict(scene=name, source_stage=destination.name, target=cell,
                                    split="test", kind=kind, seed=scene_seed, frames=frames))
            print(f"{cell}: generated {per_cell} scenes", flush=True)
        (staging / "test").mkdir()
        write_json(staging / "test" / "sources.json", sources)
    print(f"Generated {len(sources)} test scenes in {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT / "eval_9cells_5")
    parser.add_argument("--per-cell", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2_000_101)
    parser.add_argument("--frames", type=int, default=15 * FPS)
    args = parser.parse_args()
    generate(args.out, args.per_cell, args.seed, args.frames)


if __name__ == "__main__":
    main()
