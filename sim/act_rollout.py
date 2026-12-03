"""Score a trained ACT policy in closed-loop MuJoCo placement episodes."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from .act_data import STATE, VIEWS
from .collect_act import DEFAULT_ROOT
from .control import CHANNELS, action_frames, finish_frames
from .demos import HEIGHT, WIDTH, goal_xy, new_run, restore, write_json
from .scene import board_cells
from .scoring import PlacementJudge

# Length of the 30 Hz pick, transfer, release and retreat training demonstration.
DEMO_FRAMES = 331


def validate_device(device):
    if device not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported device: {device}")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Choose --device cpu, or --device mps on an Apple Silicon Mac.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable on this computer. Choose --device cpu.")
    return device


@contextmanager
def watch_scene(model, data, enabled):
    if not enabled:
        yield None
        return
    from mujoco import viewer

    # Keep the viewer's data separate from the policy/physics thread.
    display = mujoco.MjData(model)

    def copy_state():
        display.time = data.time
        display.qpos[:] = data.qpos
        display.qvel[:] = data.qvel
        display.ctrl[:] = data.ctrl
        mujoco.mj_forward(model, display)

    copy_state()
    with viewer.launch_passive(model, display) as window:
        with window.lock():
            window.cam.lookat[:] = [-.04, .012, .055]
            window.cam.distance, window.cam.azimuth, window.cam.elevation = .56, -88, -48
        last_sim, last_wall = data.time, time.monotonic()

        def sync(timestamp):
            nonlocal last_sim, last_wall
            if not window.is_running():
                raise ValueError("Evaluation viewer closed before completion. No complete evaluation was saved.")
            with window.lock():
                copy_state()
            window.sync()
            # Slow down fast simulation without rushing to catch up after inference.
            time.sleep(max(0., timestamp - last_sim - (time.monotonic() - last_wall)))
            last_sim, last_wall = timestamp, time.monotonic()

        yield sync


class PlacementPolicy:
    def __init__(self, checkpoint, device):
        device = validate_device(device)
        config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
        if config.type != "act" or config.temporal_ensemble_coeff is not None:
            raise ValueError("Expected a chunked ACT placement checkpoint")
        expected = {"observation.images." + camera for camera in VIEWS}
        if set(config.image_features) != expected:
            raise ValueError(f"Checkpoint cameras differ from {VIEWS}. Train a model on the fixed-camera dataset.")
        if not 1 <= config.n_action_steps <= config.chunk_size:
            raise ValueError("ACT n_action_steps must be between 1 and chunk_size")
        if (config.robot_state_feature is None or list(config.robot_state_feature.shape) != [len(CHANNELS) + 2]
                or config.action_feature is None or list(config.action_feature.shape) != [len(CHANNELS)]
                or any(list(feature.shape) != [3, HEIGHT, WIDTH] for feature in config.image_features.values())):
            raise ValueError("Expected two 640×480 images, eight state values and six joint targets")
        config.device = device
        # The checkpoint already contains the trained vision encoder.
        config.pretrained_backbone_weights = None
        self.policy = ACTPolicy.from_pretrained(checkpoint, config=config, local_files_only=True, strict=True).eval()
        self.pre, self.post = make_pre_post_processors(
            config, pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": device},
                                    "normalizer_processor": {"device": device}},
            postprocessor_overrides={"unnormalizer_processor": {"device": device}})

    @torch.inference_mode()
    def commands(self, model, data, renderer, target):
        angles = [data.joint("follower_" + channel).qpos[0] for channel in CHANNELS]
        observation = {STATE: torch.tensor([*angles, *goal_xy(target, board_cells(model))],
                                           dtype=torch.float32)}
        for camera in VIEWS:
            renderer.update_scene(data, camera=camera)
            rgb = torch.from_numpy(renderer.render()).permute(2, 0, 1).float() / 255
            observation["observation.images." + camera] = rgb
        predictions = self.policy.predict_action_chunk(self.pre(observation))
        actions = self.post(predictions[:, :self.policy.config.n_action_steps])[0].cpu().numpy()
        if actions.shape != (self.policy.config.n_action_steps, len(CHANNELS)) or not np.isfinite(actions).all():
            raise ValueError("Invalid ACT joint targets")
        return actions

    def _frames(self, model, data, renderer, target, occupied, frames, stone, prefix=None):
        self.policy.reset()
        handoff = {}

        def actions():
            remaining = frames
            if prefix is not None:
                if not 0 < len(prefix) < frames:
                    raise ValueError("The recorded prefix must end before the episode does")
                yield from prefix
                remaining -= len(prefix)
                handoff.update(teacher_frames=len(prefix),
                               lifted_at_handoff=bool(PlacementJudge(model, data).is_lifted(stone)))
            while remaining:
                chunk = self.commands(model, data, renderer, target)[:remaining]
                yield from chunk
                remaining -= len(chunk)

        result = yield from action_frames(model, data, target, occupied, actions(),
                                          criterion="target_cell", stone=stone)
        if handoff:
            result["handoff"] = handoff
        return result

    def rollout(self, model, data, renderer, target, occupied, frames, *, prefix=None, after_tick=None):
        stream = self._frames(model, data, renderer, target, occupied, frames, "stone", prefix)
        return finish_frames(stream, after_tick)

    def placement_frames(self, model, data, target, occupied, stone):
        with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
            return (yield from self._frames(model, data, renderer, target, occupied, DEMO_FRAMES, stone))


def evaluate(root, checkpoint, split, targets, device, output, teacher_prefix=0, dataset=None, watch=False):
    device = validate_device(device)
    if teacher_prefix < 0 or (teacher_prefix and split != "validation"):
        raise ValueError("Teacher-assisted diagnostics require the validation split and a positive prefix")
    dataset = dataset if dataset is not None else root / "lerobot"
    rows = json.loads((dataset / split / "sources.json").read_text())
    if targets:
        rows = [r for r in rows if r["target"] in targets]
    if (not rows or len({(r["scene"], r["target"]) for r in rows}) != len(rows)
            or (targets and set(targets) != {r["target"] for r in rows})):
        raise ValueError("Expected distinct held-out scenes covering the requested targets")
    policy = PlacementPolicy(checkpoint, device)
    with new_run(output) as staging:
        results = []
        for row in rows:
            scene = root / row.get("source_stage", "full") / row["scene"]
            if json.loads((scene / "scene.json").read_text())["cameras"] != list(VIEWS):
                raise ValueError(f"Evaluation scene uses a different camera setup: {scene}")
            model = mujoco.MjModel.from_binary_path(str(scene / "scene.mjb"))
            data = restore(model, np.load(scene / "initial_state.npy", allow_pickle=False))
            occupied = json.loads((scene / "scene.json").read_text())["occupied"]
            prefix = None
            if teacher_prefix:
                with np.load(scene / row["target"] / "trajectory.npz", allow_pickle=False) as trajectory:
                    prefix = trajectory["action_rad"][:teacher_prefix]
            print(f"[{len(results) + 1}/{len(rows)}] {split}: {row['target']} / {row['scene']}", flush=True)
            with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer, watch_scene(model, data, watch) as sync:
                result = policy.rollout(model, data, renderer, row["target"], occupied, row["frames"],
                                        prefix=prefix, after_tick=sync)
            result.update(scene=row["scene"], kind=row["kind"],
                          seating=PlacementJudge(model, data).seating_details("stone"))
            results.append(result)
            print(f"{result['target']} {result['status']} ({result['error_mm']} mm)", flush=True)
        counts = dict(Counter(r["status"] for r in results))
        report = {"checkpoint": str(checkpoint), "device": device, "split": split,
                  "success_criterion": "target_cell", "episodes": len(results),
                  "successes": sum(r["success"] for r in results), "outcomes": counts, "results": results}
        if teacher_prefix:
            report.update(mode="teacher_assisted", teacher_frames=teacher_prefix)
        write_json(staging / "result.json", report)
    print(f"{split}: {report['successes']}/{len(results)} placed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--targets", nargs="+", metavar="CELL")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", type=Path, help="Exported dataset directory (default: ROOT/lerobot)")
    parser.add_argument("--watch", action="store_true", help="Watch ACT control in the MuJoCo viewer (macOS: mjpython)")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu",
                        help="ACT inference device: cpu, NVIDIA cuda, or Apple Silicon mps (default: cpu)")
    parser.add_argument("--teacher-prefix", type=int, default=0, metavar="FRAMES",
                        help="Validation diagnostic: replay this many teacher commands before ACT takes over")
    args = parser.parse_args(argv)
    try:
        validate_device(args.device)
    except ValueError as error:
        parser.error(str(error))
    torch.set_num_threads(min(4, torch.get_num_threads()))
    evaluate(args.root, args.checkpoint, args.split, args.targets, args.device, args.out, args.teacher_prefix,
             dataset=args.dataset, watch=args.watch)


if __name__ == "__main__":
    main()
