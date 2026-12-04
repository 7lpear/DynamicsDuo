"""Score a trained ACT or SmolVLA policy in closed-loop MuJoCo placement episodes."""

import argparse
from collections import Counter
from contextlib import closing, contextmanager
import json
from pathlib import Path
from random import Random
import time

import mujoco
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from .act_data import STATE, VIEWS, placement_task
from .collect_act import DEFAULT_ROOT
from .control import CHANNELS, action_frames, finish_frames
from .demos import HEIGHT, WIDTH, goal_xy, new_run, restore, write_json
from .grasp_guard import GraspGuard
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
        display.mocap_pos[:] = data.mocap_pos
        display.mocap_quat[:] = data.mocap_quat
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
        self.policy_type = config.type
        expected = {"observation.images." + camera for camera in VIEWS}
        cameras = set(config.image_features)
        if config.type == "act":
            if config.temporal_ensemble_coeff is not None:
                raise ValueError("Expected a chunked ACT placement checkpoint")
            if cameras != expected:
                raise ValueError(f"Checkpoint cameras differ from {VIEWS}. Train a model on the fixed-camera dataset.")
            if any(list(feature.shape) != [3, HEIGHT, WIDTH] for feature in config.image_features.values()):
                raise ValueError("ACT expects two 640×480 images")
            # The checkpoint already contains the trained vision encoder.
            config.pretrained_backbone_weights = None
            policy_class = ACTPolicy
        elif config.type == "smolvla":
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

            # The base config may declare camera2. The training dataset supplied
            # camera1 and camera3 only, and SmolVLA accepts missing image keys.
            if cameras not in (expected, expected | {"observation.images.camera2"}) or config.empty_cameras:
                raise ValueError("Expected SmolVLA trained with camera1 and camera3, without camera padding")
            if config.n_obs_steps != 1 or config.use_peft:
                raise ValueError("Expected a full SmolVLA checkpoint with one observation per prediction")
            policy_class = SmolVLAPolicy
        else:
            raise ValueError(f"Unsupported placement policy: {config.type}")
        if not 1 <= config.n_action_steps <= config.chunk_size:
            raise ValueError("n_action_steps must be between 1 and chunk_size")
        if (config.robot_state_feature is None or list(config.robot_state_feature.shape) != [len(CHANNELS) + 2]
                or config.action_feature is None or list(config.action_feature.shape) != [len(CHANNELS)]):
            raise ValueError("Expected eight state values and six joint targets")
        config.device = device
        self.policy = policy_class.from_pretrained(checkpoint, config=config, local_files_only=True, strict=True).eval()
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
        if self.policy_type == "smolvla":
            observation["task"] = placement_task(target)
        for camera in VIEWS:
            renderer.update_scene(data, camera=camera)
            rgb = torch.from_numpy(renderer.render()).permute(2, 0, 1).float() / 255
            observation["observation.images." + camera] = rgb
        predictions = self.policy.predict_action_chunk(self.pre(observation))
        actions = self.post(predictions[:, :self.policy.config.n_action_steps])[0].cpu().numpy()
        if actions.shape != (self.policy.config.n_action_steps, len(CHANNELS)) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid {self.policy_type} joint targets")
        return actions

    def rollout(self, model, data, renderer, target, occupied, frames, *, prefix=None, after_tick=None,
                grasp_guard="off"):
        stream = self._rollout_frames(model, data, renderer, target, occupied, frames, "stone",
                                      prefix=prefix, grasp_guard=grasp_guard)
        return finish_frames(stream, after_tick)

    def _rollout_frames(self, model, data, renderer, target, occupied, frames, stone, *,
                        prefix=None, grasp_guard="off"):
        if grasp_guard != "retry":
            return (yield from self._attempt_frames(model, data, renderer, target, occupied, frames, stone,
                                                    prefix=prefix, grasp_guard=grasp_guard))
        if prefix is not None:
            raise ValueError("Grasp guard retry cannot use a teacher prefix")

        first = yield from self._attempt_frames(model, data, renderer, target, occupied, frames, stone,
                                                grasp_guard="stop")
        first_guard = first["grasp_guard"]
        first_guard["mode"] = "retry"
        if first_guard["failure"] != "empty_grasp":
            first_guard["retries"] = 0
            return first

        print("  empty grasp: retrying from the current pose", flush=True)
        result = yield from self._attempt_frames(model, data, renderer, target, occupied, frames, stone,
                                                 grasp_guard="stop")
        result["grasp_guard"].update(mode="retry", retries=1, first_attempt=first_guard)
        result["_first_guard_samples"] = first["_guard_samples"]
        return result

    def _attempt_frames(self, model, data, renderer, target, occupied, frames, stone, *,
                        prefix=None, grasp_guard="off"):
        self.policy.reset()
        handoff = {}
        guard = None if grasp_guard == "off" else GraspGuard(model, data, grasp_guard)
        executed = 0

        def actions():
            nonlocal executed
            if prefix is not None:
                if guard is not None:
                    raise ValueError("Grasp guard diagnostics cannot use a teacher prefix")
                if not 0 < len(prefix) < frames:
                    raise ValueError("The recorded prefix must end before the episode does")
                for action in prefix:
                    executed += 1
                    yield action
                handoff.update(teacher_frames=len(prefix),
                               lifted_at_handoff=bool(PlacementJudge(model, data).is_lifted(stone)))
            while executed < frames and not (guard is not None and guard.stopped):
                chunk = self.commands(model, data, renderer, target)
                for action in chunk:
                    if executed >= frames or (guard is not None and guard.stopped):
                        return
                    if guard is not None:
                        guard.before_action(action)
                    executed += 1
                    yield action

        with closing(actions()) as actions_stream, closing(action_frames(
            model, data, target, occupied, actions_stream, criterion="target_cell", stone=stone
        )) as simulation:
            try:
                while True:
                    try:
                        timestamp = next(simulation)
                    except StopIteration as done:
                        result = done.value
                        break
                    if guard is not None:
                        guard.observe()
                    yield timestamp
            finally:
                self.policy.reset()
        if guard is not None:
            result["grasp_guard"] = guard.finish(budget_exhausted=executed >= frames)
            result["_guard_samples"] = guard.samples
            if guard.stopped:
                result.update(placement_status=result["status"], success=False, status="grasp_guard_stopped")
        if handoff:
            result["handoff"] = handoff
        return result

    def placement_frames(self, model, data, target, occupied, stone):
        """Yield each physics tick so the game window can update during a move."""
        with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
            result = yield from self._rollout_frames(model, data, renderer, target, occupied,
                                                     DEMO_FRAMES, stone, grasp_guard="retry")
        # The interactive move log needs summaries, not per-tick telemetry.
        result.pop("_guard_samples", None)
        result.pop("_first_guard_samples", None)
        return result


def shuffled_target_rounds(rows, seed):
    """Shuffle scenes within each cell and visit every remaining cell once per round."""
    rng = Random(seed)
    by_target = {}
    for row in rows:
        by_target.setdefault(row["target"], []).append(row)
    for scenes in by_target.values():
        rng.shuffle(scenes)

    ordered = []
    previous = None
    while by_target:
        targets = list(by_target)
        rng.shuffle(targets)
        if len(targets) > 1 and targets[0] == previous:
            swap = rng.randrange(1, len(targets))
            targets[0], targets[swap] = targets[swap], targets[0]
        for target in targets:
            ordered.append(by_target[target].pop())
            if not by_target[target]:
                del by_target[target]
        previous = targets[-1]
    return ordered


def read_target(cells, occupied, default):
    available = [cell for cell in cells if cell not in occupied]
    if not available:
        raise ValueError("This scene has no unoccupied target cell")
    default = default if default in available else available[0]
    options = ", ".join(available)
    while True:
        try:
            choice = input(f"Target [{options}] (Enter={default}, Q=finish): ").strip().upper()
        except EOFError:
            return None
        if choice == "Q":
            return None
        if not choice:
            return default
        if choice in available:
            return choice
        print("Choose an unoccupied cell from the list.", flush=True)


def evaluate(root, checkpoint, split, targets, device, output, teacher_prefix=0, dataset=None,
             watch=False, grasp_guard="off", shuffle_seed=None, prompt_target=False):
    device = validate_device(device)
    if grasp_guard not in ("off", "observe", "stop", "retry"):
        raise ValueError(f"Unsupported grasp guard mode: {grasp_guard}")
    if teacher_prefix and prompt_target:
        raise ValueError("Use --prompt-target without --teacher-prefix")
    if teacher_prefix and grasp_guard != "off":
        raise ValueError("Use grasp guard without --teacher-prefix")
    if teacher_prefix < 0 or (teacher_prefix and split != "validation"):
        raise ValueError("Teacher-assisted diagnostics require the validation split and a positive prefix")
    dataset = dataset if dataset is not None else root / "lerobot"
    rows = json.loads((dataset / split / "sources.json").read_text())
    if targets:
        rows = [r for r in rows if r["target"] in targets]
    if (not rows or len({(r["scene"], r["target"]) for r in rows}) != len(rows)
            or (targets and set(targets) != {r["target"] for r in rows})):
        raise ValueError("Expected distinct held-out scenes covering the requested targets")
    if shuffle_seed is not None:
        rows = shuffled_target_rounds(rows, shuffle_seed)
    policy = PlacementPolicy(checkpoint, device)
    with new_run(output) as staging:
        results = []
        for row in rows:
            scene = root / row.get("source_stage", "full") / row["scene"]
            metadata = json.loads((scene / "scene.json").read_text())
            if metadata["cameras"] != list(VIEWS):
                raise ValueError(f"Evaluation scene uses a different camera setup: {scene}")
            model = mujoco.MjModel.from_binary_path(str(scene / "scene.mjb"))
            data = restore(model, np.load(scene / "initial_state.npy", allow_pickle=False))
            occupied = metadata["occupied"]
            target = row["target"]
            if prompt_target:
                print(f"[{len(results) + 1}/{len(rows)}] scene: {row['scene']}", flush=True)
                target = read_target(board_cells(model), occupied, target)
                if target is None:
                    break
            prefix = None
            if teacher_prefix:
                with np.load(scene / row["target"] / "trajectory.npz", allow_pickle=False) as trajectory:
                    prefix = trajectory["action_rad"][:teacher_prefix]
            print(f"[{len(results) + 1}/{len(rows)}] {split}: {target} / {row['scene']}", flush=True)
            with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer, watch_scene(model, data, watch) as sync:
                result = policy.rollout(model, data, renderer, target, occupied, row["frames"],
                                        prefix=prefix, after_tick=sync, grasp_guard=grasp_guard)
            if grasp_guard != "off":
                trace_name = f"grasp_guard_{len(results) + 1:03d}.json"
                write_json(staging / trace_name, result.pop("_guard_samples"))
                result["grasp_guard"]["trace_file"] = trace_name
                if "_first_guard_samples" in result:
                    first_trace = f"grasp_guard_{len(results) + 1:03d}_first.json"
                    write_json(staging / first_trace, result.pop("_first_guard_samples"))
                    result["grasp_guard"]["first_attempt"]["trace_file"] = first_trace
            result.update(scene=row["scene"], kind=row["kind"],
                          seating=PlacementJudge(model, data).seating_details("stone"))
            if prompt_target:
                result["original_target"] = row["target"]
            results.append(result)
            print(f"{result['target']} {result['status']} ({result['error_mm']} mm)", flush=True)
            if grasp_guard != "off":
                detail = result["grasp_guard"]
                print(f"  guard={grasp_guard}: {detail['failure'] or detail['phase']}, "
                      f"{detail['executed_frames']} frames", flush=True)
        counts = dict(Counter(r["status"] for r in results))
        report = {"checkpoint": str(checkpoint), "policy_type": policy.policy_type, "device": device, "split": split,
                  "success_criterion": "target_cell", "grasp_guard_mode": grasp_guard, "episodes": len(results),
                  "successes": sum(r["success"] for r in results), "outcomes": counts, "results": results}
        if prompt_target:
            report["manual_targets"] = True
            report["scheduled_episodes"] = len(rows)
        if shuffle_seed is not None:
            report["shuffle_seed"] = shuffle_seed
        if grasp_guard != "off":
            report["mode"] = f"{policy.policy_type}_observed" if grasp_guard == "observe" else "grasp_guarded"
        if teacher_prefix:
            report.update(mode="teacher_assisted", teacher_frames=teacher_prefix)
        write_json(staging / "result.json", report)
    print(f"{split}: {report['successes']}/{len(results)} placed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--targets", nargs="+", metavar="CELL")
    parser.add_argument("--prompt-target", action="store_true",
                        help="Choose an unoccupied target in the terminal before each scene")
    parser.add_argument("--shuffle-seed", type=int, metavar="SEED",
                        help="Shuffle evaluation in rounds covering each remaining target once")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", type=Path, help="Exported dataset directory (default: ROOT/lerobot)")
    parser.add_argument("--watch", action="store_true", help="Watch policy control in the MuJoCo viewer (macOS: mjpython)")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu",
                        help="Inference device: cpu, NVIDIA cuda, or Apple Silicon mps (default: cpu)")
    parser.add_argument("--grasp-guard", choices=("off", "observe", "stop", "retry"), default="off",
                        help="Simulation grasp supervisor: off, observe, stop, or retry once from the current pose after an empty grasp")
    parser.add_argument("--teacher-prefix", type=int, default=0, metavar="FRAMES",
                        help="Validation diagnostic: replay this many teacher commands before ACT takes over")
    args = parser.parse_args(argv)
    try:
        validate_device(args.device)
        if args.teacher_prefix and args.prompt_target:
            raise ValueError("Use --prompt-target without --teacher-prefix")
        if args.teacher_prefix and args.grasp_guard != "off":
            raise ValueError("Use --grasp-guard without --teacher-prefix")
    except ValueError as error:
        parser.error(str(error))
    torch.set_num_threads(min(4, torch.get_num_threads()))
    evaluate(args.root, args.checkpoint, args.split, args.targets, args.device, args.out, args.teacher_prefix,
             dataset=args.dataset, watch=args.watch, grasp_guard=args.grasp_guard,
             shuffle_seed=args.shuffle_seed, prompt_target=args.prompt_target)


if __name__ == "__main__":
    main()
