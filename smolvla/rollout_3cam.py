"""Run the trained black-cube policy on the Windows three-camera rig."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .cameras import FPS, POLICY_NAMES, camera_configs
from .record_3cam import FOLLOWER_ID, TASK


DEFAULT_MODEL = Path(__file__).resolve().parent / "exports" / "black_cube_99_received" / "pretrained_model"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--follower", default="COM12")
    parser.add_argument("--rtc", action="store_true", help="Use the experimental slower CPU rollout")
    args = parser.parse_args()
    model = args.model.resolve()
    if not (model / "model.safetensors").is_file():
        parser.error(f"Missing model.safetensors in {model}. Extract the model ZIP or pass --model.")
    features = json.loads((model / "config.json").read_text(encoding="utf-8"))["input_features"]
    images = {key for key in features if key.startswith("observation.images.")}
    if images != {f"observation.images.{name}" for name in POLICY_NAMES.values()}:
        parser.error("This rollout expects the black-cube checkpoint with camera1, camera2 and camera3.")
    try:
        cameras = {
            POLICY_NAMES[name]: dict(type="opencv", backend="DSHOW", **config)
            for name, config in camera_configs().items()
        }
    except ValueError as exc:
        parser.error(str(exc))
    timing = (
        ["--inference.type=rtc", "--inference.queue_threshold=45", "--fps=6",
         "--interpolation_multiplier=5", "--duration=45"]
        if args.rtc else [f"--fps={FPS}", "--duration=20"]
    )
    return subprocess.call([
        sys.executable, "-m", "lerobot.scripts.lerobot_rollout", "--strategy.type=base",
        f"--policy.path={model}", "--device=cpu", "--robot.type=so101_follower",
        f"--robot.port={args.follower}", f"--robot.id={FOLLOWER_ID}",
        f"--robot.cameras={json.dumps(cameras)}", f"--task={TASK}",
        "--interactive=true", "--return_to_initial_position=false", *timing,
    ])


if __name__ == "__main__":
    sys.exit(main())
