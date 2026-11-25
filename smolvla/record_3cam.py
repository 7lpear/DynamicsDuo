"""Record the black-cube placement at (1, 6) with the three registered USB cameras."""

import argparse
from contextlib import ExitStack
from datetime import datetime
import logging
from pathlib import Path
import subprocess
import sys
from threading import Lock
import time


if __package__:
    from .cameras import FPS, camera_configs
else:
    from cameras import FPS, camera_configs


FOLLOWER_ID = "gomoku_follower_v2"
LEADER_ID = "gomoku_leader"
TASK = (
    "Pick up the black cube and place it at position (1, 6) on the 8x8 Gomoku board, "
    "in the second column from the left and the second row from the top."
)
TELEOPERATE = Path(__file__).resolve().parent.parent / "teleoperate.py"
CAMERA_RETRY_SECONDS = 0.15
logger = logging.getLogger(__name__)


class CameraFrameTimeout(TimeoutError):
    """A camera stopped delivering fresh frames."""


def read_observation_with_retry(read_observation):
    deadline = time.monotonic() + CAMERA_RETRY_SECONDS
    while True:
        try:
            return read_observation()
        except TimeoutError as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CameraFrameTimeout(str(exc)) from exc
            time.sleep(min(0.02, remaining))


def record_episodes(robot, leader, dataset, limit, preview):
    from lerobot.processor import make_default_processors
    from lerobot.robots.utils import start_episode
    from lerobot.scripts.lerobot_record import record_loop
    from lerobot.utils.cycle_timer import CycleTimer
    from lerobot.utils.keyboard_input import create_key_listener

    teleop_processor, action_processor, observation_processor = make_default_processors()
    lock = Lock()
    events = {"exit_early": False}
    phase = decision = None
    quitting = False

    def on_key(key):
        nonlocal decision, quitting
        key = key.lower()
        with lock:
            if key in ("q", "esc"):
                quitting = True
            elif phase == "ready" and key in ("s", "up"):
                decision = "start"
            elif phase == "recording" and decision is None:
                if key in ("n", "right"):
                    decision = "save"
                elif key in ("r", "left"):
                    decision = "discard"
            events["exit_early"] = quitting or decision is not None

    def run_phase(name, message, active_dataset=None, timer=None):
        nonlocal phase, decision
        with lock:
            if quitting:
                return None
            phase, decision = name, None
            events["exit_early"] = False
        print(message, flush=True)
        try:
            record_loop(
                robot=robot, teleop=leader, events=events, fps=FPS,
                teleop_action_processor=teleop_processor, robot_action_processor=action_processor,
                robot_observation_processor=observation_processor, dataset=active_dataset,
                control_time_s=float("inf"), single_task=TASK,
                display_data=preview, timer=timer,
            )
        finally:
            with lock:
                phase = None
        return decision

    listener = create_key_listener(on_key, controls_help="S=start, N=save, R=discard, Q=quit")
    if listener is None:
        raise RuntimeError("Keyboard controls are unavailable. Use an interactive desktop terminal.")
    try:
        while dataset.num_episodes < limit:
            index = dataset.num_episodes
            if run_phase("ready", f"Ready for episode {index}. S=start, Q=quit.") != "start":
                break
            start_episode(robot)
            timer = CycleTimer(FPS, records_data=True)
            decision = run_phase(
                "recording", f"Recording episode {index}. N=save, R=discard, Q=quit.",
                active_dataset=dataset, timer=timer,
            )
            timer.log_run_summary()
            # LeRobot logs queue drops and continues, so reject an incomplete
            # episode before its video and joint timestamps are committed.
            streaming_encoder = dataset.writer._streaming_encoder
            dropped = sum(streaming_encoder._dropped_frames.values()) if streaming_encoder else 0
            if decision == "save" and dropped:
                print(f"Encoder dropped {dropped} frames. Record this episode again.", flush=True)
                decision = "discard"
            if decision == "save" and dataset.has_pending_frames():
                print(f"Saving episode {index}. Arm control is paused; please wait.", flush=True)
                save_started = time.perf_counter()
                dataset.save_episode(parallel_encoding=False)
                save_seconds = time.perf_counter() - save_started
                print(f"Saved {dataset.num_episodes}/{limit} episodes in {save_seconds:.1f}s.", flush=True)
            else:
                dataset.clear_episode_buffer()
                print(f"Episode {index} discarded.", flush=True)
            if quitting:
                break
    finally:
        listener.stop()


def record(args, cameras):
    from lerobot.cameras.configs import Cv2Backends
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets import LeRobotDataset, VideoEncodingManager
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
    from lerobot.utils.constants import ACTION, OBS_STR
    from lerobot.utils.feature_utils import combine_feature_dicts, hw_to_dataset_features
    from lerobot.utils.utils import init_logging
    from lerobot.utils.visualization_utils import init_visualization, shutdown_visualization

    class RecordingFollower(SO101Follower):
        def get_observation(self):
            return read_observation_with_retry(super().get_observation)

    init_logging()
    robot = RecordingFollower(SO101FollowerConfig(
        port=args.follower, id=FOLLOWER_ID,
        cameras={
            name: OpenCVCameraConfig(backend=Cv2Backends.DSHOW, **config)
            for name, config in cameras.items()
        },
    ))
    leader = SO101Leader(SO101LeaderConfig(port=args.leader, id=LEADER_ID))
    features = combine_feature_dicts(
        hw_to_dataset_features(robot.action_features, ACTION),
        hw_to_dataset_features(robot.observation_features, OBS_STR),
    )
    encoder = RGBEncoderConfig(vcodec="h264", preset="ultrafast", crf=23, g=30)
    encoder.validate()
    repo_id = f"local/gomoku_black_cube_8x8_x1_y6_3cam_{datetime.now():%Y%m%d_%H%M%S}"
    streaming = not args.deferred_encoding
    dataset = LeRobotDataset.create(
        repo_id=repo_id, fps=FPS, robot_type=robot.robot_type, features=features,
        use_videos=True, rgb_encoder=encoder, streaming_encoding=streaming,
        image_writer_threads=0 if streaming else len(cameras) * 4,
        encoder_threads=1 if streaming else 2,
    )

    cleanup_errors = []

    def close_device(name, device):
        if not device.is_connected:
            return
        try:
            device.disconnect()
        except Exception as exc:
            cleanup_errors.append(name)
            logger.error("Could not disconnect %s: %s", name, exc)

    with VideoEncodingManager(dataset), ExitStack() as resources:
        if args.preview:
            init_visualization("rerun")
            resources.callback(shutdown_visualization, "rerun")
        for name, camera in robot.cameras.items():
            resources.callback(close_device, name, camera)
        for arm in (leader, robot):
            resources.callback(close_device, f"{arm.id} motor bus", arm.bus)
            arm.bus.connect()
            if not arm.bus.is_calibrated:
                raise RuntimeError(f"Motor calibration differs from the saved file for {arm.id}.")
        for camera in robot.cameras.values():
            camera.connect()
        leader.configure()
        robot.configure()
        print(f"Dataset folder: {dataset.root}", flush=True)
        record_episodes(robot, leader, dataset, args.episodes, args.preview)
    if cleanup_errors:
        raise RuntimeError(f"Could not cleanly disconnect {', '.join(cleanup_errors)}.")
    print(f"Finished with {dataset.num_episodes} saved episodes in {dataset.root}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--follower", default="COM12")
    parser.add_argument("--leader", default="COM13")
    parser.add_argument("--check-arms", action="store_true",
                        help="Only compare the two motor calibrations with the saved files")
    parser.add_argument("--preview", action="store_true", help="Show Rerun live preview")
    parser.add_argument("--deferred-encoding", action="store_true",
                        help="Encode videos after each episode instead of during recording")
    args = parser.parse_args()
    if args.episodes < 1 or args.follower.upper() == args.leader.upper():
        parser.error("Choose at least one episode and two different COM ports.")

    print(f"Follower: {args.follower} ({FOLLOWER_ID}), leader: {args.leader} ({LEADER_ID})", flush=True)
    check = subprocess.run([
        sys.executable, str(TELEOPERATE), "--check-only",
        "--follower", args.follower.upper().removeprefix("COM"),
        "--leader", args.leader.upper().removeprefix("COM"),
        "--follower-id", FOLLOWER_ID, "--leader-id", LEADER_ID,
    ])
    if check.returncode or args.check_arms:
        return check.returncode

    try:
        cameras = camera_configs()
    except ValueError as exc:
        parser.error(str(exc))
    for name, config in cameras.items():
        print(f"{name} (DirectShow {config['index_or_path']})", flush=True)

    return record(args, cameras)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Interrupted. An episode still being recorded or saved may be incomplete.")
    except CameraFrameTimeout as exc:
        sys.exit(f"Recording stopped because a camera stopped delivering fresh frames: {exc}\n"
                 "Previously saved episodes are in the dataset folder shown above.")
    except ConnectionError as exc:
        sys.exit(f"Arm communication failed: {exc}\nCheck motor power before trying again.")
