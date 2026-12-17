"""Launch LeLab with a browser page for goal-conditioned ACT pick and place."""

import argparse
import asyncio
from contextlib import suppress
from functools import partial
import json
import logging
from pathlib import Path
from queue import Queue
from threading import Event, Lock, Thread
from typing import Literal

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from act_pick_and_place_test import ChunkPolicy, JOINTS, STATE, joint_positions, make_robot, return_to, run
from label_cells import TASK

ASSETS = Path(__file__).with_name("lelab_cell_placement_ui")
PREFIX = "/cell-placement"
Cell = Literal["A1", "B1", "C1", "A2", "B2", "C2", "A3", "B3", "C3"]
logger = logging.getLogger(__name__)


class SessionRequest(BaseModel):
    robot: str
    job: str
    step: int = Field(ge=0)
    attempt_seconds: float = Field(default=25, gt=0, le=120)
    retries: int = Field(default=0, ge=0, le=5)
    return_home: bool = True


class MoveRequest(BaseModel):
    cell: Cell


def check_checkpoint(config, profile):
    features = config.get("input_features", {})
    if config.get("type") != "act" or features.get(STATE, {}).get("shape") != [len(JOINTS) + 2]:
        raise ValueError("Choose an ACT checkpoint trained with goal_col and goal_row.")
    cameras = {camera["name"]: camera for camera in profile.get("cameras", [])}
    used_indices = set()
    for key, feature in features.items():
        if not key.startswith("observation.images."):
            continue
        name = key.removeprefix("observation.images.")
        camera = cameras.get(name)
        if camera is None:
            raise ValueError(f"Add {name} to this robot in LeLab Calibration.")
        width, height = camera["width"], camera["height"]
        if camera.get("rotation", 0) in (90, -90, 270):
            width, height = height, width
        if feature.get("shape") != [3, height, width]:
            raise ValueError(f"Check {name} resolution and rotation in LeLab Calibration.")
        index = camera.get("camera_index")
        if camera.get("type") != "opencv" or index is None or index in used_indices:
            raise ValueError("Assign a separate OpenCV camera to each checkpoint camera.")
        used_indices.add(index)


def disconnect_robot(robot):
    if robot.is_connected:
        robot.disconnect()
        return
    # A failed connection may leave a camera or the serial bus open.
    for camera in robot.cameras.values():
        if camera.is_connected:
            with suppress(Exception):
                camera.disconnect()
    if robot.bus.is_connected:
        robot.bus.disconnect(disable_torque=False)


def open_session(profile, checkpoint, check_stop, *, preferred_device="auto"):
    import numpy as np
    import torch
    from lelab.rollout import _resolve_policy_path

    device = preferred_device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this LeLab environment.")
    path = Path(_resolve_policy_path(checkpoint.ref))
    config = json.loads((path / "config.json").read_text())
    check_checkpoint(config, profile)
    check_stop()
    cameras = [camera["name"] for camera in profile.get("cameras", [])]
    policy = ChunkPolicy(path, device, "", cameras, "B2")
    if device == "cuda":
        # Initialize the CUDA kernels before connecting to the physical arm.
        observation = {f"{joint}.pos": 0.0 for joint in JOINTS}
        for name in policy.cameras:
            channels, height, width = config["input_features"][f"observation.images.{name}"]["shape"]
            observation[name] = np.zeros((height, width, channels), dtype=np.uint8)
        check_stop()
        policy.act(observation)
        policy.reset()
    check_stop()
    robot = make_robot(profile, profile["follower_port"], Path(profile["follower_config"]).stem,
                       policy.cameras, hold_torque=True, max_relative_target=None)
    return policy, robot, device


class PlacementSession:
    def __init__(self, opener=open_session):
        self.opener = opener
        self.lock = Lock()
        self.phase = "idle"
        self.cell = self.result = self.error = self.device = None
        self.thread = None

    def status(self):
        with self.lock:
            return dict(active=self.thread is not None, phase=self.phase, cell=self.cell,
                        result=self.result, error=self.error, device=self.device)

    def start(self, profile, checkpoint, options):
        with self.lock:
            if self.thread is not None:
                raise HTTPException(409, "A placement session is already open.")
            self.stop_requested = Event()
            self.commands = Queue()
            self.cell = self.result = self.error = self.device = None
            self.phase = "loading"
            self.thread = Thread(target=self.worker, args=(profile, checkpoint, options))
            self.thread.start()

    def move(self, cell):
        with self.lock:
            if self.phase != "ready":
                raise HTTPException(409, "Wait for the session to be ready.")
            self.cell, self.phase = cell, "moving"
            self.commands.put(cell)

    def stop(self):
        with self.lock:
            if self.thread is not None and self.phase != "stopping":
                self.stop_requested.set()
                self.phase = "stopping"
                self.commands.put(None)
            return self.thread

    def check_stop(self):
        if self.stop_requested.is_set():
            raise InterruptedError

    def worker(self, profile, checkpoint, options):
        robot = error = None
        try:
            policy, robot, device = self.opener(profile, checkpoint, self.check_stop)
            self.check_stop()
            if not robot.calibration:
                raise ValueError("The follower has no saved calibration. Check LeLab Calibration.")
            robot.connect(calibrate=False)
            if not robot.is_calibrated:
                raise ValueError("Follower calibration does not match the saved configuration.")
            self.check_stop()
            home = joint_positions(robot.get_observation())
            with self.lock:
                self.check_stop()
                self.phase, self.device = "ready", device
            while True:
                cell = self.commands.get()
                self.check_stop()
                policy.set_target(cell, TASK.format(cell))
                result = run(robot, policy, fps=30, attempt_frames=max(1, round(options.attempt_seconds * 30)),
                             retries=options.retries, check_stop=self.check_stop, log=logger.info)
                if options.return_home:
                    return_to(robot, home, seconds=4, check_stop=self.check_stop)
                with self.lock:
                    self.check_stop()
                    self.result = {"cell": cell, "grasped": result["grasped"],
                                   "retries": result["retries_used"]}
                    self.phase = "ready"
        except InterruptedError:
            pass
        except Exception as exc:
            logger.exception("Cell placement failed")
            error = str(exc)
        finally:
            if robot is not None:
                try:
                    disconnect_robot(robot)
                except Exception as exc:
                    logger.exception("Could not disconnect the follower")
                    error = error or str(exc)
            with self.lock:
                self.error = error
                self.phase = "error" if error else "idle"
                self.thread = None


def create_app(preferred_device="auto"):
    from lelab import server
    from lelab.jobs import JobNotFoundError, _read_checkpoint_config

    app = server.app
    session = PlacementSession(partial(open_session, preferred_device=preferred_device))
    gate = asyncio.Lock()
    native_starts = {"/move-arm", "/start-replay", "/start-inference", "/start-recording", "/start-calibration"}
    native_status = {
        "teleoperation": server.handle_teleoperation_status,
        "replay": server.handle_replay_status,
        "inference": server.handle_inference_status,
        "recording": server.handle_recording_status,
        "calibration": server.calibration_status,
    }
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def protect_robot(request, call_next):
        path = request.url.path.rstrip("/")
        if request.method == "POST" and path.startswith(f"{PREFIX}/"):
            if request.headers.get("origin") != str(request.base_url).rstrip("/"):
                return JSONResponse({"detail": "Open this page from the local LeLab address."}, status_code=403)
        if request.method == "POST" and path in native_starts | {f"{PREFIX}/session"}:
            async with gate:
                if session.status()["active"]:
                    return JSONResponse({"detail": "End the cell placement session first."}, status_code=409)
                return await call_next(request)
        return await call_next(request)

    @app.on_event("shutdown")
    async def stop_placement():
        worker = session.stop()
        if worker is not None:
            await asyncio.to_thread(worker.join)

    @app.get("/")
    def landing():
        index = server.FRONTEND_DIST / "index.html"
        if not index.is_file():
            raise HTTPException(503, "LeLab frontend bundle is missing.")
        html = index.read_text()
        html = html.replace("</head>", f'<link rel="stylesheet" href="{PREFIX}/style.css"></head>')
        html = html.replace("</body>", f'<a class="lelab-cell-link" href="{PREFIX}">ACT Cell Placement</a></body>')
        return HTMLResponse(html)

    @app.get(PREFIX)
    def page():
        return FileResponse(ASSETS / "index.html")

    @app.get(f"{PREFIX}/style.css")
    def style():
        return FileResponse(ASSETS / "style.css")

    @app.get(f"{PREFIX}/app.js")
    def script():
        return FileResponse(ASSETS / "app.js")

    def get_selection(robot_name, job, step):
        if not server.is_valid_robot_name(robot_name):
            raise HTTPException(400, "Invalid robot profile.")
        profile = server.get_robot_record(robot_name)
        if profile is None:
            raise HTTPException(404, "Robot profile not found.")
        if not profile.get("follower_port") or not profile.get("follower_config"):
            raise HTTPException(400, "Configure the follower port and calibration in LeLab.")
        try:
            checkpoints = server.job_registry.list_checkpoints(job)
        except JobNotFoundError as exc:
            raise HTTPException(404, "Model job not found.") from exc
        checkpoint = next((entry for entry in checkpoints if entry.step == step), None)
        if checkpoint is None:
            raise HTTPException(404, "Checkpoint not found.")
        try:
            check_checkpoint(_read_checkpoint_config(checkpoint), profile)
        except Exception as exc:
            raise HTTPException(400, str(exc)) from exc
        return profile, checkpoint

    @app.get(f"{PREFIX}/check")
    def compatible(robot: str, job: str, step: int):
        get_selection(robot, job, step)
        return {"compatible": True}

    @app.get(f"{PREFIX}/status")
    def status():
        return session.status()

    @app.post(f"{PREFIX}/session", status_code=202)
    def start(options: SessionRequest):
        for name, get_status in native_status.items():
            if get_status().get(f"{name}_active"):
                raise HTTPException(409, f"Stop LeLab {name} before opening a placement session.")
        profile, checkpoint = get_selection(options.robot, options.job, options.step)
        session.start(profile, checkpoint, options)
        return session.status()

    @app.post(f"{PREFIX}/move", status_code=202)
    def move(request: MoveRequest):
        session.move(request.cell)
        return session.status()

    @app.post(f"{PREFIX}/stop")
    def stop():
        session.stop()
        return session.status()

    # The upstream catch-all static mount must stay after these routes.
    routes = app.router.routes
    for route in list(routes):
        if route.name == "frontend":
            routes.remove(route)
    if (server.FRONTEND_DIST / "index.html").is_file():
        app.mount("/", server.SPAStaticFiles(directory=server.FRONTEND_DIST, html=True), name="frontend")
    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                        help="Inference device; cuda requires a working CUDA runtime.")
    args = parser.parse_args()
    uvicorn.run(create_app(args.device), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
