"""Display the robot in MuJoCo and accept human moves from the board window."""

import json
from threading import Event
import time

import glfw
import mujoco
import mujoco.viewer
import numpy as np

from .game import BOARD_SIZE, CELLS, COLUMNS


class NativeGame:
    def __init__(self, match, viewer, *, target=None, image=None):
        self.match, self.viewer = match, viewer
        self.target, self.image = target, image
        self.frames = self.pending = self.result = None
        self.next_frame = 0
        self.overlay = None
        self.centers = np.array([match.data.site(cell).xpos.copy() for cell in CELLS])
        with viewer.lock():
            viewer.cam.lookat[:] = [-.04, .012, .055]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = .56, -88, -48
        if not match.game.outcome and (target is not None or match.game.turn == "white"):
            self.start_robot()
        self.update_overlay()

    @property
    def status(self):
        game = self.match.game
        if self.pending:
            return f"Robot placing {self.pending}", f"로봇 착수 중 · {self.pending}"
        if self.result and not self.result["success"]:
            return "Placement failed. Press Enter to retry.", "착수 실패 · 뷰어에서 Enter로 재시도"
        if game.outcome:
            return ({"black": ("Black wins", "흑 승리"), "white": ("White wins", "백 승리"),
                     "draw": ("Draw", "무승부")})[game.outcome]
        if self.target is not None:
            return f"Placed at {self.target}", f"{self.target} 착수 완료"
        return "Black to play in the board window", "흑의 차례 · 빈칸 클릭"

    def update_overlay(self):
        last = next(reversed(self.match.game.board), None)
        signature = (self.status[0], last)
        if signature == self.overlay:
            return
        self.overlay = signature
        text = self.status[0] + (f"\nLast move: {last}" if last else "")
        self.viewer.set_texts((mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                               text, ""))
        with self.viewer.lock():
            scene = self.viewer.user_scn
            scene.ngeom = 0
            # Board notation follows the physical site positions as the camera rotates.
            column_step = self.centers[1] - self.centers[0]
            row_step = self.centers[BOARD_SIZE] - self.centers[0]
            for i, column in enumerate(COLUMNS):
                for label, pos in ((column, self.centers[i] - .72 * row_step),
                                   (str(i + 1), self.centers[i * BOARD_SIZE] - .72 * column_step)):
                    geom = scene.geoms[scene.ngeom]
                    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LABEL, np.zeros(3),
                                        pos + [0, 0, .005], np.eye(3).ravel(), [.1, .2, .2, 1])
                    geom.label = label
                    scene.ngeom += 1
            if self.pending:
                pos = self.match.data.site(self.pending).xpos + [0, 0, .0004]
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER,
                                    [.007, .0003, 0], pos, np.eye(3).ravel(), [0, .75, .52, .8])
                scene.ngeom += 1

    def play_cell(self, cell):
        game = self.match.game
        if (self.target is not None or self.frames is not None or game.outcome or
                game.turn != "black" or cell in game.board):
            return
        with self.viewer.lock():
            self.match.human_move(cell)
        if not game.outcome:
            self.start_robot()

    def start_robot(self):
        self.pending = self.target or self.match.game.choose_move()
        self.frames = self.match.robot_frames(self.pending, image=self.image)
        self.epoch = self.next_frame = None
        self.result = None

    def tick(self, retry=False):
        self.viewer.sync()
        if retry and self.result and not self.result["success"]:
            self.start_robot()
        now = time.monotonic()
        if self.frames is not None and (self.next_frame is None or now >= self.next_frame):
            try:
                with self.viewer.lock():
                    stamp = next(self.frames)
            except StopIteration as done:
                self.result = done.value
                self.pending = self.frames = None
                if self.target is None:
                    print(json.dumps(self.result), flush=True)
            else:
                if self.epoch is None:
                    self.epoch = now - stamp
                self.next_frame = self.epoch + stamp
        self.update_overlay()


def run_window(match, *, target=None, image=None):
    match.sync_board()
    retry = Event()

    def key_pressed(key):
        if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            retry.set()

    with mujoco.viewer.launch_passive(match.model, match.data, key_callback=key_pressed,
                                      show_right_ui=False) as viewer:
        game = NativeGame(match, viewer, target=target, image=image)
        panel = None
        try:
            if target is None:
                from .board_panel import create_board_panel
                panel = create_board_panel(game)
            while viewer.is_running():
                pressed = retry.is_set()
                if pressed:
                    retry.clear()
                if panel is not None:
                    panel.update()
                    if panel.root is None:
                        break
                game.tick(retry=pressed)
                time.sleep(.01 if game.frames is not None else .03)
        finally:
            if game.frames is not None:
                game.frames.close()
            if panel is not None:
                panel.close()
    if target is not None and game.result is None:
        return dict(target=target, observed=None, success=False, status="cancelled")
    return game.result
