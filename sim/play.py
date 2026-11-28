"""Play an 8x8 game or execute one robot move and print its measured result."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .game import Game
from .placement import Placer
from .scene import CUBE_RGBA, load_scene


class Match:
    def __init__(self, moves=()):
        self.game = Game(moves)
        self.model = self.data = None
        self.placed = set()
        self.checkpoint = None

    def _activate(self, cell, location, color):
        name = "at_" + cell
        self.model.body_gravcomp[self.model.body(name).id] = 0
        self.model.geom(name).rgba[:] = CUBE_RGBA[color]
        joint = self.data.joint(name + "_free")
        joint.qpos[:] = [*self.data.site(location).xpos, 1, 0, 0, 0]
        joint.qvel[:] = 0

    def sync_board(self):
        """Introduce newly entered moves, leaving all existing cubes in place."""
        if self.model is None:
            self.model, self.data = load_scene(reserve_cubes=True)
        for cell, color in self.game.board.items():
            if cell not in self.placed:
                self._activate(cell, cell, color)
                self.placed.add(cell)
        mujoco.mj_forward(self.model, self.data)

    def human_move(self, cell):
        if self.game.turn != "black":
            raise ValueError("It is the robot's turn")
        self.game.play(cell)
        self.sync_board()

    def robot_frames(self, target, *, image=None):
        """Yield simulation timestamps for UI playback, return the verified move."""
        game = self.game
        target = game.validate(target)
        color = game.turn
        self.sync_board()
        model, data = self.model, self.data
        state_type = mujoco.mjtState.mjSTATE_INTEGRATION
        if self.checkpoint is not None:
            # Preserve the failed scene for inspection until the next attempt.
            previous, state = self.checkpoint
            name = "at_" + previous
            model.body_gravcomp[model.body(name).id] = 1
            model.geom(name).rgba[:] = 0
            mujoco.mj_setState(model, data, state, state_type)
            mujoco.mj_forward(model, data)
        state = np.empty(mujoco.mj_stateSize(model, state_type))
        mujoco.mj_getState(model, data, state, state_type)
        self.checkpoint = target, state
        self._activate(target, "cube_supply", color)
        mujoco.mj_forward(model, data)
        result = yield from Placer(model, data).placement_frames(target, game.board, "at_" + target)
        if result["success"]:
            game.play(target)
            self.placed.add(target)
            self.checkpoint = None
        if image:
            path = Path(image)
            path.parent.mkdir(parents=True, exist_ok=True)
            with mujoco.Renderer(model, 480, 640) as renderer:
                renderer.update_scene(data, camera="camera1")
                Image.fromarray(renderer.render()).save(path)
        return {**result, "color": color, "moves_played": len(game.board),
                "outcome": game.outcome}

    def robot_move(self, target=None, *, watch=False, image=None):
        target = self.game.choose_move() if target is None else self.game.validate(target)
        if watch:
            from .game_window import run_window
            return run_window(self, target=target, image=image)
        frames = self.robot_frames(target, image=image)
        while True:
            try:
                next(frames)
            except StopIteration as done:
                return done.value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--interactive", action="store_true",
                      help="Play black in a separate board window and watch the robot in MuJoCo")
    mode.add_argument("--target", help="Play a coordinate supplied by an external engine")
    # Older launch commands explicitly requested the now-standard board window.
    parser.add_argument("--board-panel", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--moves", nargs="*", default=[], help="Prior moves in alternating order")
    parser.add_argument("--watch", action="store_true", help="Keep the simulation window open")
    parser.add_argument("--image", type=Path, help="Write the last robot turn's camera1 image")
    args = parser.parse_args(argv)
    if args.board_panel and not args.interactive:
        parser.error("--board-panel requires --interactive")
    try:
        match = Match(args.moves)
        if args.target is not None:
            match.game.validate(args.target)
    except ValueError as error:
        parser.error(str(error))

    if args.interactive:
        from .game_window import run_window
        result = run_window(match, image=args.image)
        return int(result is not None and not result["success"])
    if match.game.outcome:
        print(json.dumps({"outcome": match.game.outcome, "moves_played": len(match.game.board)}))
        return 0
    result = match.robot_move(args.target, watch=args.watch, image=args.image)
    print(json.dumps(result))
    return int(not result["success"])


if __name__ == "__main__":
    raise SystemExit(main())
