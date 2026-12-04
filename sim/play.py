"""Play tic-tac-toe or execute one robot move and print its measured result."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .board_policy import BUNDLED_BOARD, BoardPolicy
from .control import finish_frames
from .game import Game
from .placement import Placer
from .scene import CUBE_RGBA, DEFAULT_LAYOUT, load_scene, stock_name


class Match:
    def __init__(self, moves=(), *, board_model=BUNDLED_BOARD, arm_model=None, device="cpu",
                 layout=DEFAULT_LAYOUT):
        self.game = Game(moves)
        self.layout = layout
        self.model = self.data = None
        self.pickup_name = self.pickup_color = None
        self.placed = set()
        self.checkpoint = None
        self.single_tray_site = -1
        self.device = device
        self.arm_model = self.arm_policy = None
        self.set_models(board_model, arm_model)

    def set_models(self, board_model, arm_model):
        """Publish the pair together only after both checkpoints load."""
        board_model = Path(board_model).resolve() if board_model else None
        arm_model = Path(arm_model).resolve() if arm_model else None
        board = BoardPolicy.load(board_model) if board_model else None
        arm = self.arm_policy
        if arm_model != self.arm_model:
            arm = None
            if arm_model:
                try:
                    import torch
                    from .act_rollout import PlacementPolicy
                except ImportError as error:
                    raise ValueError(f'ACT 실행 환경이 필요합니다. python -m pip install "./sim[act]" ({error})') from error
                if self.device == "cpu":
                    torch.set_num_threads(min(4, torch.get_num_threads()))
                arm = PlacementPolicy(arm_model, self.device)
        self.board_model, self.board_policy = board_model, board
        self.arm_model, self.arm_policy = arm_model, arm

    def choose_move(self):
        return self.board_policy.choose_move(self.game) if self.board_policy else self.game.choose_move()

    def _set_stone_visible(self, name, visible):
        self.model.body_gravcomp[self.model.body(name).id] = int(not visible)
        self.model.geom(name + "_print").rgba[3] = float(visible)

    def _refill_pickup(self):
        joint = self.pickup_name + "_free"
        stock = self.data.joint(joint)
        if self.single_tray_site >= 0:
            site = self.model.site(self.single_tray_site)
            stock.qpos[:] = [*self.data.site(site.id).xpos, *self.data.xquat[site.bodyid.item()]]
        else:
            addr = self.model.joint(joint).qposadr.item()
            stock.qpos[:] = self.model.qpos0[addr:addr+7]
        stock.qvel[:] = 0
        self._set_stone_visible(self.pickup_name, True)

    def _take_stone(self, cell, color, *, by_hand=False):
        used = sum(self.game.board[c] == color for c in self.placed)
        source = self.pickup_name if color == self.pickup_color else stock_name(color, used)
        name = "at_" + cell
        active = self.data.joint(name + "_free")
        if by_hand and mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, source + "_free") < 0:
            active.qpos[:] = [*self.data.site(cell).xpos, 1, 0, 0, 0]
            active.qvel[:] = 0
            self.model.geom(name + "_print").rgba[:3] = CUBE_RGBA[color][:3]
            self._set_stone_visible(name, True)
            return None
        stock = self.data.joint(source + "_free")
        # Keep cell body names stable for recording and scoring. Hand over the
        # stock stone's actual pose and velocity, including any earlier disturbance.
        parked_pose = active.qpos.copy()
        active.qpos[:] = stock.qpos
        active.qvel[:] = stock.qvel
        stock.qpos[:] = parked_pose
        stock.qvel[:] = 0
        if by_hand:
            active.qpos[:] = [*self.data.site(cell).xpos, 1, 0, 0, 0]
            active.qvel[:] = 0
        self.model.geom(name + "_print").rgba[:3] = self.model.geom(source + "_print").rgba[:3]
        self._set_stone_visible(source, False)
        self._set_stone_visible(name, True)
        return source

    def sync_board(self, robot_color="white"):
        """Introduce newly entered moves, leaving all existing cubes in place."""
        if self.model is None:
            self.model, self.data = load_scene(self.layout, reserve_cubes=True, stone_color=robot_color)
            self.single_tray_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "single_tray_supply")
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pickup_stone") >= 0:
                self.pickup_name = "pickup_stone"
            elif self.single_tray_site >= 0:
                self.pickup_name = stock_name(robot_color, 0)
            if self.pickup_name:
                self.pickup_color = robot_color
        for cell, color in self.game.board.items():
            if cell not in self.placed:
                self._take_stone(cell, color, by_hand=True)
                self.placed.add(cell)
        # Stage one fresh cube for the next robot turn, including resumed games.
        if self.pickup_name and not self.game.outcome and self.checkpoint is None:
            if not self.model.geom(self.pickup_name + "_print").rgba[3]:
                self._refill_pickup()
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
        self.sync_board(robot_color=color)
        model, data = self.model, self.data
        state_type = mujoco.mjtState.mjSTATE_INTEGRATION
        if self.checkpoint is not None:
            # Preserve the failed scene for inspection until the next attempt.
            previous, source, state = self.checkpoint
            self._set_stone_visible("at_" + previous, False)
            self._set_stone_visible(source, True)
            mujoco.mj_setState(model, data, state, state_type)
            mujoco.mj_forward(model, data)
        state = np.empty(mujoco.mj_stateSize(model, state_type))
        mujoco.mj_getState(model, data, state, state_type)
        source = self._take_stone(target, color)
        self.checkpoint = target, source, state
        mujoco.mj_forward(model, data)
        stone = "at_" + target
        if self.arm_policy is None:
            result = yield from Placer(model, data).placement_frames(target, game.board, stone)
        else:
            try:
                result = yield from self.arm_policy.placement_frames(model, data, target, game.board, stone)
            except Exception as error:
                # A bad checkpoint/processor can fail on its first real observation.
                # Keep the scene and the pre-turn snapshot available for a retry.
                result = dict(target=target, observed=None, success=False, status="inference_error", error=str(error))
        if result["success"]:
            game.play(target)
            self.placed.add(target)
            self.checkpoint = None
            self.sync_board()
        if image:
            path = Path(image)
            path.parent.mkdir(parents=True, exist_ok=True)
            with mujoco.Renderer(model, 480, 640) as renderer:
                renderer.update_scene(data, camera="camera1")
                Image.fromarray(renderer.render()).save(path)
        return {**result, "board_model": str(self.board_model or "heuristic"),
                "arm_model": str(self.arm_model or "ik"), "color": color, "moves_played": len(game.board),
                "outcome": game.outcome}

    def robot_move(self, target=None, *, watch=False, image=None):
        target = self.choose_move() if target is None else self.game.validate(target)
        if watch:
            from .game_window import run_window
            return run_window(self, target=target, image=image)
        return finish_frames(self.robot_frames(target, image=image))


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
    parser.add_argument("--model-dir", type=Path, default=Path("models"), help="Folder to scan in the model picker")
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT, help="Workcell layout JSON")
    parser.add_argument("--board-model", type=Path, default=BUNDLED_BOARD, help="3x3 *.ttt.json checkpoint")
    parser.add_argument("--arm-model", type=Path, help="Local ACT pretrained model directory (default: IK)")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu", help="ACT inference device")
    parser.add_argument("--image", type=Path, help="Write the last robot turn's camera1 image")
    args = parser.parse_args(argv)
    if args.board_panel and not args.interactive:
        parser.error("--board-panel requires --interactive")
    try:
        match = Match(args.moves, board_model=args.board_model, arm_model=args.arm_model, device=args.device,
                      layout=args.layout)
        if args.target is not None:
            match.game.validate(args.target)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    if args.interactive:
        from .game_window import run_window
        result = run_window(match, image=args.image, model_dir=args.model_dir)
        return int(result is not None and not result["success"])
    if match.game.outcome:
        print(json.dumps({"outcome": match.game.outcome, "moves_played": len(match.game.board)}))
        return 0
    result = match.robot_move(args.target, watch=args.watch, image=args.image)
    print(json.dumps(result))
    return int(not result["success"])


if __name__ == "__main__":
    raise SystemExit(main())
