"""Regression checks for the game-to-physics handoff. Run in gomoku-vla."""

import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np

from .board_policy import BUNDLED_BOARD, BoardPolicy, evaluate
from .game import CELLS, Game
from .placement import Placer
from .play import Match
from .scene import DEFAULT_LAYOUT, load_scene


class GameChecks(unittest.TestCase):
    def test_bundled_policy_cannot_lose_from_either_side(self):
        policy = BoardPolicy.load(BUNDLED_BOARD)
        for color in ("black", "white"):
            with self.subTest(color=color):
                result = evaluate(policy, color)
                self.assertGreater(result["wins"], 0)
                self.assertGreater(result["draws"], 0)
                self.assertEqual(result["losses"], 0)

    def test_choose_win_before_block(self):
        game = Game("A1 A2 B1 B2".split())
        self.assertEqual(game.choose_move(), "C1")
        game.play("c1")
        self.assertEqual(game.outcome, "black")
        with self.assertRaises(ValueError):
            game.play("C2")

    def test_blocks_forced_win(self):
        game = Game("A1 B2 C3 C2".split())
        self.assertEqual(game.choose_move(), "A2")

    def test_checks_all_four_directions(self):
        for moves in ("A3 A1 B3 B1 C3", "C1 A1 C2 A2 C3",
                      "A1 B1 B2 C1 C3", "C1 A1 B2 A2 A3"):
            with self.subTest(moves=moves):
                self.assertEqual(Game(moves.split()).outcome, "black")

    def test_invalid_target_is_rejected_before_motion(self):
        match = Match(["B2"])
        for cell in ("b2", "A4", "D1"):
            with self.assertRaises(ValueError), patch("sim.play.load_scene") as load:
                match.robot_move(cell)
            load.assert_not_called()
        self.assertEqual(match.game.turn, "white")

    def test_failure_does_not_commit_move(self):
        match = Match(["B2"])
        def failed_placement(*args):
            yield 0
            return {"success": False}

        with patch("sim.play.Placer.placement_frames", failed_placement):
            self.assertFalse(match.robot_move()["success"])
        self.assertEqual(match.model.geom("pickup_stone_print").rgba[3], 0)
        self.assertEqual(match.game.board, {"B2": "black"})
        self.assertEqual(match.game.turn, "white")
        self.assertTrue(match.robot_move()["success"])
        self.assertEqual(match.model.geom("pickup_stone_print").rgba[3], 1)
        np.testing.assert_allclose(match.data.body("pickup_stone").xpos,
                                   match.data.body("supply_area").xpos)

    def test_act_inference_error_preserves_turn_for_ik_retry(self):
        match = Match(["A1"])
        match.arm_policy = Mock()
        match.arm_policy.placement_frames.side_effect = KeyError("observation.state")
        result = match.robot_move()
        match.arm_policy.placement_frames.assert_called_once_with(
            match.model, match.data, "B2", match.game.board, "at_B2")
        self.assertEqual(result["status"], "inference_error")
        self.assertEqual(match.game.board, {"A1": "black"})
        self.assertEqual(match.game.turn, "white")
        match.arm_policy = None
        self.assertTrue(match.robot_move()["success"])

    def test_human_places_black_stone_without_table_stock(self):
        match = Match(layout=DEFAULT_LAYOUT.with_name("layout_single_tray.json"))
        match.sync_board()
        with self.assertRaises(KeyError):
            match.model.body("stock_black_1")
        match.human_move("B2")
        np.testing.assert_allclose(match.data.body("at_B2").xpos, match.data.site("B2").xpos)
        self.assertEqual(match.model.geom("at_B2_print").rgba[3], 1)
        result = match.robot_move()
        self.assertTrue(result["success"], result)
        self.assertEqual(match.model.geom("stock_white_1_print").rgba[3], 1)
        with self.assertRaises(KeyError):
            match.model.body("stock_white_2")
        np.testing.assert_allclose(match.data.body("stock_white_1").xpos,
                                   match.data.site("single_tray_supply").xpos)

    def test_consecutive_turns_share_the_workcell(self):
        match = Match()
        match.human_move("B2")
        model, data = match.model, match.data
        first = match.robot_move()
        self.assertTrue(first["success"], first)
        np.testing.assert_allclose(model.geom("at_B2_print").rgba, [.07, .07, .075, 1])
        for name in ("at_" + first["observed"] + "_print", "pickup_stone_print"):
            np.testing.assert_allclose(model.geom(name).rgba, [.98, .98, .98, 1])
        parked_time = data.time
        robot_cube = data.joint("at_" + first["observed"] + "_free").qpos.copy()
        match.human_move("A3")
        self.assertEqual(parked_time, data.time)
        self.assertEqual(list(robot_cube), list(data.joint("at_" + first["observed"] + "_free").qpos))
        second = match.robot_move()
        self.assertTrue(second["success"], second)
        self.assertIs(model, match.model)
        self.assertIs(data, match.data)
        self.assertGreater(data.time, parked_time)

    def test_robot_completes_three(self):
        match = Match("A2 A1 B2 B1 C3".split())
        result = match.robot_move()
        self.assertTrue(result["success"], result)
        self.assertEqual((result["target"], result["observed"]), ("C1", "C1"))
        self.assertEqual(result["displaced"], [])
        self.assertEqual(result["outcome"], "white")
        self.assertEqual(result["moves_played"], 6)

    def test_robot_last_move_draws_without_disturbing_neighbors(self):
        match = Match("A1 B1 C1 B2 A2 C2 B3 A3".split())
        result = match.robot_move()
        self.assertTrue(result["success"], result)
        self.assertEqual(result["observed"], "C3")
        self.assertEqual(result["displaced"], [])
        self.assertEqual(result["outcome"], "draw")
        self.assertEqual(result["moves_played"], 9)


class PlacementChecks(unittest.TestCase):
    def test_single_pickup_preserves_neighboring_stock_on_occupied_boards(self):
        for used in range(5):
            occupied = dict.fromkeys(CELLS[:used], "white")
            model, data = load_scene(occupied=occupied)
            with self.subTest(white_moves=used):
                result = Placer(model, data).place("C3", occupied)
                self.assertTrue(result["success"], result)
                self.assertEqual(result["displaced"], [])

    def test_physical_placement_in_every_empty_cell(self):
        model, data = load_scene()
        self.assertEqual(model.nu, 6)
        self.assertFalse(any(model.body(i).name.startswith("leader_")
                             for i in range(model.nbody)))
        for cell in CELLS:
            with self.subTest(cell=cell):
                mujoco.mj_resetDataKeyframe(model, data, 0)
                mujoco.mj_forward(model, data)
                result = Placer(model, data).place(cell)
                self.assertTrue(result["success"], result)
                self.assertEqual(result["observed"], cell)


if __name__ == "__main__":
    unittest.main()
