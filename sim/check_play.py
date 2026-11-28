"""Regression checks for the game-to-physics handoff. Run in gomoku-vla."""

import unittest
from unittest.mock import patch

import mujoco

from .game import CELLS, Game
from .placement import Placer
from .play import Match
from .scene import load_scene


class GameChecks(unittest.TestCase):
    def test_choose_win_before_block(self):
        game = Game("A4 A3 B4 B3 C4 C3 D4 D3".split())
        self.assertEqual(game.choose_move(), "E4")
        game.play("e4")
        self.assertEqual(game.outcome, "black")
        with self.assertRaises(ValueError):
            game.play("E3")

    def test_blocks_forced_win(self):
        game = Game("H8 A2 F4 B2 D5 C2 G6 D2".split())
        self.assertEqual(game.choose_move(), "E2")

    def test_checks_all_four_directions(self):
        for line in ("A3 B3 C3 D3 E3", "C1 C2 C3 C4 C5",
                     "A1 B2 C3 D4 E5", "F2 E3 D4 C5 B6"):
            game = Game()
            for black, white in zip(line.split(), ["H1", "H2", "G1", "G2", None]):
                game.play(black)
                if white is not None:
                    game.play(white)
            self.assertEqual(game.outcome, "black")

    def test_invalid_target_is_rejected_before_motion(self):
        match = Match(["D4"])
        for cell in ("d4", "A9", "I1"):
            with self.assertRaises(ValueError), patch("sim.play.load_scene") as load:
                match.robot_move(cell)
            load.assert_not_called()
        self.assertEqual(match.game.turn, "white")

    def test_failure_does_not_commit_move(self):
        match = Match(["D4"])
        def failed_placement(*args):
            yield 0
            return {"success": False}

        with patch("sim.play.Placer.placement_frames", failed_placement):
            self.assertFalse(match.robot_move()["success"])
        self.assertEqual(match.game.board, {"D4": "black"})
        self.assertEqual(match.game.turn, "white")
        self.assertTrue(match.robot_move()["success"])

    def test_consecutive_turns_share_the_workcell(self):
        match = Match()
        match.human_move("D4")
        model, data = match.model, match.data
        first = match.robot_move()
        self.assertTrue(first["success"], first)
        parked_time = data.time
        robot_cube = data.joint("at_" + first["observed"] + "_free").qpos.copy()
        match.human_move("E5")
        self.assertEqual(parked_time, data.time)
        self.assertEqual(list(robot_cube), list(data.joint("at_" + first["observed"] + "_free").qpos))
        second = match.robot_move()
        self.assertTrue(second["success"], second)
        self.assertIs(model, match.model)
        self.assertIs(data, match.data)
        self.assertGreater(data.time, parked_time)

    def test_robot_completes_five(self):
        match = Match("A4 B3 B4 C3 C4 F2 D4 G2".split())
        result = match.robot_move()
        self.assertTrue(result["success"], result)
        self.assertEqual((result["target"], result["observed"]), ("E4", "E4"))
        self.assertEqual(result["displaced"], [])
        self.assertEqual(result["outcome"], "black")
        self.assertEqual(result["moves_played"], 9)

    def test_jaw_clears_neighbor_in_crowded_game(self):
        match = Match("D4 E4 D5 D3 F5 E5 E6 C4 G4 D7 E2 F3 E3 F2 F4 G5 F6 F7 G6".split())
        result = match.robot_move()
        self.assertTrue(result["success"], result)
        self.assertEqual(result["observed"], "D6")
        self.assertEqual(result["displaced"], [])


class PlacementChecks(unittest.TestCase):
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
