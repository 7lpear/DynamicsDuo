"""Exercise board-only move input alongside the persistent MuJoCo viewer."""

import time
import unittest
from unittest.mock import patch

import mujoco.viewer

from .board_panel import ProcessBoardPanel, create_board_panel
from .game_window import NativeGame
from .play import Match, main


class WindowChecks(unittest.TestCase):
    def open_game(self, moves=()):
        match = Match(moves)
        match.sync_board()
        handle = mujoco.viewer.launch_passive(match.model, match.data, show_right_ui=False)
        self.addCleanup(handle.close)
        game = NativeGame(match, handle)
        self.assertTrue(handle.is_running())
        return game

    def click(self, panel, cell):
        if isinstance(panel, ProcessBoardPanel):
            received = panel.received_moves
            panel.connection.send(("click", cell))
            deadline = time.monotonic() + 10
            while panel.received_moves == received and time.monotonic() < deadline:
                panel.update()
                time.sleep(.01)
            self.assertGreater(panel.received_moves, received)
            return
        x = 40 + 31 * (ord(cell[0]) - ord("A"))
        y = 40 + 31 * (int(cell[1]) - 1)
        panel.board.event_generate("<Button-1>", x=x, y=y, when="now")

    def open_panel(self, game):
        panel = create_board_panel(game)
        self.addCleanup(panel.close)
        deadline = time.monotonic() + 15
        while isinstance(panel, ProcessBoardPanel) and not panel.ready and time.monotonic() < deadline:
            panel.update()
            time.sleep(.01)
        if isinstance(panel, ProcessBoardPanel):
            self.assertTrue(panel.ready)
        panel.update()
        return panel

    def test_only_panel_clicks_make_moves(self):
        game = self.open_game()
        panel = self.open_panel(game)
        # Native selection on a playable pocket must leave the human turn open.
        with game.viewer.lock():
            game.viewer.perturb.select = game.match.model.body("gomoku_board").id
            game.viewer.perturb.localpos[:] = game.match.data.site("D4").xpos
        game.tick()
        self.assertEqual(game.match.game.board, {})
        for human, expected in [("D4", "E4"), ("E5", "C3")]:
            self.click(panel, human)
            self.assertEqual(game.match.game.board[human], "black")
            self.assertEqual(game.pending, expected)
            self.click(panel, "H8")
            self.assertNotIn("H8", game.match.game.board)
            deadline = time.monotonic() + 40
            while game.frames is not None and time.monotonic() < deadline:
                game.tick()
                panel.update()
                time.sleep(.005)
            self.assertTrue(game.result and game.result["success"], game.result)
            self.assertEqual(game.result["observed"], expected)
            self.click(panel, human)
            self.assertIsNone(game.pending)
            self.assertTrue(game.viewer.is_running())

    def test_panel_win_and_final_native_view(self):
        game = self.open_game("A1 A8 B1 B8 C1 C8 D1 D8".split())
        panel = self.open_panel(game)
        self.click(panel, "E1")
        panel.update()
        self.assertEqual(game.match.game.outcome, "black")
        self.click(panel, "G2")
        self.assertNotIn("G2", game.match.game.board)
        self.assertTrue(game.viewer.is_running())

    def test_interactive_opens_both_windows_by_default(self):
        def inspect_and_close(game):
            panel = self.open_panel(game)
            if isinstance(panel, ProcessBoardPanel):
                self.assertTrue(panel.process.is_alive())
            else:
                self.assertTrue(panel.root.winfo_viewable())
            self.assertTrue(game.viewer.is_running())
            panel.close()
            return panel

        with patch("sim.board_panel.create_board_panel", side_effect=inspect_and_close) as pump:
            self.assertEqual(main(["--interactive"]), 0)
        pump.assert_called_once()


if __name__ == "__main__":
    unittest.main()
