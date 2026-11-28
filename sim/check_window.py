"""Exercise board-only move input alongside the persistent MuJoCo viewer."""

import time
import unittest
from unittest.mock import patch

import mujoco.viewer

from .board_panel import BoardPanel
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
        x = 40 + 31 * (ord(cell[0]) - ord("A"))
        y = 40 + 31 * (int(cell[1]) - 1)
        panel.board.event_generate("<Button-1>", x=x, y=y, when="now")

    def test_only_panel_clicks_make_moves(self):
        game = self.open_game()
        panel = BoardPanel(game)
        self.addCleanup(panel.close)
        panel.update()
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
        panel = BoardPanel(game)
        self.addCleanup(panel.close)
        panel.update()
        self.click(panel, "E1")
        panel.update()
        self.assertEqual(game.match.game.outcome, "black")
        self.click(panel, "G2")
        self.assertNotIn("G2", game.match.game.board)
        self.assertTrue(game.viewer.is_running())

    def test_interactive_opens_both_windows_by_default(self):
        update = BoardPanel.update

        def inspect_and_close(panel):
            update(panel)
            self.assertTrue(panel.root.winfo_viewable())
            self.assertTrue(panel.game.viewer.is_running())
            panel.close()

        with patch.object(BoardPanel, "update", autospec=True, side_effect=inspect_and_close) as pump:
            self.assertEqual(main(["--interactive"]), 0)
        pump.assert_called_once()


if __name__ == "__main__":
    unittest.main()
