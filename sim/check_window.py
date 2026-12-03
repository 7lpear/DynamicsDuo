"""Exercise board-only move input alongside the persistent MuJoCo viewer."""

import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco.viewer

from .board_panel import ProcessBoardPanel, create_board_panel
from .board_policy import BUNDLED_BOARD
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
            received = panel.received_clicks
            panel.connection.send(("click", cell))
            deadline = time.monotonic() + 10
            while panel.received_clicks == received and time.monotonic() < deadline:
                panel.update()
                time.sleep(.01)
            self.assertGreater(panel.received_clicks, received)
            return
        x, y = panel.cell_center(cell)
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

    def pick_board(self, panel, path):
        if isinstance(panel, ProcessBoardPanel):
            revision = panel.game.model_revision
            panel.connection.send(("pick_board", path))
            deadline = time.monotonic() + 10
            while panel.game.model_revision == revision and time.monotonic() < deadline:
                panel.update()
                time.sleep(.01)
            self.assertGreater(panel.game.model_revision, revision)
        else:
            picker = panel.picker
            picker.refresh_button.invoke()
            picker.board_box.set(next(label for label, model in picker.boards.items() if model == path))
            panel.update()
            picker.apply_button.invoke()
        panel.update()

    def test_only_panel_clicks_make_moves(self):
        game = self.open_game()
        game.apply_models(BUNDLED_BOARD, None)
        panel = self.open_panel(game)
        # Native selection on a playable pocket must leave the human turn open.
        with game.viewer.lock():
            game.viewer.perturb.select = game.match.model.body("gomoku_board").id
            game.viewer.perturb.localpos[:] = game.match.data.site("B2").xpos
        game.tick()
        self.assertEqual(game.match.game.board, {})
        for human, expected in [("B2", "A1"), ("A3", "C1")]:
            self.click(panel, human)
            self.assertEqual(game.match.game.board[human], "black")
            self.assertEqual(game.pending, expected)
            self.click(panel, "C3")
            self.assertNotIn("C3", game.match.game.board)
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
        game = self.open_game("A1 A3 B1 B3".split())
        game.apply_models(BUNDLED_BOARD, None)
        panel = self.open_panel(game)
        self.click(panel, "C1")
        panel.update()
        self.assertEqual(game.match.game.outcome, "black")
        self.click(panel, "C2")
        self.assertNotIn("C2", game.match.game.board)
        self.assertTrue(game.viewer.is_running())

    def test_picker_refresh_start_and_failed_switch(self):
        game = self.open_game()
        with TemporaryDirectory() as tmp:
            game.model_dir = Path(tmp)
            panel = self.open_panel(game)
            self.click(panel, "A1")
            self.assertFalse(game.match.game.board)
            copied = Path(tmp).resolve() / "demo.ttt.json"
            copied.write_bytes(BUNDLED_BOARD.read_bytes())
            self.pick_board(panel, copied)
            self.assertTrue(game.started)
            self.assertEqual(game.match.board_model, copied)
            broken = copied.with_name("broken.ttt.json")
            broken.write_text("{}")
            self.pick_board(panel, broken)
            self.assertTrue(game.model_error)
            self.assertEqual(game.match.board_model, copied)
            self.click(panel, "A1")
            self.assertFalse(game.match.game.board)
            self.pick_board(panel, None)
            self.click(panel, "B2")
            self.assertEqual(game.pending, "B1")  # rule-based reply to the center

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
