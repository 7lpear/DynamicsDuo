"""Single-click game board next to the native MuJoCo viewer."""

import tkinter as tk
import multiprocessing
import sys
import time
from types import SimpleNamespace

from .game import CELLS


class BoardPanel:
    def __init__(self, game):
        self.game = game
        self.root = tk.Tk()
        self.root.resizable(False, False)
        self.root.configure(bg="#fcfbf8", padx=12, pady=12)
        self.root.geometry("-18+50")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.board = tk.Canvas(self.root, width=275, height=275, bg="#fcfbf8",
                               highlightthickness=0)
        self.board.pack()
        self.board.bind("<Button-1>", self.click)
        self.displayed = None

    def click(self, event):
        col, row = (event.x - 25) // 31, (event.y - 25) // 31
        if 0 <= col < 8 and 0 <= row < 8:
            self.game.play_cell(CELLS[8 * row + col])

    def update(self):
        if self.root is None:
            return
        state = self.game.match.game
        signature = (len(state.board), self.game.status)
        if signature != self.displayed:
            self.displayed = signature
            self.root.title("오목 착수 · " + self.game.status[1])
            board = self.board
            board.delete("all")
            for i in range(8):
                offset = 40.5 + i * 31
                board.create_text(offset, 12, text="ABCDEFGH"[i])
                board.create_text(12, offset, text=i + 1)
            board.create_rectangle(25, 25, 273, 273, fill="#f0ece2", outline="#d8d3c8")
            last = next(reversed(state.board), None)
            for i, cell in enumerate(CELLS):
                x, y = 40.5 + i % 8 * 31, 40.5 + i // 8 * 31
                active = cell == self.game.pending
                board.create_oval(x-12, y-12, x+12, y+12, fill="#e7e1d6",
                                  outline="#08745e" if active else "#d5cfc1", width=2 if active else 1)
                if cell in state.board:
                    fill = "#202725" if state.board[cell] == "black" else "#fffef9"
                    board.create_rectangle(x-9, y-9, x+9, y+9, fill=fill, outline="#9d9e92")
                    if cell == last:
                        board.create_oval(x-2, y-2, x+2, y+2, fill="#43ad91", outline="")
        self.root.update()

    def close(self):
        if self.root is not None:
            self.root.destroy()
            self.root = None


def create_board_panel(game):
    # mjpython runs Python off the Cocoa main thread. Tk must have its own
    # ordinary Python process on macOS; both windows still share game state.
    return ProcessBoardPanel(game) if sys.platform == "darwin" else BoardPanel(game)


class ProcessBoardPanel:
    def __init__(self, game):
        self.game = game
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_run_panel, args=(child,), daemon=True)
        self.process.start()
        child.close()
        self.root = True
        self.ready = False
        self.received_moves = 0
        self.displayed = None

    def update(self):
        if self.root is None:
            return
        if not self.process.is_alive():
            code = self.process.exitcode
            self.close()
            if code:
                raise RuntimeError(f"The board window exited with code {code}. Check the Tk installation.")
            return
        try:
            while self.connection.poll():
                kind, value = self.connection.recv()
                if kind == "ready":
                    self.ready = True
                elif kind == "move":
                    self.received_moves += 1
                    self.game.play_cell(value)
            state = (dict(self.game.match.game.board), self.game.status, self.game.pending)
            if state != self.displayed:
                self.connection.send(("state", state))
                self.displayed = state
        except (EOFError, BrokenPipeError, ConnectionResetError):
            self.close()

    def close(self):
        if self.root is None:
            return
        self.root = None
        try:
            if self.process.is_alive():
                try:
                    self.connection.send(("close", None))
                except (EOFError, BrokenPipeError, ConnectionResetError):
                    pass
                self.process.join(timeout=2)
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join(timeout=2)
        finally:
            self.connection.close()


def _run_panel(connection):
    state = SimpleNamespace(board={})
    game = SimpleNamespace(match=SimpleNamespace(game=state), status=("", ""), pending=None,
                           play_cell=lambda cell: connection.send(("move", cell)))
    panel = None
    try:
        panel = BoardPanel(game)
        panel.update()
        connection.send(("ready", None))
        while panel.root is not None:
            while connection.poll():
                kind, value = connection.recv()
                if kind == "close":
                    panel.close()
                    return
                if kind == "state":
                    state.board, game.status, game.pending = value
                elif kind == "click":
                    # Exercise the same Tk binding in cross-process GUI checks.
                    index = CELLS.index(value)
                    panel.board.event_generate("<Button-1>", x=40 + 31 * (index % 8),
                                               y=40 + 31 * (index // 8), when="now")
            panel.update()
            time.sleep(.01)
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    finally:
        if panel is not None:
            panel.close()
        connection.close()
