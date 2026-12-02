"""Single-click game board next to the native MuJoCo viewer."""

import tkinter as tk
import multiprocessing
import sys
import time
from types import SimpleNamespace

from .game import BOARD_SIZE, CELLS, COLUMNS


class BoardPanel:
    MARGIN = 25
    TILE = 82
    EDGE = MARGIN + BOARD_SIZE * TILE

    def __init__(self, game):
        self.game = game
        self.root = tk.Tk()
        self.root.resizable(False, False)
        self.root.configure(bg="#fcfbf8", padx=12, pady=12)
        self.root.geometry("-18+50")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.board = tk.Canvas(self.root, width=self.EDGE + 2, height=self.EDGE + 2, bg="#fcfbf8",
                               highlightthickness=0)
        self.board.pack()
        self.board.bind("<Button-1>", self.click)
        self.displayed = None

    def click(self, event):
        col = (event.x - self.MARGIN) // self.TILE
        row = (event.y - self.MARGIN) // self.TILE
        if 0 <= col < BOARD_SIZE and 0 <= row < BOARD_SIZE:
            self.game.play_cell(CELLS[BOARD_SIZE * row + col])

    @classmethod
    def cell_center(cls, cell):
        row, col = divmod(CELLS.index(cell), BOARD_SIZE)
        center = cls.MARGIN + cls.TILE // 2
        return center + col * cls.TILE, center + row * cls.TILE

    def update(self):
        if self.root is None:
            return
        state = self.game.match.game
        signature = (len(state.board), self.game.status)
        if signature != self.displayed:
            self.displayed = signature
            self.root.title("삼목 착수 · " + self.game.status[1])
            board = self.board
            board.delete("all")
            for i, column in enumerate(COLUMNS):
                offset = self.MARGIN + self.TILE // 2 + i * self.TILE
                board.create_text(offset, 12, text=column)
                board.create_text(12, offset, text=i + 1)
            board.create_rectangle(self.MARGIN, self.MARGIN, self.EDGE, self.EDGE,
                                   fill="#f0ece2", outline="#d8d3c8")
            last = next(reversed(state.board), None)
            for cell in CELLS:
                x, y = self.cell_center(cell)
                active = cell == self.game.pending
                board.create_oval(x-29, y-29, x+29, y+29, fill="#e7e1d6",
                                  outline="#08745e" if active else "#d5cfc1", width=2 if active else 1)
                if cell in state.board:
                    fill = "#202725" if state.board[cell] == "black" else "#fffef9"
                    board.create_rectangle(x-22, y-22, x+22, y+22, fill=fill, outline="#9d9e92")
                    if cell == last:
                        board.create_oval(x-4, y-4, x+4, y+4, fill="#43ad91", outline="")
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
                    x, y = panel.cell_center(value)
                    panel.board.event_generate("<Button-1>", x=x, y=y, when="now")
            panel.update()
            time.sleep(.01)
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    finally:
        if panel is not None:
            panel.close()
        connection.close()
