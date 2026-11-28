"""Single-click game board next to the native MuJoCo viewer."""

import tkinter as tk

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
