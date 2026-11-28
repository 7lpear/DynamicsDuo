"""Freestyle five-in-a-row on the 64 physical pockets. Black moves first."""

CELLS = tuple(f"{column}{row}" for row in range(1, 9) for column in "ABCDEFGH")
DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))


def opponent(color):
    return "white" if color == "black" else "black"


def line_score(board, cell, color):
    """Length and open ends of each line through a hypothetical move."""
    index = CELLS.index(cell)
    x, y = index % 8, index // 8
    for dx, dy in DIRECTIONS:
        length, ends = 1, 0
        for sign in (-1, 1):
            i, j = x + sign * dx, y + sign * dy
            while 0 <= i < 8 and 0 <= j < 8:
                piece = board.get(CELLS[j * 8 + i])
                if piece != color:
                    ends += piece is None
                    break
                length += 1
                i, j = i + sign * dx, j + sign * dy
        yield length, ends


class Game:
    def __init__(self, moves=()):
        self.board = {}
        self.turn = "black"
        self.outcome = None
        for cell in moves:
            self.play(cell)

    def validate(self, cell):
        cell = cell.strip().upper()
        if self.outcome:
            raise ValueError(f"Game over ({self.outcome})")
        if cell not in CELLS:
            raise ValueError(f"Outside A1-H8: {cell}")
        if cell in self.board:
            raise ValueError(f"Occupied: {cell}")
        return cell

    def play(self, cell):
        cell = self.validate(cell)
        self.board[cell] = self.turn
        if any(n >= 5 for n, _ in line_score(self.board, cell, self.turn)):
            self.outcome = self.turn
        elif len(self.board) == len(CELLS):
            self.outcome = "draw"
        self.turn = opponent(self.turn)
        return cell

    def choose_move(self):
        if self.outcome:
            raise ValueError(f"Game over ({self.outcome})")

        def strength(lines):
            return sum(8 ** (n - 1) * ends for n, ends in lines)

        def rank(cell):
            attack = list(line_score(self.board, cell, self.turn))
            defense = list(line_score(self.board, cell, opponent(self.turn)))
            index = CELLS.index(cell)
            distance = (index % 8 - 3.5) ** 2 + (index // 8 - 3.5) ** 2
            return (any(n >= 5 for n, _ in attack), any(n >= 5 for n, _ in defense),
                    strength(attack) + .9 * strength(defense), -distance)

        return max((cell for cell in CELLS if cell not in self.board), key=rank)

    def diagram(self):
        symbols = {"black": "X", "white": "O", None: "."}
        rows = ["  A B C D E F G H"]
        for i in range(0, 64, 8):
            rows.append(f"{1 + i // 8} " + " ".join(
                symbols[self.board.get(cell)] for cell in CELLS[i:i+8]))
        return "\n".join(rows)
