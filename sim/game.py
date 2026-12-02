"""Three-in-a-row on a 3x3 board. Black moves first."""

from string import ascii_uppercase

BOARD_SIZE = 3
COLUMNS = ascii_uppercase[:BOARD_SIZE]
WIN_LENGTH = 3


def cells_for(size):
    return tuple(f"{column}{row}" for row in range(1, size + 1) for column in ascii_uppercase[:size])


CELLS = cells_for(BOARD_SIZE)
DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))


def opponent(color):
    return "white" if color == "black" else "black"


def line_score(board, cell, color):
    """Length and open ends of each line through a hypothetical move."""
    index = CELLS.index(cell)
    y, x = divmod(index, BOARD_SIZE)
    for dx, dy in DIRECTIONS:
        length, ends = 1, 0
        for sign in (-1, 1):
            i, j = x + sign * dx, y + sign * dy
            while 0 <= i < BOARD_SIZE and 0 <= j < BOARD_SIZE:
                piece = board.get(CELLS[j * BOARD_SIZE + i])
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
            raise ValueError(f"Outside {CELLS[0]}-{CELLS[-1]}: {cell}")
        if cell in self.board:
            raise ValueError(f"Occupied: {cell}")
        return cell

    def play(self, cell):
        cell = self.validate(cell)
        self.board[cell] = self.turn
        if any(n >= WIN_LENGTH for n, _ in line_score(self.board, cell, self.turn)):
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
            row, col = divmod(CELLS.index(cell), BOARD_SIZE)
            center = (BOARD_SIZE - 1) / 2
            distance = (col - center) ** 2 + (row - center) ** 2
            return (any(n >= WIN_LENGTH for n, _ in attack), any(n >= WIN_LENGTH for n, _ in defense),
                    strength(attack) + .9 * strength(defense), -distance)

        return max((cell for cell in CELLS if cell not in self.board), key=rank)

    def diagram(self):
        symbols = {"black": "X", "white": "O", None: "."}
        rows = ["  " + " ".join(COLUMNS)]
        for i in range(0, len(CELLS), BOARD_SIZE):
            rows.append(f"{1 + i // BOARD_SIZE} " + " ".join(
                symbols[self.board.get(cell)] for cell in CELLS[i:i + BOARD_SIZE]))
        return "\n".join(rows)
