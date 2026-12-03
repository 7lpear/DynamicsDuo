"""Train a 3x3 afterstate Q-table by self-play, or evaluate a saved policy."""

import argparse
from collections import Counter
from functools import cache
import json
from pathlib import Path
import random

from .game import CELLS, Game, opponent


FORMAT = "so101-tictactoe-afterstate-v1"
BUNDLED_BOARD = Path(__file__).with_name("assets") / "selfplay.ttt.json"


@cache
def canonical(position):
    """All eight rotations/reflections of a square share one value."""
    views = []
    for _ in range(4):
        mirrored = "".join(position[start:start + 3][::-1] for start in (0, 3, 6))
        views.extend((position, mirrored))
        position = "".join(position[i] for i in (6, 3, 0, 7, 4, 1, 8, 5, 2))
    return min(views)


@cache
def actions(position):
    return tuple((cell, canonical(position[:i] + "X" + position[i + 1:]))
                 for i, cell in enumerate(CELLS) if position[i] == ".")


def candidates(game):
    if game.outcome:
        raise ValueError(f"Game over ({game.outcome})")
    pieces = {game.turn: "X", opponent(game.turn): "O"}
    return actions("".join(pieces.get(game.board.get(cell), ".") for cell in CELLS))


class BoardPolicy:
    def __init__(self, values):
        self.values = values

    @classmethod
    def load(cls, path):
        model = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(model, dict) or model.get("format") != FORMAT:
            raise ValueError(f"Unsupported 3x3 board model: {path}")
        values = model.get("values")
        if not isinstance(values, dict) or not values or not all(
            len(key) == 9 and set(key) <= set(".XO") and
            type(value) in (int, float) and -1 <= value <= 1
            for key, value in values.items()
        ):
            raise ValueError(f"Invalid 3x3 afterstate values: {path}")
        return cls(values)

    def choose_move(self, game):
        return max(candidates(game), key=lambda action: self.values.get(action[1], 0.))[0]


def train(episodes, seed):
    if episodes < 1:
        raise ValueError("Training needs at least one episode")
    rng = random.Random(seed)
    values = {}
    for episode in range(episodes):
        game = Game()
        previous = None
        epsilon = max(.25, 1 - episode / episodes)
        while not game.outcome:
            options = candidates(game)
            best = max(values.get(key, 0.) for _, key in options)
            if previous is not None:
                # Zero-sum Bellman update. The next player maximizes their own return.
                values[previous] = -.97 * best
            if rng.random() < epsilon:
                cell, key = rng.choice(options)
            else:
                cell, key = rng.choice([a for a in options if values.get(a[1], 0.) == best])
            game.play(cell)
            previous = key
        values[previous] = 0. if game.outcome == "draw" else 1.
    return BoardPolicy(values)


def evaluate(policy, color):
    """Count complete games against every legal opponent reply from an empty board."""
    outcomes = Counter()

    def visit(moves):
        game = Game(moves)
        if game.outcome:
            outcomes[game.outcome] += 1
            return
        choices = ([policy.choose_move(game)] if game.turn == color else
                   [cell for cell in CELLS if cell not in game.board])
        for cell in choices:
            visit((*moves, cell))

    visit(())
    losses = sum(outcomes.values()) - outcomes[color] - outcomes["draw"]
    return dict(wins=outcomes[color], draws=outcomes["draw"], losses=losses)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="Write a new *.ttt.json checkpoint")
    mode.add_argument("--evaluate", type=Path, help="Evaluate an existing checkpoint")
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        if args.evaluate:
            policy = BoardPolicy.load(args.evaluate)
        else:
            if not args.out.name.endswith(".ttt.json"):
                parser.error("--out needs a .ttt.json filename")
            policy = train(args.episodes, args.seed)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            model = dict(format=FORMAT, episodes=args.episodes, seed=args.seed, values=policy.values)
            with args.out.open("x", encoding="utf-8", newline="\n") as file:
                json.dump(model, file, sort_keys=True, indent=2, allow_nan=False)
                file.write("\n")
            print(f"{args.out}: {len(policy.values)} afterstates")
        for color in ("black", "white"):
            print(color, evaluate(policy, color))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
