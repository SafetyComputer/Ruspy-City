"""Read old .abc files and write new games without replacing existing ones."""
from datetime import datetime
import json
from pathlib import Path

from ruspy_city import Game


def replay(moves):
    if not isinstance(moves, list) or len(moves) > 84:
        raise ValueError("Invalid move list")
    game = Game(7, 7)
    for index, move in enumerate(moves, 1):
        if (type(move) is not int or not 0 <= move < 100
                or game.game_over() or not game.do_action(move, True)):
            raise ValueError(f"Invalid move at step {index}")
    return game


def load_moves(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or "Moves" not in data:
        raise ValueError("Missing move list")
    replay(data["Moves"])
    return data["Moves"]


def save_moves(moves, folder=Path("games")):
    game = replay(moves)
    result = "Unfinished"
    if game.game_over():
        winner, _ = game.game_result()
        result = "Draw" if winner == "Draw" else f"{winner} Win"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    path = folder / f"game_{stamp}.abc"
    with path.open("x", encoding="utf-8") as file:
        json.dump({"Time": stamp, "Moves": moves, "Move Count": len(moves),
                   "Result": result}, file)
    return path
