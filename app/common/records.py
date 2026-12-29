"""Read old .abc files, create manual saves and checkpoint live Expert games."""
from dataclasses import dataclass
from datetime import datetime
from functools import cache
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QIODevice, QSaveFile
import ruspy_city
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


@cache
def engine_version():
    native = getattr(ruspy_city, "ruspy_city", ruspy_city)
    if hasattr(native, "ENGINE_VERSION"):
        return native.ENGINE_VERSION
    # Older wheels have no version label. Identify the actual extension,
    # including when the desktop launcher loads a temporary native build.
    try:
        with Path(native.__file__).open("rb") as file:
            return "sha256:" + hashlib.file_digest(file, "sha256").hexdigest()
    except OSError:
        return "unversioned"


def _record(moves, expert):
    game = replay(moves)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    data = {"Time": stamp, "Moves": moves, "Move Count": len(moves), "Result": "Unfinished"}
    if game.game_over():
        winner, score = game.game_result()
        data["Result"] = "Draw" if winner == "Draw" else f"{winner} Win"
        data["Score"] = score
    if expert is not None:
        data.update({"Mode": expert.mode, "Nodes": expert.nodes, "AI Color": expert.color,
                     "Engine Version": engine_version(), "Prefix Length": expert.prefix})
    return data


def save_moves(moves, folder=Path("games"), *, expert=None):
    data = _record(moves, expert)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"game_{data['Time']}.abc"
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file)
    return path


@dataclass
class ExpertRecord:
    """One local game or variation. Prefix moves predate this player pairing."""
    mode: str
    nodes: int
    color: str
    prefix: int
    path: Path | None = None
    failed: bool = False

    def checkpoint(self, moves, folder):
        data = _record(moves, self)
        folder.mkdir(parents=True, exist_ok=True)
        if self.path is None:
            name = f"{data['Time']}_{self.mode}_{self.color}_{uuid4().hex[:12]}.abc"
            self.path = folder / name

        # QSaveFile commits a temporary file in the same directory. A failed
        # write leaves the last valid checkpoint readable by Import.
        payload = json.dumps(data).encode("utf-8")
        file = QSaveFile(str(self.path))
        if (not file.open(QIODevice.WriteOnly) or file.write(payload) != len(payload)
                or not file.commit()):
            raise OSError(file.errorString())
