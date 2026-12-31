"""Rebuild paired self-play records, keep games together, extract pre-action features."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from ruspy_city import Game

if __package__:
    from .selfplay import position_key
    from .strategy_features import describe
else:
    from selfplay import position_key
    from strategy_features import describe

HERE = Path(__file__).parent
PLIES = (14, 19, 24, 29, 34)


def archives():
    for v, split in [('v3', 'dev'), ('v4', 'dev'), ('v5', 'dev'), ('v6', 'check')]:
        for path in sorted((HERE / "results" / v).glob("*.json")):
            if not path.name.startswith("start"):
                yield split, path
    for path in sorted((HERE / "clock-results").glob("*-v*.json")):
        yield "clock", path


def identity(game):
    return sha256(position_key(game)).hexdigest()[:24]


def records(paths):
    # Use the first four random plies to cluster shared seeds across continuation
    # lengths, budgets, players and colors. Drop collisions across partitions.
    used = {}
    for split, path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        for index, record in enumerate(data["games"]):
            if "timeout" in record:
                continue
            moves = record["Moves"]
            prefix = record["prefix"]
            if len(prefix) < 4 or moves[:len(prefix)] != prefix:
                raise ValueError("Invalid opening")
            game = Game(7, 7)
            key = None
            for ply, action in enumerate(moves):
                if ply == 4:
                    key = identity(game)
                if game.game_over() or not game.do_action(action, True):
                    raise ValueError(f"Invalid game {path} #{index}")
            if not game.game_over() or game.game_result() != (record["winner"], tuple(record["score"])):
                raise ValueError(f"Invalid outcome {path} #{index}")
            if key is None or used.setdefault(key, split) != split:
                continue
            settings = data["settings"]
            yield dict(source=path.parent.name + "/" + path.name, game=index, split=split,
                       cluster=key, prefix=len(prefix), moves=moves, winner=record["winner"],
                       candidate_blue=record["search_color"] == "Blue",
                       limits=[settings.get("nodes"), settings.get("other_nodes")],
                       clock=settings.get("clock"), turns=record.get("turns"))


def extract(record):
    g = Game(7, 7)
    rows = []
    for ply, action in enumerate(record["moves"]):
        if ply in PLIES and ply >= record["prefix"]:
            blue = ply % 2 == 0
            cand = record["candidate_blue"] == blue
            outcome = record["winner"]
            y = 0.5 if outcome == "Draw" else float((outcome == "Blue") == blue)
            tick = record["turns"][ply - record["prefix"]] if record["turns"] else None
            row = dict(source=record["source"], game=record["game"], split=record["split"],
                       cluster=record["cluster"], key=identity(g), ply=ply, blue=int(blue),
                       candidate=int(cand), moves=record["moves"][:ply], action=action, y=y,
                       step_ms=record["clock"]["step_ms"] if record["clock"] else None,
                       limit=record["limits"][int(not cand)], trace=tick)
            row.update(describe(g))
            rows.append(row)
        if ply >= PLIES[-1]:
            break
        if not g.do_action(action, True):
            raise ValueError("Illegal action")
    return rows


def build(path, jobs, paths=None):
    counts = {}
    seen = {}
    with path.open("x", encoding="utf-8") as out, ProcessPoolExecutor(jobs) as pool:
        source = records(archives() if paths is None else paths)
        for i, rows in enumerate(pool.map(extract, source, chunksize=8), 1):
            for row in rows:
                # Retain actual repeated labels within one split for averaging.
                # Also protect against transpositions beyond the original seed.
                assigned = seen.setdefault(row["key"], (row["split"], row["cluster"]))
                if assigned != (row["split"], row["cluster"]):
                    continue
                split = row["split"]
                counts[split] = counts.get(split, 0) + 1
                print(json.dumps(row, separators=(",", ":")), file=out)
            if i % 500 == 0:
                print(i, counts, flush=True)
    print("rows", counts, "distinct boards", len(seen), flush=True)
