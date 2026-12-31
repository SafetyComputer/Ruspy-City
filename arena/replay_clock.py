"""Check calibration runs, empty-board trials and paired matches."""
from collections import Counter
from statistics import median
import argparse
import json
from pathlib import Path
from ruspy_city import Game

if __package__:
    from .report import _check_game, _prefix, summarize
    from .selfplay import position_key
    from .time_control import position
else:
    from report import _check_game, _prefix, summarize
    from selfplay import position_key
    from time_control import position


def _finish(g, record):
    for action in record["Moves"][len(record["prefix"]):]:
        if g.game_over() or not g.do_action(action, True):
            raise ValueError("Illegal move in clock match")
    if "timeout" in record:
        if g.game_over():
            raise ValueError("Clock kept running after termination")
    elif not g.game_over() or g.game_result() != (record["winner"], tuple(record["score"])):
        raise ValueError("Board outcome disagrees with log")


def replay_empty(data):
    # Repetitions of a single opening are not independent pairs.
    counts = {}
    for trial in data["runs"]:
        g = trial["record"]
        if _prefix(g, None) or g["search_color"] not in ("Blue", "Green"):
            raise ValueError("Expected a game from the empty board")
        _check_game(g, (), {"clock": data["clock"]})
        _finish(Game(7, 7), g)
        key = trial["a"] + "/" + trial["b"]
        counts.setdefault(key, Counter())[g["winner"]] += 1
    return counts


def check_calibration(data):
    rows, jobs = data["samples"], data["jobs"]
    cap = data["reference_nodes"]
    full = [r["ns"] for r in rows if r["nodes"] == cap]
    if (cap != 4_000_000 or jobs < 1 or not rows or len(rows) % jobs
            or len(full) != data["full"] or 2 * len(full) < len(rows)
            or any(r["ns"] <= 0 or not 1 <= r["nodes"] <= cap for r in rows)
            or data["step_ms"] != max(1, round(median(full) / 1_000_000))
            or data["game_ms"] != 20 * data["step_ms"]):
        raise ValueError("Inconsistent reference timing")
    if "backtest" not in data:
        return
    test = data["backtest"]
    hard, request = test["hard_ns"], test["request_ns"]
    if not 0 < request <= hard:
        raise ValueError("Invalid replay allowance")
    path = Path(__file__).parent / "results/v3/holdout-150k.json"
    games = json.loads(path.read_text(encoding="utf-8"))["games"]
    timed = []
    for old, row in zip(rows, test["samples"], strict=True):
        i, ply = old["index"], old["ply"]
        if ((row["index"], row["ply"]) != (i, ply) or not 0 <= i < len(games)
                or not 0 <= ply < len(games[i]["Moves"]) or min(row["ns"], row["nodes"]) < 1
                or not 1 <= row["completed"] <= row["selected"] <= row["completed"] + 1
                or row["action"] not in position(Game, games[i]["Moves"][:ply]).get_available_actions()):
            raise ValueError("Invalid clock replay")
        if old["nodes"] == cap and row["ns"] >= request:
            timed.append(row)
    if (test["timeouts"] != sum(r["ns"] > hard for r in test["samples"])
            or test["full"] != len(timed)
            or any(test["median_" + field] != (median(r[field] for r in timed) if timed else None)
                   for field in ("nodes", "ns"))):
        raise ValueError("Inconsistent clock replay totals")


def replay(data):
    settings, games = data["settings"], data["games"]
    if "clock" not in settings:
        raise ValueError("Expected a wall-clock match")
    report = summarize(games, settings)
    seen = set()
    for record in games:
        prefix = record["prefix"]
        g = position(Game, prefix)
        if record["search_color"] == "Blue":
            key = position_key(g)
            if key in seen:
                raise ValueError("Duplicate or reflected opening")
            seen.add(key)
        _finish(g, record)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", nargs="+", type=Path)
    for path in parser.parse_args().match:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if "reference_nodes" in data:
            check_calibration(data)
            print(path.name, data["full"], "full reference searches,", data["step_ms"], "ms")
            continue
        if "runs" in data:
            print(path.name, len(data["runs"]), "games by winning color", replay_empty(data))
            continue
        report = replay(data)
        stats = report["time_stats"]
        print(path.name, report["games"], "games", report["candidate"]["wdl"],
              "timeouts", stats["candidate"]["timeouts"] + stats["baseline"]["timeouts"])


if __name__ == "__main__":
    main()
