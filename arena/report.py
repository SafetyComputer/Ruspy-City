"""Summarize a single match JSON, treating a color-swapped opening as one sample.

The candidate scores one point for a win and half for a draw. The percentile
bootstrap resamples whole pairs, conditional on this opening sample. A single
or constant sample has no estimable bootstrap spread, reported as null. The
two-sided exact sign test ignores tied pairs and assumes exchangeable sides
within independent openings. Neither statistic estimates a human rating.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, median
import random


COLORS = ("Blue", "Green")
UNITS = {"W": 2, "D": 1, "L": 0}  # half-points
REVERSE = {"W": "L", "D": "D", "L": "W"}


def _prefix(game, opponent):
    moves = game["Moves"]
    if not isinstance(moves, list) or not all(type(a) is int and 0 <= a < 100 for a in moves):
        raise ValueError("Invalid move list")
    if "prefix" in game:
        prefix = game["prefix"]
    elif opponent == "prototype":
        prefix = moves[:2]  # This historical suite has no empty opening.
    elif opponent in ("minimax", "mcts"):
        prefix = moves[:2] if game["opening"] else []
    elif "depths" in game:
        # Previous versions recorded one completed depth per searched move.
        count = len(moves) - sum(map(len, game["depths"]))
        if count < 0:
            raise ValueError("More searches than moves")
        prefix = moves[:count]
    else:
        raise ValueError("Unknown opening prefix")
    if (not isinstance(prefix, (list, tuple)) or not all(type(a) is int for a in prefix)
            or (len(prefix) == len(moves) and "timeout" not in game)
            or list(prefix) != moves[:len(prefix)]):
        raise ValueError("Opening prefix does not match played moves")
    return tuple(prefix)


def _interval(pair_units):
    if len(set(pair_units)) < 2:
        return None
    # Sort for reproducibility even when a parallel runner emits games in a
    # different order. A pair is worth at most four half-points.
    values = sorted(pair_units)
    n = len(values)
    rng = random.Random(20261230)
    samples = sorted(sum(rng.choices(values, k=n)) for _ in range(20_000))
    return [samples[i] / (4 * n) for i in (499, 19_499)]


def _sign_test(wins, losses):
    n = wins + losses
    if wins == losses:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return 2 * tail / (1 << n)


def _move_count(game, prefix, side):
    return len(game["Moves"][side::2]) - len(prefix[side::2]) + int(game.get("timeout") == COLORS[side])


def _side(rows, candidate):
    counts = Counter()
    by_color = {color: Counter() for color in COLORS}
    moves = 0
    elapsed = []
    visits = []
    for game, prefix in rows:
        side = COLORS.index(game["search_color"])
        result = game["result"]
        if not candidate:
            side, result = 1 - side, REVERSE[result]
        counts[result] += 1
        by_color[COLORS[side]][result] += 1
        moves += _move_count(game, prefix, side)
        if "seconds" in game:
            elapsed.append(game["seconds"][side])
        if "nodes" in game:
            visits.append(game["nodes"][side])
    points = counts["W"] + counts["D"] / 2
    return {
        "wdl": {r: counts[r] for r in UNITS},
        "color_wdl": {c: {r: by_color[c][r] for r in UNITS} for c in COLORS},
        "points": points,
        "score_rate": points / len(rows),
        "moves": moves,
        "seconds_per_move": math.fsum(elapsed) / moves if moves and len(elapsed) == len(rows) else None,
        "nodes_per_move": sum(visits) / moves if moves and len(visits) == len(rows) else None,
    }


def _check_game(game, prefix, settings):
    index, color = game["opening"], game["search_color"]
    other = COLORS[1 - COLORS.index(color)]
    winner = {"W": color, "D": "Draw", "L": other}[game["result"]]
    if "clock" in settings or "turns" in game or "timeout" in game:
        if __package__:
            from .time_control import Clock, check_times
        else:
            from time_control import Clock, check_times
        if "clock" not in settings or "turns" not in game:
            raise ValueError("Clock settings and trace required")
        check_times(game, Clock(**settings["clock"]))
    if "score" in game:
        blue, green = game["score"]
        if (type(blue) is not int or type(green) is not int or min(blue, green) < 1
                or blue + green > 49):
            raise ValueError(f"Invalid score for opening {index}")
        outcome = "Draw" if blue == green else "Blue" if blue > green else "Green"
        if winner != outcome:
            raise ValueError(f"Inconsistent score for opening {index}")
    if game.get("winner", winner) != winner:
        raise ValueError(f"Inconsistent winner for opening {index}")
    for field in ("nodes", "seconds"):
        if field not in game:
            continue
        allowed = (int,) if field == "nodes" else (int, float)
        if len(game[field]) != 2 or any(type(v) not in allowed or not math.isfinite(v) or v < 0
                                       for v in game[field]):
            raise ValueError(f"Invalid {field} for opening {index}")
    expected = [_move_count(game, prefix, s) for s in range(2)]
    if "depths" in game and settings.get("opponent") not in ("minimax", "mcts"):
        played = [expected[s] - int(game.get("timeout") == COLORS[s]) for s in range(2)]
        if list(map(len, game["depths"])) != played:
            raise ValueError(f"Inconsistent search counts for opening {index}")
    if "nodes" in game:
        for side, visits in enumerate(game["nodes"]):
            budget = settings.get("nodes" if COLORS[side] == color else "other_nodes")
            if (not expected[side] and visits) or (budget and visits > budget * expected[side]):
                raise ValueError(f"Node total exceeds budget for opening {index}")


def _clock_stats(rows):
    # Pair both colors before computing a first-decision score. Exclude whole
    # pairs affected by scheduling from the secondary, board-only statistic.
    flags = {g["opening"] for g, _ in rows if "timeout" in g}
    clean = [UNITS[g["result"]] / 2 for g, _ in rows if g["opening"] not in flags]
    free = {}
    for g, prefix in rows:
        unit = UNITS[g["result"]]
        if COLORS[len(prefix) % 2] != g["search_color"]:
            unit = 2 - unit
        free[g["opening"]] = free.get(g["opening"], 0) + unit

    def player(candidate):
        turns, middle = [], []
        late = 0
        for g, prefix in rows:
            side = COLORS.index(g["search_color"]) ^ (not candidate)
            late += int(g.get("timeout") == COLORS[side])
            for ply, row in enumerate(g["turns"], len(prefix)):
                if ply % 2 != side:
                    continue
                turns.append(row)
                if (12 <= ply < 25 and row[1] <= row[2] <= row[0]
                        and abs(row[6]) < 29_916):
                    middle.append(row)
        return dict(attempts=len(turns), timeouts=late, midgame_count=len(middle),
                    midgame_median_nodes=median(x[3] for x in middle) if middle else None,
                    midgame_completed=mean(x[5] for x in middle) if middle else None,
                    midgame_selected=mean(x[4] for x in middle) if middle else None,
                    median_ms=median(x[2] for x in turns) / 1e6 if turns else None,
                    max_late_ms=max((max(0, x[2] - x[0]) for x in turns), default=0) / 1e6)

    return dict(candidate=player(True), baseline=player(False),
                first_free_score=mean(free.values()) / 4,
                first_free_ci95=_interval(list(free.values())),
                unaffected_pairs=len(clean) // 2,
                candidate_score_without_flags=mean(clean) if clean else None)


def summarize(games, settings=None):
    """Return JSON-ready statistics for one matchup, never pool different settings.

    Pass the enclosing settings for legacy non-search opponents and for
    validation of the declared opening IDs and node budgets. Elapsed and
    visited totals are recorded in Blue, Green order, excluding the prefix.
    """
    if settings is None:
        settings = {}
    if not isinstance(settings, dict):
        raise ValueError("Expected a match settings object")
    rows, openings, prefixes = [], {}, {}
    opponent = settings.get("opponent")
    for game in games:
        if not isinstance(game, dict) or not {"Moves", "opening", "search_color", "result"} <= game.keys():
            raise ValueError("Missing required match fields")
        index, color, result = game["opening"], game["search_color"], game["result"]
        if type(index) is not int or index < 0 or color not in COLORS or result not in UNITS:
            raise ValueError("Invalid opening, candidate color or result")
        prefix = _prefix(game, opponent)
        if prefixes.setdefault(prefix, index) != index:
            raise ValueError(f"Repeated prefix across openings {prefixes[prefix]} and {index}")
        expected_prefix, pair = openings.setdefault(index, (prefix, {}))
        if prefix != expected_prefix:
            raise ValueError(f"Different prefixes for opening {index}")
        if color in pair:
            raise ValueError(f"Duplicate {color} game for opening {index}")
        pair[color] = UNITS[result]
        _check_game(game, prefix, settings)
        rows.append((game, prefix))

    if not rows or any(len(pair) != 2 for _, pair in openings.values()):
        raise ValueError("Require both candidate colors for every opening")
    if "openings" in settings and sorted(settings["openings"]) != sorted(openings):
        raise ValueError("Opening list does not match recorded games")

    units = [sum(pair.values()) for _, pair in openings.values()]
    wins = sum(u > 2 for u in units)
    losses = sum(u < 2 for u in units)
    report = {
        "games": len(rows),
        "pairs": len(units),
        "candidate": _side(rows, True),
        "baseline": _side(rows, False),
        "pair_wdl": {"W": wins, "D": units.count(2), "L": losses},
        "candidate_score_ci95": _interval(units),
        "paired_sign_p_two_sided": _sign_test(wins, losses),
    }
    if "clock" in settings:
        report["time_stats"] = _clock_stats(rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", type=Path, help="JSON output of search_match.py")
    args = parser.parse_args()
    try:
        data = json.loads(args.match.read_text(encoding="utf-8-sig"))
        settings = data["settings"]
        report = summarize(data["games"], settings)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"settings": settings, **report}, indent=2))


if __name__ == "__main__":
    main()
