"""Measure 7x7 decision width without searching or assuming a forced ending.

Each recorded decision after the supplied opening has weight one. Longer
games therefore contribute more observations. Turns in a game are dependent,
as are the two games from a swapped opening. By-ply bins include survivors
only. Distance to the recorded finish is retrospective and cannot be used
as an in-game endgame detector. Active edges are observable at decision time.

A safe move wins, draws or denies every immediate winning reply. It can still
lose later. A hypothetical pass changes only the player to move. Contrasting
this with a legal stay (a mandatory wall) tests a two-ply concession, not a
game-theoretic proof of zugzwang.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, quantiles

import ruspy_city


OFFSETS = [7 * r + c for r in range(-3, 4) for c in range(-3, 4) if abs(r) + abs(c) <= 3]
STEP = (-7, -1, 7, 1)


def _graph(planes):
    edges = [set() for _ in range(49)]
    for u in range(49):
        row, col = divmod(u, 7)
        if row < 6 and not planes[2][row][col]:
            edges[u].add(u + 7)
            edges[u + 7].add(u)
        if col < 6 and not planes[3][row][col]:
            edges[u].add(u + 1)
            edges[u + 1].add(u)
    return edges


def _component(edges, root):
    """DFS intervals describe the two sides of every bridge in the active graph."""
    start = [-1] * len(edges)
    cuts, bridges = set(), []
    size = degree_sum = 0

    def visit(u, parent):
        nonlocal size, degree_sum
        start[u] = low = size
        size += 1
        degree_sum += len(edges[u])
        children = 0
        for v in edges[u]:
            if start[v] < 0:
                children += 1
                back = visit(v, u)
                if back > start[u]:
                    bridges.append((u, v, start[v], size))
                if back >= start[u] and parent >= 0:
                    cuts.add(u)
                low = min(low, back)
            elif v != parent:
                low = min(low, start[v])
        if parent < 0 and children > 1:
            cuts.add(u)
        return low

    visit(root, -1)
    return start, size, degree_sum // 2, len(cuts), bridges


def _winning_cut(edges, root, enemy, component):
    # Any winning wall must cut a bridge. The mover must reach its endpoint
    # in the *larger* side before placing the wall, avoiding the enemy token.
    start, size, _, _, bridges = component
    targets = set()
    for u, v, first, end in bridges:
        child_size = end - first
        if first <= start[enemy] < end:
            if size > 2 * child_size:
                targets.add(u)
        elif 2 * child_size > size:
            targets.add(v)
    if not targets:
        return False
    reach = {root}
    for _ in range(3):
        reach = reach.union(*(edges[u] for u in reach))
        reach.discard(enemy)
    return not targets.isdisjoint(reach)


def measure(game):
    """Describe one nonterminal 7x7 position. The native board is unchanged."""
    planes = game.get_state_planes()
    if len(planes[0]) != 7 or len(planes[0][0]) != 7 or game.game_over():
        raise ValueError("Expected a live 7x7 position")
    us, them = (7 * r + c for r, c in game.get_player_pos())
    if not planes[4][0][0]:
        us, them = them, us
    edges = _graph(planes)
    active = _component(edges, them)
    _, size, remaining, cuts, bridges = active
    pass_safe = not _winning_cut(edges, them, us, active)
    moves = game.get_available_actions()
    by_wall = defaultdict(list)
    for move in moves:
        dest = us + OFFSETS[move // 4]
        adjacent = dest + STEP[move % 4]
        by_wall[tuple(sorted((dest, adjacent)))].append(dest)

    # Moving to either endpoint may allow placing the same wall. Reuse the
    # new bridge decomposition, but check each destination independently.
    safe, wins, draws, losses, stays = [], 0, 0, 0, 0
    for (u, v), destinations in by_wall.items():
        edges[u].remove(v)
        edges[v].remove(u)
        child = _component(edges, them)
        for dest in destinations:
            stays += dest == us
            if child[0][dest] < 0:
                # This wall separated the tokens. Ignore all earlier empty pockets.
                diff = size - 2 * child[1]
                wins += diff > 0
                draws += diff == 0
                losses += diff < 0
                if diff >= 0:
                    safe.append(dest)
            elif not _winning_cut(edges, them, dest, child):
                safe.append(dest)
        edges[u].add(v)
        edges[v].add(u)
    return {
        "actions": len(moves), "destinations": len({a // 4 for a in moves}),
        "walls": len(by_wall), "safe_actions": len(safe), "safe_destinations": len(set(safe)),
        "wins": wins, "draws": draws, "losses": losses,
        "losing_reply": len(moves) - len(safe) - losses,
        "active_cells": size, "active_edges": remaining, "cycle_rank": remaining - size + 1,
        "articulations": cuts, "bridges": len(bridges),
        "stays": stays, "safe_stays": safe.count(us), "pass_safe": pass_safe,
    }


def _stats(values):
    q1, q2, q3 = quantiles(values, n=4, method="inclusive")
    return {"mean": round(mean(values), 3), "p25": q1, "median": q2, "p75": q3}


def summarize(rows):
    """Summarize a collection of decisions. Count flags rather than averaging them."""
    return {
        "positions": len(rows), "games": len({r["game"] for r in rows}),
        "immediate_win": sum(r["wins"] > 0 for r in rows),
        "zero_safe": sum(r["safe_actions"] == 0 for r in rows),
        "only_one_safe": sum(r["safe_actions"] == 1 for r in rows),
        "safe_at_most_five": sum(r["safe_actions"] <= 5 for r in rows),
        "must_move": sum(r["safe_stays"] == 0 < r["safe_actions"] for r in rows),
        "must_stay": sum(0 < r["safe_stays"] == r["safe_actions"] for r in rows),
        "pass_safe_no_safe_stay": sum(r["pass_safe"] and r["safe_stays"] == 0 for r in rows),
        "pass_safe_no_safe_action": sum(r["pass_safe"] and r["safe_actions"] == 0 for r in rows),
        **{name: _stats([r[name] for r in rows]) for name in (
            "actions", "destinations", "walls", "safe_actions", "safe_destinations",
            "wins", "draws", "losses", "losing_reply", "active_edges", "active_cells",
            "cycle_rank", "articulations", "bridges", "safe_stays")},
    }


def _bucket(value, categories):
    return next(label for limit, label in categories if value <= limit)


def analyze(paths):
    groups = defaultdict(lambda: defaultdict(list))
    lengths = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        for record in data["games"]:
            moves, prefix = record["Moves"], record["prefix"]
            if moves[:len(prefix)] != prefix or len(prefix) >= len(moves):
                raise ValueError(f"Invalid opening in {path}")
            game = ruspy_city.Game(7, 7)
            lengths.append(len(moves))
            for ply, move in enumerate(moves):
                if ply >= len(prefix):
                    row = dict(measure(game), game=len(lengths))
                    left = len(moves) - ply
                    tail = _bucket(left, ((1, "1"), (2, "2"), (5, "3-5"),
                                          (10, "6-10"), (20, "11-20"), (84, "21+")))
                    rank = _bucket(row["cycle_rank"], ((0, "0"), (2, "1-2"), (5, "3-5"),
                                                        (12, "6-12"), (36, "13+")))
                    i = ply // 10 * 10
                    j = (row["active_edges"] - 1) // 12 * 12
                    groups["by_plies_played"][f"{i:02}-{i+9:02}"].append(row)
                    groups["by_active_edges"][f"{j+1:02}-{j+12:02}"].append(row)
                    groups["by_cycle_rank"][rank].append(row)
                    groups["by_recorded_plies_left"][tail].append(row)
                    if ply == len(prefix):
                        groups["landmarks"]["first_search"].append(row)
                    if ply == (len(moves) + len(prefix)) // 2:
                        groups["landmarks"]["midpoint"].append(row)
                    if left == 5:
                        groups["landmarks"]["five_left"].append(row)
                if game.game_over() or not game.do_action(move, True):
                    raise ValueError(f"Illegal move at ply {ply + 1} in {path}")
            winner, score = game.game_result()
            if not game.game_over() or winner != record["winner"] or list(score) != record["score"]:
                raise ValueError(f"Incorrect recorded outcome in {path}")
    if not lengths:
        raise ValueError("No games found")
    return {
        "rules": getattr(ruspy_city, "ENGINE_VERSION", "unversioned"),
        "games": len(lengths), "game_lengths": _stats(lengths),
        "positions": sum(map(len, groups["by_plies_played"].values())),
        **{group: {key: summarize(bins[key]) for key in sorted(bins, key=_group_order)}
           for group, bins in groups.items()},
    }


def _group_order(key):
    if key in ("first_search", "midpoint", "five_left"):
        return ("first_search", "midpoint", "five_left").index(key)
    return int(key.split("-")[0].rstrip("+"))


def print_table(report):
    print(f"{report['games']} games, {report['positions']} post-opening decisions")
    print("Columns Legal through Bridges show medians. The last three count positions with")
    print("a winning cut, zero safe actions, or zero safe actions but a safe hypothetical pass.")
    for section, bins in report.items():
        if section != "landmarks" and not section.startswith("by_"):
            continue
        print(f"\n{section}")
        print("Bin           Games  Positions  Legal   Dest   Safe  Edges   Cuts  Bridges  Win1  None  Pass-only")
        for label, stats in bins.items():
            values = ("actions", "destinations", "safe_actions", "active_edges", "articulations")
            medians = "".join(f"{stats[k]['median']:>7g}" for k in values)
            print(f"{label:<13}{stats['games']:>6}{stats['positions']:>11}{medians}"
                  f"{stats['bridges']['median']:>9g}{stats['immediate_win']:>6}"
                  f"{stats['zero_safe']:>6}{stats['pass_safe_no_safe_action']:>11}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matches", nargs="*", type=Path, help="match JSON files, default results/v3")
    parser.add_argument("--table", action="store_true", help="compact text instead of JSON")
    args = parser.parse_args()
    paths = args.matches or sorted((Path(__file__).parent / "results/v3").glob("*.json"))
    if not paths or len({p.resolve() for p in paths}) != len(paths):
        parser.error("Supply at least one file and no duplicate paths")
    report = analyze(paths)
    if args.table:
        print_table(report)
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
