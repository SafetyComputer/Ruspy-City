"""Replay v6 score drops at recorded node budgets and verify escape deadlines."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from ruspy_city import Game
if __package__:
    from .time_control import position
    from .turning_points import points
else:
    from time_control import position
    from turning_points import points


HERE = Path(__file__).parent


def samples():
    files = [HERE / "clock-results/hist-v6-v3.json",
             HERE / "clock-results/confirm-duocache-v6.json",
             HERE / "clock-results/qual-duocache-v6.json",
             *sorted((HERE / "strategy-results").glob("*-*-base.json"))]
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for point in points(data):
            if point["reason"] != "drop":
                continue
            index = point["games"][0]
            game = data["games"][index]
            k = len(point["moves"])
            candidate = game["search_color"] == ("Blue", "Green")[k % 2]
            name = data["settings"]["candidate" if candidate else "baseline"]
            if name not in ("v6", "base"):
                continue
            tick = game["turns"][k - len(game["prefix"])]
            if tick[3] < 1024:
                continue
            yield dict(source=path.name, game=index, moves=point["moves"], budget=tick[3],
                       recorded=[point["actions"][0], tick[6], tick[4]])


def after(g, action, deadline, budget):
    h = g.clone()
    if not h.do_action(action, True):
        raise ValueError("Illegal reply")
    if h.game_over():
        raise ValueError("Expected a nonterminal incumbent")
    answer = h.can_force_win(deadline - 1, budget)
    return answer[0] if answer else None


def inspect(row):
    g = position(Game, row["moves"])
    budget = row["budget"]
    answer, _, events = g.strategy_probe(0, budget, False, "base", True, True)
    primary, proof_nodes, replacement = g.strategy_escape(budget, False)
    delayed, late_nodes, late_used = g.strategy_escape(budget, True)
    if max(primary[3], delayed[3]) > budget:
        raise ValueError("Exceeded the recorded node cap")
    tested, late = primary[:3], delayed[:3]
    warnings = [e for e in events if e[0] > answer[2] and e[1] == answer[0]
                and e[8] is not None and -29998 <= e[8] <= -29990]
    # Cold table, independent of both the ordinary search and its proof scratch.
    check = None
    if warnings:
        deadline = 30000 + warnings[-1][8]
        lost = after(g, answer[0], deadline, 2_000_000)
        changed = after(g, tested[0], deadline, 2_000_000)
        delayed_loss = (changed if late[0] == tested[0] else
                        after(g, late[0], deadline, 2_000_000))
        root = g.can_force_win(deadline, 2_000_000, opponent=True)
        check = dict(deadline=deadline, original_loses=lost, guarded_loses=changed,
                     late_loses=delayed_loss, all_lose=root[0] if root else None)
    return dict(row, reproduced=list(answer) == row["recorded"], base=answer,
                escape=tested, changed=answer[0] != tested[0], check=check,
                proof_nodes=proof_nodes, replacement=replacement,
                late=late, late_proof_nodes=late_nodes, late_used=late_used)


def run(out, jobs):
    counts = Counter()
    with out.open("x", encoding="utf-8") as stream, ThreadPoolExecutor(jobs) as pool:
        for i, r in enumerate(pool.map(inspect, samples()), 1):
            counts["total"] += 1
            counts["reproduced"] += r["reproduced"]
            counts["changed"] += r["changed"]
            counts["warnings"] += bool(r["check"])
            counts["direct"] += r["replacement"] is not None
            counts["late_direct"] += r["late_used"] is not None
            print(json.dumps(r, separators=(",", ":")), file=stream)
            if i % 25 == 0:
                print(counts, flush=True)
    print(counts, flush=True)


def follow_up(g, action, first, budget):
    h = g.clone()
    if not h.do_action(action, True) or h.game_over():
        raise ValueError("Expected a live defence")
    previous = h.can_force_win(first - 1, 2_000_000)
    if previous is None or previous[0]:
        raise ValueError("Initial proof could not be reproduced")
    # Track the opponent's next winning deadlines. A counter-proof can
    # extend the lower bound on survival, never certify a draw by itself.
    attempts = {}
    for horizon in range(first + 2, 19, 2):
        result = h.can_force_win(horizon - 1, budget)
        attempts[horizon] = result
        if result is None or result[0]:
            break
    solved = h.solve_endgame(budget)
    return dict(attempts=attempts, guard_outcome=-solved[1] if solved else None)


def extend(path, out, budget, *, late=False):
    field = "late" if late else "escape"
    loss = "late_loses" if late else "guarded_loses"
    with path.open(encoding="utf-8") as f, out.open("x", encoding="utf-8") as target:
        for row in map(json.loads, f):
            c = row["check"]
            if not c or c["original_loses"] is not True or c[loss] is not False:
                continue
            g = position(Game, row["moves"])
            tests = follow_up(g, row[field][0], c["deadline"], budget)
            item = dict(source=row["source"], game=row["game"], ply=len(row["moves"]),
                        base=row["base"][0], escape=row[field][0],
                        deadline=c["deadline"], proof_budget=budget, policy=field, **tests)
            print(json.dumps(item), file=target, flush=True)
            print(item, flush=True)


def defence_map(path, out, jobs, budget):
    """Prove loss deadlines one legal move at a time, including terminal moves."""
    with path.open(encoding="utf-8") as f:
        rows = [(i, r) for i, r in enumerate(map(json.loads, f)) if r["late_used"]]
    tasks = []
    for i, row in rows:
        g = position(Game, row["moves"])
        for a in sorted(g.get_available_actions()):
            tasks.append((i, row, a))

    def test(task):
        i, row, a = task
        h = position(Game, row["moves"])
        if not h.do_action(a, True):
            raise ValueError("Invalid root move")
        over, winner = h.is_game_over()
        player = len(row["moves"]) % 2
        result = dict(index=i, source=row["source"], game=row["game"], action=a, budget=budget)
        if over:
            outcome = int(winner == player) - int(winner == 1 - player)
            return dict(result, terminal=True, outcome=outcome, attempts={})
        attempts = {}
        for horizon in (8, 10, 12, 14, 16, 18):
            # The move is already played, leaving an odd number of plies.
            proof = h.can_force_win(horizon - 1, budget)
            attempts[horizon] = proof
            if not proof or proof[0]:
                break
        return dict(result, terminal=False, outcome=-1 if proof and proof[0] else None,
                    attempts=attempts)

    counts = Counter()
    with out.open("x", encoding="utf-8") as f, ThreadPoolExecutor(jobs) as pool:
        for r in pool.map(test, tasks):
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            counts[r["index"], r["outcome"]] += 1
    print(counts)
