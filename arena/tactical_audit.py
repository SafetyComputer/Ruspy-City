"""Bounded attack and defence tests from paired games. A missed deadline is not a W/D/L loss."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from random import Random
from time import perf_counter_ns
from statistics import mean

from ruspy_city import Game
if __package__:
    from .audit_search import verify
    from .position_dataset import HERE, identity
    from .time_control import position
else:
    from audit_search import verify
    from position_dataset import HERE, identity
    from time_control import position


def sample():
    seen = set()
    for path in sorted((HERE / "strategy-results").glob("*-*-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for i, g in enumerate(data["games"]):
            if "timeout" in g:
                continue
            for left in range(5, 15):
                moves = g["Moves"][:-left]
                if len(moves) < max(16, len(g["prefix"])):
                    continue
                key = identity(position(Game, moves))
                if key in seen:
                    continue
                seen.add(key)
                yield dict(source=path.name, game=i, opening=g["opening"], moves=moves,
                           key=key, played=g["Moves"][-left])


def prove(row):
    g = position(Game, row["moves"])
    # Remove obvious wins in five. Separate the attack and defence tasks,
    # using no tested engine's move to select the positions.
    fast = g.can_force_win(5, 500_000)
    if fast is None or fast[0]:
        return dict(row, task="easy" if fast else "unknown")
    attack = g.can_force_win(9, 500_000)
    if attack is None:
        return dict(row, task="unknown")
    if attack[0]:
        return dict(row, task="attack")
    defence = g.can_force_win(10, 500_000, opponent=True)
    if defence is None:
        return dict(row, task="unknown")
    return dict(row, task="lost" if defence[0] else "defence")


def write_rows(rows, fn, out, jobs):
    stats = Counter()
    with out.open("x", encoding="utf-8") as stream, ThreadPoolExecutor(jobs) as pool:
        for i, row in enumerate(pool.map(fn, rows), 1):
            stats[row["task"]] += 1
            print(json.dumps(row, separators=(",", ":")), file=stream)
            if i % 500 == 0:
                print(i, stats, flush=True)
    print(stats, flush=True)


POLICIES = ("base", "sparse", "bound", "contour", "contact")


def check_move(g, task, action, player):
    if task == "attack":
        test = verify(g, player, action, 9, True, 1_500_000)
        return test[0] if test else None
    h = g.clone()
    if not h.do_action(action, True):
        raise ValueError("Illegal defence")
    over, winner = h.is_game_over()
    if over:
        return winner != 1 - player
    test = h.can_force_win(9, 1_500_000)
    return not test[0] if test else None


def trial(row, depth, nodes, policies):
    g = position(Game, row["moves"])
    results, labels = {}, {}
    for policy in policies:
        ans, used, _ = g.strategy_probe(depth, nodes, False, policy, False)
        if not ans:
            results[policy] = dict(nodes=used, status="aborted")
            continue
        a, value, d = ans
        if a not in labels:
            labels[a] = check_move(g, row["task"], a, len(row["moves"]) % 2)
        status = "unknown" if labels[a] is None else "ok" if labels[a] else "miss"
        results[policy] = dict(action=a, depth=d, score=value, nodes=used, status=status)
    return dict(key=row["key"], task=row["task"], results=results)


def summarize(rows):
    by_task = {}
    for task in ("attack", "defence"):
        group = [r["results"] for r in rows if r["task"] == task]
        if not group:
            continue
        by_task[task] = {}
        for key in group[0]:
            stats = Counter(r[key]["status"] for r in group)
            for r in group:
                a, b = r["base"]["status"], r[key]["status"]
                if a == "ok" and b == "miss":
                    stats["new"] += 1
                if a == "miss" and b == "ok":
                    stats["saved"] += 1
            by_task[task][key] = dict(stats, nodes=round(mean(r[key]["nodes"] for r in group)))
    return by_task


def run(input_file, out, jobs, depth, nodes, policies=POLICIES):
    with input_file.open(encoding="utf-8") as f:
        tasks = [r for r in map(json.loads, f) if r["task"] in ("attack", "defence")]
    write_rows(tasks, lambda r: trial(r, depth, nodes, policies), out, jobs)
    with out.open(encoding="utf-8") as f:
        print(json.dumps(summarize(list(map(json.loads, f))), indent=2))


def matched(path, out, jobs, count=120, seed=902213):
    """Same-position wall-clock control. Check the moves after timing finishes."""
    policies = ("base", "sparse", "bound", "contour")
    with path.open(encoding="utf-8") as stream:
        rows = list(map(json.loads, stream))
    rng = Random(seed)
    tests = []
    for kind in ("attack", "defence"):
        group = [row for row in rows if row["task"] == kind]
        if len(group) < count:
            raise ValueError("Insufficient positions")
        tests.extend(rng.sample(group, count))
    rng.shuffle(tests)
    # Interleave the players in randomized blocks, never measure solving
    # the certificate against an opponent's clock.
    schedule = []
    for first in range(0, len(tests), 3):
        block = [(i, key) for i in range(first, min(first + 3, len(tests))) for key in policies]
        rng.shuffle(block)
        schedule.extend(block)

    def play(item):
        i, policy = item
        g = position(Game, tests[i]["moves"])
        start = perf_counter_ns()
        a, score, depth, nodes, full = g.strategy_timed(890_000_000, policy)
        elapsed = perf_counter_ns() - start
        if a not in g.get_available_actions():
            raise ValueError("Illegal move")
        return i, policy, dict(action=a, score=score, depth=depth, nodes=nodes, full=full,
                               ns=elapsed, flag=elapsed > 925_000_000)

    def confirm(row):
        g = position(Game, row["moves"])
        labels = {}
        for rec in row["results"].values():
            a = rec["action"]
            if a not in labels:
                labels[a] = check_move(g, row["task"], a, len(row["moves"]) % 2)
            ok = labels[a]
            rec["status"] = "unknown" if ok is None else "ok" if ok else "miss"
        return row

    for row in tests:
        row["results"] = {k: None for k in policies}
    with out.open("x", encoding="utf-8") as stream, ThreadPoolExecutor(jobs) as pool:
        for n, (i, name, data) in enumerate(pool.map(play, schedule), 1):
            tests[i]["results"][name] = data
            if n % 120 == 0:
                print(n, len(schedule), flush=True)
        for row in pool.map(confirm, tests):
            print(json.dumps(row, separators=(",", ":")), file=stream)
    clean = [r for r in tests if not any(s["flag"] for s in r["results"].values())]
    print("positions", len(tests), "without any flags", len(clean))
    print(json.dumps(summarize(clean), indent=2))


def adjudicate(row, budget):
    """Check whether missing a tactical deadline also lost game points."""
    g = position(Game, row["moves"])
    player = len(row["moves"]) % 2
    if identity(g) != row["key"]:
        raise ValueError("Position identity mismatch")
    moves = {}
    attack = row["task"] == "attack"
    root = g.can_force_win(9, budget) if attack else g.solve_endgame(budget)
    if attack and (not root or not root[0]):
        raise ValueError("Could not reproduce the attack")
    for policy, rec in row["results"].items():
        if rec["status"] != "miss":
            continue
        action = rec["action"]
        if action in moves:
            moves[action]["policies"].append(policy)
            continue
        if check_move(g, row["task"], action, player) is not False:
            raise ValueError("Could not reproduce the missed deadline")
        # A confirmed defence miss loses immediately or within ten plies.
        # For an attack let a longer forced win settle W/D/L cheaply first.
        outcome = -1 if not attack else None
        attempts = {}
        if attack:
            for horizon in (11, 13, 15, 17):
                proof = verify(g, player, action, horizon, True, budget)
                attempts[horizon] = proof
                if not proof:
                    break
                if proof[0]:
                    outcome = 1
                    break
            if outcome is None:
                child = g.clone()
                if not child.do_action(action, True):
                    raise ValueError("Illegal move")
                over, winner = child.is_game_over()
                if over:
                    outcome = int(winner == player) - int(winner == 1 - player)
                else:
                    solved = child.solve_endgame(budget)
                    outcome = -solved[1] if solved else None
        moves[action] = dict(policies=[policy], outcome=outcome, attempts=attempts)
    return dict(key=row["key"], task=row["task"], budget=budget, moves=row["moves"],
                best=1 if attack else root[1] if root else None, results=moves)


def outcomes(path, out, jobs, budget):
    with path.open(encoding="utf-8") as stream:
        rows = [r for r in map(json.loads, stream)
                if not any(t["flag"] for t in r["results"].values())
                and any(t["status"] == "miss" for t in r["results"].values())]
    write_rows(rows, lambda row: adjudicate(row, budget), out, jobs)
