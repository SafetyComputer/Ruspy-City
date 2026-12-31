"""Matched-depth experiments with independent W/D/L and win-in-nine checks."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from ruspy_city import Game

if __package__:
    from .audit_search import verify
    from .check_endgames import move_outcome
    from .time_control import position
else:
    from audit_search import verify
    from check_endgames import move_outcome
    from time_control import position


def probes(kind):
    for d in (3, 5, 7, 9):
        if d == 9 and kind != "in9":
            continue
        yield f"A{d}", d, False, "base"
        yield f"B{d}", d, True, "base"
        if d in (7, 9):
            yield f"no_tail{d}", d, False, "no-tail"
            yield f"no_reduction{d}", d, False, "no-reduction"
        if d in (3, 5):
            yield f"C{d}", d, True, "risk"
            yield f"D{d}", d, False, "risk"
        if d == 7:
            yield "shield7", d, False, "shield"
            yield "pressure7", d, False, "pressure"


def inspect(case):
    moves = case["moves"]
    g = position(Game, moves)
    player = len(moves) % 2
    labels = {}
    if case["kind"] == "wdl":
        labels[case["best"]] = case["target"]

    def evaluate(action):
        if action not in labels:
            if case["kind"] == "wdl":
                labels[action] = move_outcome(g, action, player, 1_500_000)
            else:
                proof = verify(g, player, action, 9, True, 1_500_000)
                labels[action] = int(proof[0]) if proof else None
        return labels[action]

    results = {}
    for name, depth, full, policy in probes(case["kind"]):
        cap = 500_000 if depth <= 7 else 3_000_000
        answer, used, _ = g.strategy_probe(depth, cap, full, policy, False)
        if answer is None:
            results[name] = dict(status="unfinished", nodes=used)
            continue
        action, value, completed = answer
        label = evaluate(action)
        status = ("unknown" if label is None else
                  "kept" if label == case["target"] else "miss")
        results[name] = dict(action=action, depth=completed, score=value,
                             nodes=used, label=label, status=status)
    if "played" in case:
        label = evaluate(case["played"])
        results["played"] = dict(action=case["played"], label=label, status=(
            "unknown" if label is None else "kept" if label == case["target"] else "miss"))
    return dict(case=case, results=results)


def summary(rows):
    result = {}
    for kind in ("wdl", "in9"):
        group = [r["results"] for r in rows if r["case"]["kind"] == kind]
        stats, pairs = {}, {}
        for name in sorted({key for g in group for key in g}):
            stats[name] = dict(Counter(g[name]["status"] for g in group))
        for x, y in [("A3", "B3"), ("B3", "C3"), ("A3", "D3"), ("D3", "C3"),
                     ("A5", "B5"), ("A7", "B7"), ("A9", "B9"),
                     ("A5", "D5"), ("B5", "C5"),
                     ("A7", "no_tail7"), ("A7", "no_reduction7"),
                     ("A9", "no_tail9"), ("A9", "no_reduction9"),
                     ("A7", "shield7"), ("A7", "pressure7")]:
            if x not in stats:
                continue
            def transition(g):
                a, b = g[x]["status"], g[y]["status"]
                if {a, b} - {"kept", "miss"}:
                    return "unknown"
                return a if a == b else ("rescued" if b == "kept" else "introduced")
            pairs[x + "/" + y] = dict(Counter(map(transition, group)))
        result[kind] = dict(n=len(group), profiles=stats, pairs=pairs)
    return result


def run(path, out, jobs):
    with path.open(encoding="utf-8") as f:
        cases = [c for c in map(json.loads, f) if not c["immediate"] and
                 (c["target"] == 1 or (c["kind"] == "wdl" and c["target"] == 0))]
    records = []
    with out.open("x", encoding="utf-8") as f, ThreadPoolExecutor(jobs) as pool:
        for i, row in enumerate(pool.map(inspect, cases), 1):
            records.append(row)
            print(json.dumps(row, separators=(",", ":")), file=f)
            if i % 100 == 0:
                print(i, len(cases), flush=True)
    return summary(records)
