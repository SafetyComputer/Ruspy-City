"""Independent labels for adjudicating replayed moves. Preserve unsolved cases."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json

from ruspy_city import Game
if __package__:
    from .position_dataset import HERE, archives, identity, records
    from .time_control import position
else:
    from position_dataset import HERE, archives, identity, records
    from time_control import position


def samples():
    # A tactical suite and a separate sample of game transitions. The latter
    # is intentionally biased towards positions that can be solved exactly.
    horizon = json.loads((HERE / "cases/v6-horizon.json").read_text(encoding="utf-8"))
    seen = set()
    for i, moves in enumerate(horizon):
        key = identity(position(Game, moves))
        seen.add(key)
        yield dict(kind="in9", id=i, moves=moves, key=key)
    paths = [(s, p) for s, p in archives() if s == "clock" or
             (s == "check" and p.name in ("v3-4m.json", "v3-repeat-4m.json"))]
    for r in records(paths):
        for left in (6, 7, 10, 11):
            moves = r["moves"][:-left]
            if len(moves) < max(r["prefix"], 16):
                continue
            g = position(Game, moves)
            key = identity(g)
            if key in seen:
                continue
            seen.add(key)
            yield dict(kind="wdl", source=r["source"], game=r["game"], moves=moves,
                       played=r["moves"][-left], key=key, cluster=r["cluster"])


def prove(case):
    board = position(Game, case["moves"])
    if case["kind"] == "in9":
        proof = board.can_force_win(9, 500_000)
        case["target"] = int(proof[0]) if proof else None
    else:
        proof = board.solve_endgame(300_000)
        case["target"] = proof[1] if proof else None
        case["best"] = proof[0] if proof else None
    case["immediate"] = board.can_force_win(1, 1024)[0]
    return case


def label(out, jobs):
    counts = Counter()
    with out.open("x", encoding="utf-8") as f, ThreadPoolExecutor(jobs) as pool:
        for i, case in enumerate(pool.map(prove, samples()), 1):
            counts[case["kind"], case["target"]] += 1
            print(json.dumps(case, separators=(",", ":")), file=f)
            if i % 500 == 0:
                print(i, counts, flush=True)
    print(counts, flush=True)
