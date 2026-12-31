"""Solve both turns of congested positions from the frozen 7x7 corpus."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median, quantiles

from ruspy_city import Game

if __package__:
    from .endgames import _graph, _component, measure
else:
    from endgames import _graph, _component, measure


def compare_turns(game, budget):
    """Compare outcomes from the actual player's viewpoint. Never play a pass."""
    play = game.solve_endgame(budget)
    other = game.solve_endgame(budget, switch_turn=True)
    status = "unknown"
    if play and other:
        # If we could pass, our score would be the negative of theirs.
        delta = -other[1] - play[1]
        status = "pass_better" if delta > 0 else "pass_worse" if delta < 0 else "equal"
    return {"play": play, "switched": other, "status": status}


def positions(paths, max_edges):
    for path in paths:
        records = json.loads(path.read_text(encoding="utf-8"))["games"]
        for index, record in enumerate(records):
            game = Game(7, 7)
            for ply, action in enumerate(record["Moves"]):
                if ply >= len(record["prefix"]):
                    r, c = game.get_player_pos()[0]
                    edges = _component(_graph(game.get_state_planes()), 7 * r + c)[2]
                    if edges <= max_edges:
                        yield game, {"file": path.name, "game": index, "ply": ply, "edges": edges}
                if game.game_over() or not game.do_action(action, True):
                    raise ValueError(f"Invalid game {index} in {path}")


def analyze(paths, max_edges, budget, distances=False):
    rows = []
    for game, meta in positions(paths, max_edges):
        width = measure(game)
        proof = compare_turns(game, budget)
        if distances:
            result = game.solve_endgame(budget, distance=True)
            if result and proof["play"] and result[1] != proof["play"][1]:
                raise RuntimeError(f"Inconsistent proofs at {meta}")
            meta["distance"] = result[3] if result else None
        rows.append(dict(meta, legal=width["actions"], safe=width["safe_actions"],
                         immediate=width["wins"], **proof))
    return rows


def summary(rows):
    counts = Counter(r["status"] for r in rows)
    visits = [r["play"][2] for r in rows if r["play"]]
    decisive = [r["distance"] for r in rows if r.get("distance")]
    deep = [r["distance"] for r in rows if r.get("distance") and r["safe"] and not r["immediate"]]
    return {
        "decisive_distances": len(decisive),
        "nontrivial_decisive": len(deep),
        "nontrivial_plies_quartiles": quantiles(deep, n=4, method="inclusive") if len(deep) > 1 else None,
        "longest_decisive": max(decisive, default=None),
        "mutual_loss": sum(r["status"] == "pass_better" and r["play"][1] == r["switched"][1] == -1
                           for r in rows),
        "positions": len(rows), "games": len({(r["file"], r["game"]) for r in rows}),
        "counts": dict(counts), "normal_solved": len(visits),
        "median_solved_nodes": median(visits) if visits else None,
        "pass_better_with_safe_move": sum(
            r["status"] == "pass_better" and r["safe"] > 0 for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=100_000)
    parser.add_argument("--max-edges", type=int, default=24)
    parser.add_argument("--distances", action="store_true", help="also prove decisive ply counts")
    parser.add_argument("--out", type=Path, help="include individual decisions in a new JSON file")
    args = parser.parse_args()
    if not 1 <= args.max_edges <= 84 or args.nodes < 1024:
        parser.error("use 1..84 edges and at least 1024 nodes")
    if args.out and args.out.exists():
        parser.error("choose a new output path")
    paths = sorted((Path(__file__).parent / "results/v3").glob("*.json"))
    rows = analyze(paths, args.max_edges, args.nodes, args.distances)
    report = {"distances": args.distances, "nodes": args.nodes, "max_edges": args.max_edges, **summary(rows)}
    print(json.dumps(report, indent=2))
    if args.out:
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(dict(report, rows=rows), file, indent=2)


if __name__ == "__main__":
    main()
