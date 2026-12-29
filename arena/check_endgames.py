"""Score search moves against exact outcomes from a zugzwang report."""
import argparse
from collections import Counter
import json
from pathlib import Path

from ruspy_city import Game

if __package__:
    from .search_match import load_engine
else:
    from search_match import load_engine


def move_outcome(position, action, player, limit):
    """Full-width outcome for the player who chose action, or unknown."""
    game = position.clone()
    if not game.do_action(action, True):
        raise ValueError("Illegal engine move")
    over, winner = game.is_game_over()
    if over:
        return 0 if winner is None else 1 if winner == player else -1
    # Most replies are easy. Retry unresolved ones with the original proof budget.
    proof = game.solve_endgame(min(limit, 10_000))
    if not proof and limit > 10_000:
        proof = game.solve_endgame(limit)
    return -proof[1] if proof else None


def compare(data, engines, budgets):
    root = Path(__file__).parent / "results" / "v3"
    files = {p.name: json.loads(p.read_text(encoding="utf-8"))["games"] for p in root.glob("*.json")}
    scores = {str(n): {name: Counter() for name in engines} for n in budgets}
    for row in data["rows"]:
        if row["play"] is None:
            continue
        moves = files[row["file"]][row["game"]]["Moves"][:row["ply"]]
        games = {name: factory(7, 7) for name, factory in engines.items()}
        for game in games.values():
            for action in moves:
                if not game.do_action(action, True):
                    raise ValueError("Illegal prefix")
        outcomes = {}
        for n in budgets:
            for name, game in games.items():
                action, _, _, used = game.search_analysis(n)
                if action not in outcomes:
                    outcomes[action] = move_outcome(games["current"], action, len(moves) % 2, data["nodes"])
                value = outcomes[action]
                if value is not None and value > row["play"][1]:
                    raise ValueError("Move improves on a claimed proof")
                score = scores[str(n)][name]
                score["nodes"] += used
                if value is None:
                    score["unknown"] += 1
                elif value < row["play"][1]:
                    score["worse"] += 1
                else:
                    score["optimal"] += 1
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proofs", type=Path, help="JSON from zugzwang --out")
    parser.add_argument("--baseline", type=Path, required=True, help="trusted frozen native extension")
    parser.add_argument("--budgets", type=int, nargs="+", default=[1024, 10_000, 100_000])
    args = parser.parse_args()
    if min(args.budgets) < 1024 or len(set(args.budgets)) != len(args.budgets):
        parser.error("choose distinct budgets of at least 1024 nodes")
    data = json.loads(args.proofs.read_text(encoding="utf-8"))
    scores = compare(data, {"baseline": load_engine(args.baseline), "current": Game}, args.budgets)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
