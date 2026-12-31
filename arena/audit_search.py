"""Check selective search's mate claims with independent full-width searches."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from ruspy_city import Game

if __package__:
    from .search_match import load_engine
else:
    from search_match import load_engine


def verify(position, player, action, plies, winning, limit):
    """For a win prove the chosen move works. For a loss prove every move loses."""
    if not winning:
        return position.can_force_win(plies, limit, opponent=True)
    child = position.clone()
    if not child.do_action(action, True):
        raise ValueError("Illegal move in winning line")
    over, winner = child.is_game_over()
    if over or plies == 1:
        return (over and winner == player, 0)
    # The attacker is now the opponent. Keep the real turn order.
    return child.can_force_win(plies - 1, limit, opponent=True)


def inspect(prefix, engines, budgets, limit, win_in=None):
    if not isinstance(prefix, list) or any(type(m) is not int or not 0 <= m < 100 for m in prefix):
        raise ValueError("Expected a list of action IDs")
    reference = Game(7, 7)
    for move in prefix:
        if reference.game_over() or not reference.do_action(move, True):
            raise ValueError("Invalid position prefix")
    if reference.game_over():
        raise ValueError("Position is terminal")
    legal = reference.get_available_actions()
    proofs, rows = {}, []
    player = len(prefix) % 2

    def certificate(action, plies, winning):
        key = (action if winning else None, plies)
        if key not in proofs:
            proofs[key] = verify(reference, player, action, plies, winning, limit)
        return proofs[key]

    # This query is independent of all the engines' claimed scores.
    available = reference.can_force_win(win_in, limit) if win_in else None
    for name, factory in engines.items():
        game = factory(7, 7)
        for move in prefix:
            if not game.do_action(move, True):
                raise ValueError("Engines disagree on position")
        previous = None
        for budget in budgets:
            action, score, depth, used = game.search_analysis(budget)
            if action not in legal or not 0 < used <= budget:
                raise ValueError("Invalid search result")
            distance = 30_000 - abs(score)
            status = "heuristic"
            if 1 <= distance <= 84:
                proof = certificate(action, distance, score > 0)
                status = "unknown" if proof is None else "confirmed" if proof[0] else "refuted"
            rows.append(dict(engine=name, budget=budget, action=action, score=score,
                             depth=depth, nodes=used, status=status,
                             changed=None if previous is None else previous != action))
            if win_in:
                if available is None:
                    result = "unknown_position"
                elif not available[0]:
                    result = "unavailable"
                else:
                    kept = certificate(action, win_in, True)
                    result = "unknown_move" if kept is None else "kept" if kept[0] else "missed"
                rows[-1]["opportunity"] = result
            previous = action
    return rows


def audit(prefixes, engines, budgets, limit, jobs, win_in=None):
    # Keep input order even when a difficult proof finishes later.
    counts = {name: {str(n): Counter() for n in budgets} for name in engines}
    rows = []
    with ThreadPoolExecutor(jobs) as pool:
        for index, records in enumerate(pool.map(
                lambda p: inspect(p, engines, budgets, limit, win_in), prefixes)):
            for row in records:
                c = counts[row["engine"]][str(row["budget"])]
                c[row["status"]] += 1
                if win_in:
                    c[row["opportunity"]] += 1
                if row["changed"] is not None:
                    c["changed"] += int(row["changed"])
            rows.append(dict(prefix=prefixes[index], decisions=records))
    return dict(proof_nodes=limit, win_in=win_in, counts=counts, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("positions", type=Path, help="JSON array of 7x7 action prefixes")
    parser.add_argument("--baseline", type=Path, help="optional trusted frozen extension")
    parser.add_argument("--baseline-commit", help=argparse.SUPPRESS)
    parser.add_argument("--budgets", type=int, nargs="+", default=[200_000, 1_200_000])
    parser.add_argument("--proof-nodes", type=int, default=1_000_000)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--win-in", type=int, help="also check for missed wins within N plies")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (min(*args.budgets, args.proof_nodes) < 1024 or args.jobs < 1
            or sorted(set(args.budgets)) != args.budgets):
        parser.error("use increasing budgets >= 1024, proof nodes >= 1024 and positive jobs")
    if args.win_in is not None and not 1 <= args.win_in <= 84:
        parser.error("choose a win horizon in 1..84")
    if args.out and args.out.exists():
        parser.error("choose a new output path")
    prefixes = json.loads(args.positions.read_text(encoding="utf-8-sig"))
    if not isinstance(prefixes, list) or not prefixes:
        parser.error("expected a nonempty array of positions")
    engines = {"current": Game}
    if args.baseline:
        engines["baseline"] = load_engine(args.baseline)
    report = audit(prefixes, engines, args.budgets, args.proof_nodes, args.jobs, args.win_in)
    if args.baseline_commit:
        report["baseline_commit"] = args.baseline_commit
    print(json.dumps(report["counts"], indent=2))
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(report, f, separators=(",", ":"))
            f.write("\n")


if __name__ == "__main__":
    main()
