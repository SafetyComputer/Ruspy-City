"""Compare two Expert builds or node budgets in paired 7x7 games."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.machinery
import importlib.util
import json
import random
from pathlib import Path
import sys
from time import perf_counter

import ruspy_city
from ruspy_city import Game


# Fixed prefixes in the same action notation as .abc. Swap engines, not
# colours of the position, so both players face the same opening advantage.
OPENINGS = [
    (),
    (80, 19),
    (81, 5),
    (82, 18),
    (83, 7),
    (96, 1),
    (62, 18),
    (78, 20),
    (91, 6),
    (88, 16),
    (99, 9),
    (61, 8),
]


def load_engine(path, alias="opponent"):
    """Load a trusted second PyO3 extension without installing it."""
    if path.suffix.lower() not in (".pyd", ".so") or not path.is_file():
        raise ValueError("Expected an existing .pyd or .so file")
    spec = importlib.util.spec_from_file_location(f"{alias}.ruspy_city", path.resolve())
    if not spec or not isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
        raise ValueError("Unable to load extension on this platform")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Game


def opening(index, seed):
    if seed is None:
        return OPENINGS[index]
    if index == 0:
        return ()
    # Only prefix generation uses a PRNG. No engine samples moves.
    rng = random.Random(f"{seed}/{index}")
    game = Game(7, 7)
    moves = []
    for _ in range(2 * (1 + (index - 1) % 3)):
        candidates = sorted(game.get_available_actions())
        rng.shuffle(candidates)
        for action in candidates:
            test = game.clone()
            if test.do_action(action, True) and not test.game_over():
                game = test
                moves.append(action)
                break
        else:
            raise ValueError(f"Cannot extend opening {index}")
    return tuple(moves)


def play(task):
    args, index, prefix, side, opponent = task
    return play_game(Game, opponent, prefix, index, side,
                     args.nodes, args.other_nodes, args.verbose)


def play_game(candidate, opponent, prefix, index, side, nodes, other_nodes, verbose=False):
    """Play one independently adjudicated game. The two engines own separate states."""
    game = candidate(7, 7)
    other = opponent(7, 7)
    actions = list(prefix)
    for action in actions:
        if (game.game_over() or other.game_over() or not game.do_action(action, True)
                or not other.do_action(action, True)):
            raise ValueError(f"Invalid opening {index}: {actions}")
    if game.game_over() or other.game_over():
        raise ValueError("Opening ends the game")
    elapsed = [0.0, 0.0]
    depths = [[], []]
    visited = [0, 0]
    while not game.game_over():
        player = len(actions) % 2
        start = perf_counter()
        budget = nodes if player == side else other_nodes
        engine = game if player == side else other
        action, _, depth, used = engine.search_analysis(budget)
        if not 1 <= used <= budget or depth < 1:
            raise RuntimeError(f"Bad search statistics for opening {index}")
        visited[player] += used
        depths[player].append(depth)
        elapsed[player] += perf_counter() - start
        if (len(actions) >= 84 or not game.do_action(action, True)
                or not other.do_action(action, True) or game.game_over() != other.game_over()):
            raise RuntimeError(f"Illegal move {action} after {actions}")
        actions.append(action)
        if verbose:
            print(index, side, len(actions), action, round(elapsed[player], 2),
                  file=sys.stderr, flush=True)
    winner, score = game.game_result()
    if (winner, score) != other.game_result():
        raise RuntimeError("Inconsistent final score")
    margin = score[side] - score[1 - side]
    return {
        "opening": index, "prefix": list(prefix),
        "search_color": ("Blue", "Green")[side],
        "result": "W" if margin > 0 else "L" if margin < 0 else "D",
        "winner": winner, "score": score, "Moves": actions, "nodes": visited,
        "seconds": [round(t, 4) for t in elapsed], "depths": depths,
    }


def save_replay(record, directory):
    name = f"expert-{record['opening']:02}-{record['search_color']}.abc"
    with (directory / name).open("x", encoding="utf-8") as file:
        json.dump(record, file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=4_000_000)
    parser.add_argument("--other-nodes", type=int,
                        help="default to equal nodes with --baseline, otherwise 100000")
    parser.add_argument("--baseline", type=Path, help="trusted older ruspy_city extension (.pyd/.so)")
    parser.add_argument("--seed", type=int, help="use reproducible alternative opening prefixes")
    parser.add_argument("--openings", nargs="+", type=int, default=[0])
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output", type=Path, help="write all results to one JSON file")
    parser.add_argument("--save-games", type=Path, help="new directory for importable .abc games")
    args = parser.parse_args()
    if args.other_nodes is None:
        args.other_nodes = args.nodes if args.baseline else 100_000
    if any(i < 0 or (args.seed is None and i >= len(OPENINGS)) for i in args.openings):
        parser.error("use an existing opening ID or specify --seed for new openings")
    opponent = load_engine(args.baseline) if args.baseline else Game
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.nodes < 1024 or args.other_nodes < 1024:
        parser.error("node budgets must be at least 1024")
    if len(set(args.openings)) != len(args.openings):
        parser.error("each opening should only appear once")
    prefixes = {i: opening(i, args.seed) for i in args.openings}
    if len(set(prefixes.values())) != len(prefixes):
        parser.error("duplicate opening moves, use different IDs or a different seed")
    if args.output and args.output.exists():
        parser.error("choose a new output path to preserve previous results")
    if args.save_games:
        args.save_games.mkdir(parents=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    tasks = [(args, idx, moves, side, opponent) for idx, moves in prefixes.items() for side in (0, 1)]
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for record in pool.map(play, tasks):
            results.append(record)
            if args.save_games:
                save_replay(record, args.save_games)
            print(json.dumps(record), flush=True)
    print("Search W/D/L", *(sum(r["result"] == key for r in results) for key in "WDL"))
    for color in ("Blue", "Green"):
        games = [r for r in results if r["search_color"] == color]
        print(color, "W/D/L", *(sum(r["result"] == key for r in games) for key in "WDL"))
    if args.output:
        settings = {k: v for k, v in vars(args).items() if k not in ("save_games", "output", "baseline")}
        settings["engine"] = getattr(ruspy_city, "ENGINE_VERSION", "unversioned")
        native = getattr(ruspy_city, "ruspy_city", ruspy_city)
        settings["candidate_sha256"] = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
        settings["opponent"] = "baseline" if args.baseline else "search"
        if args.baseline:
            settings["baseline_sha256"] = hashlib.sha256(args.baseline.read_bytes()).hexdigest()
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(dict(settings=settings, games=results), file, indent=2)


if __name__ == "__main__":
    main()
