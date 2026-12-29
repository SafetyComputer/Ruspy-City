"""Run paired 7x7 games with the original rules as referee."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from pathlib import Path
import sys
from time import perf_counter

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


def play(task):
    args, index, side = task
    game = Game(7, 7)
    actions = list(OPENINGS[index])
    for action in actions:
        if game.game_over() or not game.do_action(action, True):
            raise ValueError(f"Invalid opening {index}: {actions}")
    elapsed = [0.0, 0.0]
    depths = [[], []]
    if args.opponent == "mcts":
        from alphazero import ChessBoard, TerritoryMCTS
        mcts = TerritoryMCTS(c_puct=4, n_iters=args.iters)
    while not game.game_over():
        player = len(actions) % 2
        start = perf_counter()
        if player == side or args.opponent == "search":
            budget = args.nodes if player == side else args.other_nodes
            action, _, depth, _ = game.search_analysis(budget)
            depths[player].append(depth)
        elif args.opponent == "minimax":
            action = game.minimax_best_move()
        else:
            board = ChessBoard(game=game)
            board.step_count = len(actions)
            action = mcts.get_action(board)
        elapsed[player] += perf_counter() - start
        if len(actions) >= 84 or not game.do_action(action, True):
            raise RuntimeError(f"Illegal move {action} after {actions}")
        actions.append(action)
        if args.verbose:
            print(index, side, len(actions), action, round(elapsed[player], 2),
                  file=sys.stderr, flush=True)
    winner, score = game.game_result()
    margin = score[side] - score[1 - side]
    return {
        "opening": index,
        "search_color": ("Blue", "Green")[side],
        "result": "W" if margin > 0 else "L" if margin < 0 else "D",
        "winner": winner, "score": score, "Moves": actions,
        "seconds": [round(t, 4) for t in elapsed], "depths": depths,
    }


def save_replay(record, directory, opponent):
    name = f"{opponent}-{record['opening']:02}-{record['search_color']}.abc"
    with (directory / name).open("x", encoding="utf-8") as file:
        json.dump(record, file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=4_000_000)
    parser.add_argument("--opponent", choices=["minimax", "mcts", "search"], default="minimax")
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--other-nodes", type=int, default=100_000)
    parser.add_argument("--openings", nargs="+", type=int, choices=range(len(OPENINGS)), default=[0])
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output", type=Path, help="write all results to one JSON file")
    parser.add_argument("--save-games", type=Path, help="new directory for importable .abc games")
    args = parser.parse_args()
    if args.jobs < 1 or args.iters < 1:
        parser.error("--jobs and --iters must be positive")
    if args.nodes < 1024 or args.other_nodes < 1024:
        parser.error("node budgets must be at least 1024")
    if len(set(args.openings)) != len(args.openings):
        parser.error("each opening should only appear once")
    if args.save_games:
        args.save_games.mkdir(parents=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    # The Rust engines release the GIL. Python MCTS needs separate processes.
    executor = ThreadPoolExecutor
    if args.opponent == "mcts":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        executor = ProcessPoolExecutor
    tasks = [(args, idx, side) for idx in args.openings for side in (0, 1)]
    results = []
    with executor(max_workers=args.jobs) as pool:
        for record in pool.map(play, tasks):
            results.append(record)
            if args.save_games:
                save_replay(record, args.save_games, args.opponent)
            print(json.dumps(record), flush=True)
    print("Search W/D/L", *(sum(r["result"] == key for r in results) for key in "WDL"))
    for color in ("Blue", "Green"):
        games = [r for r in results if r["search_color"] == color]
        print(color, "W/D/L", *(sum(r["result"] == key for r in games) for key in "WDL"))
    if args.output:
        settings = {k: v for k, v in vars(args).items() if k not in ("save_games", "output")}
        args.output.write_text(json.dumps(dict(settings=settings, games=results),
                                          indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
