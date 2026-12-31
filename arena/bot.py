"""Answer one independent 7x7 position per line of JSON on standard input."""
import argparse
import json
import sys

from ruspy_city import Game


def analyse(request, nodes):
    # Keep the protocol independent of Qt and its startup output.
    moves = request.get("Moves") if isinstance(request, dict) else None
    if not isinstance(moves, list) or len(moves) > 84:
        raise ValueError("Expected a Moves array of at most 84 actions")
    game = Game(7, 7)
    for step, move in enumerate(moves, 1):
        if (type(move) is not int or not 0 <= move < 100
                or game.game_over() or not game.do_action(move, True)):
            raise ValueError(f"Invalid move at step {step}")
    if game.game_over():
        raise ValueError("Game already over")
    action, score, depth, visited = game.search_analysis(nodes)
    return {"action": action, "score": score, "depth": depth, "nodes": visited}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=4_000_000)
    args = parser.parse_args()
    if not 1024 <= args.nodes < 2**64:
        parser.error("--nodes must be an unsigned 64-bit integer of at least 1024")
    for line in sys.stdin.buffer:
        try:
            reply = analyse(json.loads(line), args.nodes)
        except (ValueError, RecursionError) as error:
            reply = {"error": str(error)}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
