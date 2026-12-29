"""Review a recorded game offline. Search every pre-move position just once."""
import argparse
import json
from pathlib import Path

import ruspy_city
from app.common.game_convert import convertMoveToNotation
from app.common.records import load_moves

# The 7x7 board starts with 84 open edges. Only terminal scores can reach
# this range. Ordinary heuristic scores do not measure win probabilities.
MATE = 30_000 - 84


def review(moves, nodes):
    game = ruspy_city.Game(7, 7)
    notation = convertMoveToNotation(moves)
    rows = []
    for i, move in enumerate(moves):
        recommended, score, depth, visited = game.search_analysis(nodes)
        if not game.do_action(move, True):
            raise ValueError(f"Illegal move {i + 1}")
        rows.append({
            "ply": i + 1, "side": "Green" if i % 2 else "Blue",
            "played": notation[i],
            "suggested": convertMoveToNotation(moves[:i] + [recommended])[-1],
            "score": score, "depth": depth, "nodes": visited,
        })
    for row, reply in zip(rows, rows[1:]):
        # Mark the first transition to a losing line. A bounded search
        # can miss a prior loss, so this is a cue for review, not proof.
        if row["score"] > -MATE and reply["score"] >= MATE:
            row["winning_reply"] = reply["suggested"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path, help="a .abc game or autosave")
    parser.add_argument("--nodes", type=int, default=250_000)
    parser.add_argument("--output", type=Path, help="optional new JSON report")
    args = parser.parse_args()
    if args.nodes < 1024:
        parser.error("--nodes must be at least 1024")
    if args.output and args.output.exists():
        parser.error("choose a new report file")
    moves = load_moves(args.game)
    rows = review(moves, args.nodes)
    print("Move  Side   Played  Suggested  Score  Depth  Review")
    for row in rows:
        hint = ""
        if "winning_reply" in row:
            hint = "Check reply " + row["winning_reply"]
        print(f"{row['ply']:>4}  {row['side']:<5}  {row['played']:<6}  "
              f"{row['suggested']:<9} {row['score']:>6}  {row['depth']:>5}  {hint}")
    if args.output:
        result = {"engine": ruspy_city.ENGINE_VERSION, "budget": args.nodes,
                  "Moves": moves, "analysis": rows}
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2)


if __name__ == "__main__":
    main()
