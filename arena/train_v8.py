"""Fit the v8 value network with the frozen v7 player and recorded results.

Run via run_expert.py train-v8. The ordering network stays at v7.
Only offline fitting needs NumPy and PyTorch.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

from ruspy_city import ENGINE_VERSION, Game

if __package__:
    from .train_v7 import games as earlier_games, play, rust
else:
    from train_v7 import games as earlier_games, play, rust


def games():
    yield from earlier_games()
    folder = Path(__file__).parent / "results" / "v7"
    for path in sorted(folder.glob("*.json"), key=lambda p: p.name.lower()):
        yield from json.loads(path.read_text(encoding="utf8"))["games"]


def label(item):
    index, record = item
    rng = random.Random(9297 + index)
    game = Game(7, 7)
    moves, prefix = record["Moves"], record["prefix"]
    if moves[:len(prefix)] != prefix:
        raise ValueError(f"Bad prefix in game {index}")
    rows = []
    for ply, move in enumerate(moves):
        if ply >= len(prefix):
            outcome = 0 if record["winner"] == "Draw" else (
                1 if record["winner"] == ("Blue", "Green")[ply % 2] else -1)
            best, score, _, _ = game.search_analysis(12288)
            features = dict(game.training_rows())
            rows.append([outcome, score, *features[-1]])
            # Include the teacher's alternative as well as less likely
            # moves. Sample before filtering terminals for reproducibility.
            if ply + 2 < len(moves):
                legal = sorted(set(game.get_available_actions()) - {move, best})
                others = [best] if best != move else []
                others.extend(rng.sample(legal, min(2, len(legal))))
                for other in others:
                    if other in features:
                        child = game.clone()
                        play(child, other)
                        # Each child is evaluated from its own side to move.
                        rows.append([2, child.search_analysis(6144)[1], *features[other]])
        play(game, move)
    if not game.game_over() or game.game_result() != (record["winner"], tuple(record["score"])):
        raise ValueError(f"Bad result in game {index}")
    return rows


def examples(directory, jobs):
    import numpy as np

    if ENGINE_VERSION != "expert-v7" or not hasattr(Game, "training_rows"):
        raise ValueError("Run the default v7 engine with training enabled via run_expert.py train-v8")
    # Write in game order irrespective of which worker finishes first.
    with ThreadPoolExecutor(jobs) as pool, (directory / "value.bin").open("xb") as out:
        for i, rows in enumerate(pool.map(label, enumerate(games())), 1):
            np.asarray(rows, dtype=np.int16).tofile(out)
            if i % 500 == 0:
                print(i, "games", flush=True)


def train(directory):
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as fn

    torch.set_num_threads(3)
    torch.manual_seed(86806)
    data = np.fromfile(directory / "value.bin", np.int16).reshape(-1, 66).astype("f")
    outcome, score = torch.tensor(data[:, :2]).T
    features = torch.tensor(data[:, 2:])
    mean = features.mean(0)
    std = features.std(0).clamp_min(.5)
    x = (features - mean) / std
    played = outcome != 2
    estimate = torch.sigmoid((score - 12) / 115)
    target = torch.where(played, .65 * estimate + .175 * (1 + outcome), estimate)
    weight = torch.where(played, 2., torch.where(score.abs() > 20000, .45, 1.))
    print(len(x), "value rows,", played.sum().item(), "played positions", flush=True)
    model = nn.Sequential(nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.009)
    for epoch in range(36):
        if epoch in (24, 32):
            optimizer.param_groups[0]["lr"] *= .25
        for ix in torch.randperm(len(x)).split(2048):
            loss = fn.binary_cross_entropy_with_logits(
                model(x[ix]).flatten(), target[ix], weight=weight[ix])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    source = "// Generated offline from archived games and v7 searches.\nuse super::Network;\n\n"
    with torch.no_grad():
        source += rust("VALUE", model, mean, std)
    (directory / "value_v8.rs").write_text(source, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.jobs < 1 or args.out.exists():
        parser.error("choose positive --jobs and a fresh --out directory")
    args.out.mkdir(parents=True)
    examples(args.out, args.jobs)
    train(args.out)
