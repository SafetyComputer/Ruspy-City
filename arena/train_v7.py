"""Rebuild Expert v7's two small networks from archived v3–v6 matches.

Run with run_expert.py train-v7. Only this offline command needs NumPy and
CPU PyTorch. The output is a new Rust source file for inspection or comparison.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

from ruspy_city import Game

if __package__:
    from .search_match import load_engine
else:
    from search_match import load_engine


def games():
    root = Path(__file__).parent / "results"
    for version in ("v3", "v4", "v5", "v6"):
        for path in sorted((root / version).glob("*.json"), key=lambda p: p.name.lower()):
            yield from json.loads(path.read_text(encoding="utf8"))["games"]


def play(game, move):
    if game.game_over() or not game.do_action(move, True):
        raise ValueError(f"Illegal archived action {move}")


def label(teacher, item):
    index, record = item
    rng = random.Random(723298 + index)
    game = teacher(7, 7)
    moves = record["Moves"]
    prefix = record["prefix"]
    if moves[:len(prefix)] != prefix:
        raise ValueError("Bad opening")
    labels = []
    for ply, move in enumerate(moves):
        if ply >= len(prefix):
            outcome = 0 if record["winner"] == "Draw" else (
                1 if record["winner"] == ("Blue", "Green")[ply % 2] else -1)
            score = game.search_analysis(8192)[1]
            # Score a few moves outside the recorded line so the model also
            # sees positions that strong players normally avoid.
            alternatives = []
            if ply + 2 < len(moves):
                legal = sorted(game.get_available_actions())
                legal.remove(move)
                for other in rng.sample(legal, min(3, len(legal))):
                    child = game.clone()
                    play(child, other)
                    if not child.game_over():
                        alternatives.append((other, child.search_analysis(4096)[1]))
            labels.append((move, outcome, score, alternatives))
        play(game, move)
    if not game.game_over() or game.game_result() != (record["winner"], tuple(record["score"])):
        raise ValueError(f"Bad result in game {index}")
    return prefix, labels


def examples(teacher, jobs, directory):
    import numpy as np

    rng = random.Random(8323)
    value, policy = [], []
    # Ordered map keeps the sampling sequence independent of worker count.
    with ThreadPoolExecutor(jobs) as pool, (directory / "policy.bin").open("xb") as out:
        for index, (prefix, labels) in enumerate(pool.map(
                lambda item: label(teacher, item), enumerate(games())), 1):
            game = Game(7, 7)
            for move in prefix:
                play(game, move)
            for move, outcome, score, alternatives in labels:
                # -1 denotes the current board. Other rows are non-terminal
                # children with the opponent to move, indexed by game action.
                children = dict(game.training_rows())
                value.append([outcome, score, *children.pop(-1)])
                for other, estimate in alternatives:
                    value.append([2, estimate, *children[other]])
                if move in children and len(children) > 1:
                    chosen = children.pop(move)
                    others = list(children.values())
                    if len(others) > 15:
                        others = rng.sample(others, 15)
                    policy.append([chosen, *others] + [[0] * 64] * (15 - len(others)))
                play(game, move)
            if len(policy) > 8192:
                np.asarray(policy, dtype=np.int16).tofile(out)
                policy.clear()
            if index % 500 == 0:
                print(index, "games", len(value), "value rows", flush=True)
        np.asarray(policy, dtype=np.int16).tofile(out)
    np.save(directory / "value.npy", np.asarray(value, dtype=np.int16))


def rust(name, model, mean, std):
    # Fold standardization into the first layer, then quantize to Q10.
    matrix = model[0].weight / std
    bias = model[0].bias - matrix @ mean
    output = model[2].weight[0]
    offset = round(model[2].bias.item() * 1024**2)

    def fixed(tensor):
        values = (tensor * 1024).round()
        if not values.isfinite().all() or values.abs().max() > 32767:
            raise ValueError("Model parameters exceed the fixed-point range")
        return values.int().tolist()

    rows = "".join(f"        {row},\n" for row in fixed(matrix.T))
    return (f"#[rustfmt::skip]\npub(super) const {name}: Network = Network::new(\n"
            f"    {fixed(bias)},\n    [\n{rows}    ],\n    {fixed(output)},\n    {offset},\n);\n")


def train(directory):
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as fn

    torch.set_num_threads(3)
    torch.manual_seed(812333)
    data = np.load(directory / "value.npy").astype("f")
    outcome, score = torch.tensor(data[:, :2]).T
    features = torch.tensor(data[:, 2:])
    mean = features.mean(0)
    std = features.std(0).clamp_min(.5)
    x = (features - mean) / std
    played = outcome != 2
    estimate = torch.sigmoid((score - 16) / 205)
    # Actual positions get equal parts teacher estimate and game result.
    target = torch.where(played, .50 * estimate + .25 * (1 + outcome), estimate)
    weight = torch.where(played, 2., torch.where(score.abs() > 20000, .55, 1.))
    groups = torch.from_numpy(np.fromfile(directory / "policy.bin", np.int16).reshape(-1, 16, 64))
    print(len(x), "value rows,", len(groups), "move groups", flush=True)

    def value(model, ix):
        return fn.binary_cross_entropy_with_logits(
            model(x[ix]).flatten(), target[ix], weight=weight[ix])

    def policy(model, ix):
        batch = groups[ix].float()
        # The search sorts ascending. The first child is the recorded choice.
        # A live token always reaches at least itself, so zero marks padding.
        logits = -model((batch - mean) / std).squeeze(2).masked_fill(batch[:, :, 0] == 0, 1e5)
        return -fn.log_softmax(logits, 1)[:, 0].mean()

    def fit(name, objective, count, batch, epochs):
        model = nn.Sequential(nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.009)
        for epoch in range(epochs):
            if epoch in (epochs * 2 // 3, epochs * 9 // 10):
                optimizer.param_groups[0]["lr"] *= .25
            for ix in torch.randperm(count).split(batch):
                loss = objective(model, ix)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            return rust(name, model, mean, std)

    source = "// Generated offline from the archived games.\nuse super::Network;\n\n"
    source += fit("VALUE", value, len(x), 2048, 36) + "\n"
    source += fit("POLICY", policy, len(groups), 512, 24)
    (directory / "weights.rs").write_text(source, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--teacher", type=Path, required=True, help=argparse.SUPPRESS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.jobs < 1 or args.out.exists():
        parser.error("choose positive --jobs and a fresh --out directory")
    args.out.mkdir(parents=True)
    examples(load_engine(args.teacher), args.jobs, args.out)
    train(args.out)
