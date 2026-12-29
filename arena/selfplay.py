"""Screen deterministic challengers and confirm a single winner on unseen pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import log, sqrt
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import ruspy_city

if __package__:
    from .report import summarize
    from .search_match import load_engine, play_game
else:
    from report import summarize
    from search_match import load_engine, play_game


def fingerprint(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def position_key(game):
    """Identify a position even after reflection along the start diagonal."""
    planes = game.get_state_planes()
    normal = bytes(v for plane in planes for row in plane for v in row)
    reflected = bytes(v for i in (0, 1, 3, 2, 4) for row in zip(*planes[i]) for v in row)
    return min(normal, reflected)


def generate(reference, seed, count, seen, *, green_to_move=False):
    """Build a fixed suite without consulting any challenger.

    Alternate random prefixes and prefixes finished by shallow self-play.
    Reject trivially decided positions, including immediate wins. With
    green_to_move add one random ply before any reference continuation.
    """
    result = []
    for index in range(count):
        rng = random.Random(f"ruspy/1/{seed}/{index}")
        for _ in range(200):
            game = reference(7, 7)
            moves = []
            random_plies = 4 + 2 * ((index // 2) % 3) + int(green_to_move)
            for ply in range(random_plies + 4 * (index % 2)):
                if ply < random_plies:
                    action = rng.choice(sorted(game.get_available_actions()))
                else:
                    action = game.search_best_move(4096)
                if not game.do_action(action, True):
                    raise ValueError("Illegal opening action")
                if game.game_over():
                    break
                moves.append(action)
            if game.game_over():
                continue
            key = position_key(game)
            if key in seen or abs(game.search_analysis(4096)[1]) >= 29_916:
                continue
            seen.add(key)
            result.append(tuple(moves))
            break
        else:
            raise ValueError("Could not construct a distinct opening")
    return result


def calibration(candidate, baseline, suite, nodes):
    """Estimate an equal-cost node cap. Wall time never interrupts a move."""
    budget = min(nodes, 80_000)
    ratios = []
    for index, prefix in enumerate(suite):
        engines = [candidate(7, 7), baseline(7, 7)]
        for game in engines:
            for action in prefix:
                if not game.do_action(action, True):
                    raise ValueError("Illegal calibration move")
        times = [0.0, 0.0]
        for side in (index % 2, 1 - index % 2, 1 - index % 2, index % 2):
            start = perf_counter()
            _, _, _, visited = engines[side].search_analysis(budget)
            times[side] += (perf_counter() - start) / visited
        ratios.append(times[1] / times[0])
    return max(1024, round(nodes * median(ratios))), ratios


def write_new(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def run_match(candidate, baseline, prefixes, settings, folder, jobs):
    """Keep each completed pair, even if a later game fails."""
    folder.mkdir()
    write_new(folder / "settings.json", settings)
    games = []

    def play(task):
        index, color = task
        return play_game(candidate, baseline, prefixes[index], index, color,
                         settings["nodes"], settings["other_nodes"])

    tasks = [(i, color) for i in range(len(prefixes)) for color in (0, 1)]
    with ThreadPoolExecutor(jobs) as pool:
        records = pool.map(play, tasks)
        for i in range(len(prefixes)):
            pair = [next(records), next(records)]
            write_new(folder / f"pair-{i:04}.json", pair)
            games.extend(pair)
            print(folder.name, i + 1, "/", len(prefixes),
                  "".join(r["result"] for r in pair), flush=True)
    report = summarize(games, settings)
    write_new(folder / "match.json", {"settings": settings, "games": games})
    write_new(folder / "summary.json", report)
    return report


def evidence_of_gain(report):
    """Judge only a single preselected challenger at the stated budgets."""
    n = report["pairs"]
    interval = report["candidate_score_ci95"]
    if interval:
        lower = interval[0]
    else:
        # A constant sample has no bootstrap spread. Bound the mean of
        # independent [0, 1] pair scores by Hoeffding's inequality instead.
        lower = report["candidate"]["score_rate"] - sqrt(log(40) / (2 * n))
    pairs = report["pair_wdl"]
    return (n >= 30 and lower > 0.5 and pairs["W"] > pairs["L"]
            and report["paired_sign_p_two_sided"] < 0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--baseline", type=Path, required=True, help="trusted .pyd or .so")
    parser.add_argument("--baseline-commit", help=argparse.SUPPRESS)
    parser.add_argument("--challenger", type=Path, action="append", default=[],
                        help="additional trusted builds to screen alongside the current engine")
    parser.add_argument("--pairs", type=int, default=20, help="opening pairs per screening match")
    parser.add_argument("--nodes", type=int, default=25_000, help="screening budget per player")
    parser.add_argument("--verify-pairs", type=int, default=60)
    parser.add_argument("--verify-nodes", type=int, default=150_000)
    parser.add_argument("--verify-candidate-nodes", type=int,
                        help="replay a previous calibration with a fixed cap")
    parser.add_argument("--calibrate", action="store_true", help="estimate equal CPU cost in verification")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--green-to-move", action="store_true",
                        help="add one random ply so Green makes the first free decision")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True, help="new experiment directory")
    args = parser.parse_args()
    if min(args.jobs, args.pairs, args.verify_pairs) < 1:
        parser.error("jobs and pair counts must be positive")
    if min(args.nodes, args.verify_nodes) < 1024 or (
        args.verify_candidate_nodes is not None and args.verify_candidate_nodes < 1024
    ):
        parser.error("each budget must allow at least 1024 nodes")
    if args.calibrate and args.verify_candidate_nodes is not None:
        parser.error("choose either calibration or an explicit cap")
    if args.out.exists():
        parser.error("use a new experiment directory")

    baseline = load_engine(args.baseline)
    native = getattr(ruspy_city, "ruspy_city", ruspy_city)
    engines = [(ruspy_city.Game, Path(native.__file__))]
    for i, path in enumerate(args.challenger):
        engines.append((load_engine(path, f"candidate_{i}"), path))
    keys = [fingerprint(path) for _, path in engines]
    if len(set(keys)) != len(keys):
        parser.error("duplicate challenger binaries")

    # Commit to all prefixes before screening. Calibration and verification
    # are disjoint even if a replay uses an explicit candidate budget.
    seen = set()

    def suite(stage, count):
        return generate(baseline, f"{args.seed}/{stage}", count, seen,
                        green_to_move=args.green_to_move)

    screen = suite("screen", args.pairs)
    verify = suite("verify", args.verify_pairs)
    args.out.mkdir(parents=True)
    write_new(args.out / "openings.json", {"screen": screen, "verify": verify})
    common = {"seed": args.seed, "jobs": args.jobs, "opponent": "baseline",
              "baseline_sha256": fingerprint(args.baseline)}

    if args.green_to_move:
        common["green_to_move"] = True
    if args.baseline_commit:
        common["baseline_commit"] = args.baseline_commit

    def match(index, stage, suite, cap, base_cap):
        settings = dict(common, stage=stage, candidate=index, candidate_sha256=keys[index],
                        nodes=cap, other_nodes=base_cap, openings=list(range(len(suite))))
        return run_match(engines[index][0], baseline, suite, settings,
                         args.out / stage, args.jobs)

    screens = [match(i, f"screen-{i}", screen, args.nodes, args.nodes)
               for i in range(len(engines))]
    # No timing-based tie break. Prefer the current engine on an exact tie.
    best = max(range(len(screens)), key=lambda i: screens[i]["candidate"]["points"])
    selected = {"selected": best, "candidate_hashes": keys,
                "screen_scores": [s["candidate"]["score_rate"] for s in screens]}
    cap = args.verify_candidate_nodes or args.verify_nodes
    if args.calibrate:
        probes = suite("calibrate", 10)
        cap, ratios = calibration(engines[best][0], baseline, probes, args.verify_nodes)
        selected.update(calibration_prefixes=probes, calibration_ratios=ratios)
    selected["verification_nodes"] = cap
    write_new(args.out / "selection.json", selected)
    report = match(best, "verify", verify, cap, args.verify_nodes)
    base_time = report["baseline"]["seconds_per_move"]
    ratio = report["candidate"]["seconds_per_move"] / base_time if base_time else None
    mode = "calibrated" if args.calibrate else "equal_nodes" if cap == args.verify_nodes else "custom"
    verdict = dict(selected, evidence_of_gain=evidence_of_gain(report), verification=report,
                   budget_mode=mode, baseline_nodes=args.verify_nodes, seconds_per_move_ratio=ratio)
    write_new(args.out / "result.json", verdict)
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
