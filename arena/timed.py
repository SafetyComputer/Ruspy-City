"""Paired wall-clock matches. One fixed reference generates all positions."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import argparse
import json
from pathlib import Path

if __package__:
    from . import search_match, selfplay, time_control as tc
    from .report import summarize
else:
    import search_match
    import selfplay
    import time_control as tc
    from report import summarize


def suite(reference, seed, pairs):
    seen = set()
    even = selfplay.generate(reference, f"{seed}/blue", (pairs + 1) // 2, seen)
    odd = selfplay.generate(reference, f"{seed}/green", pairs // 2, seen, green_to_move=True)
    return [p for pair in zip(even, odd) for p in pair] + even[len(odd):]


def tournament(players, matches, prefixes, clock, jobs, out, metadata, *, calibration=None):
    out.mkdir(parents=True)
    if calibration:
        selfplay.write_new(out / "calibration.json", calibration)
    selfplay.write_new(out / "openings.json", prefixes)
    games = [[] for _ in matches]
    settings = []
    for i, (a, b) in enumerate(matches):
        spec = dict(metadata, clock=asdict(clock), jobs=jobs, candidate=a, baseline=b,
                    opponent="baseline", openings=list(range(len(prefixes))))
        settings.append(spec)
        folder = out / f"match-{i}"
        folder.mkdir()
        selfplay.write_new(folder / "settings.json", spec)

    def one(task):
        j, i, side = task
        a, b = matches[i]
        r = tc.play(players[a], players[b], prefixes[j], j, side, clock)
        tc.check_times(r, clock)
        return r

    tasks = [(j, (k + j) % len(matches), side) for j in range(len(prefixes))
             for k in range(len(matches)) for side in (0, 1)]
    with ThreadPoolExecutor(jobs) as pool:
        results = pool.map(one, tasks)
        for j, i, _ in tasks[::2]:
            pair = [next(results), next(results)]
            games[i].extend(pair)
            selfplay.write_new(out / f"match-{i}" / f"pair-{j:04}.json", pair)
            print(j + 1, *matches[i], "".join(r["result"] for r in pair),
                  sum("timeout" in r for r in pair), flush=True)
    reports = []
    for i, records in enumerate(games):
        report = summarize(records, settings[i])
        report["timeouts"] = sum("timeout" in g for g in records)
        reports.append(report)
        selfplay.write_new(out / f"match-{i}" / "match.json", dict(settings=settings[i], games=records))
    selfplay.write_new(out / "results.json", reports)
    return reports


def main():
    import ruspy_city

    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="With run_expert.py timed, repeat --against NAME=REV to build historical players "
               "from trusted local Git commits, e.g. --against v3=84e012e. "
               "Add --with-v7 to register the frozen v7 player as v7.")
    parser.add_argument("--engine", action="append", default=[], metavar="NAME=PATH",
                        help="trusted timed extension, or use run_expert.py timed --against NAME=REV")
    parser.add_argument("--paired-eval", action="store_true",
                        help="run_expert.py builds current with the paired evaluation trial")
    parser.add_argument("--commit", action="append", default=[], help=argparse.SUPPRESS)
    parser.add_argument("--reference", default="v3", help="opening generator and clock reference")
    parser.add_argument("--match", action="append", default=[], metavar="PLAYER/OPPONENT")
    parser.add_argument("--step-ms", type=int, help="omit to measure reference 4M searches")
    parser.add_argument("--game-ms", type=int, help="per side, default 20 times the step cap")
    parser.add_argument("--guard-ms", type=int, default=30, help="minimum scheduling reserve")
    parser.add_argument("--check-clock", action="store_true",
                        help="measure 4M and replay the same positions against the wall clock")
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or min(args.jobs, args.pairs) < 1:
        parser.error("choose a fresh directory and positive jobs and pairs")
    native = getattr(ruspy_city, "ruspy_city", ruspy_city)
    paths = {"current": Path(native.__file__)}
    players = {"current": ruspy_city.Game}
    for i, spec in enumerate(args.engine):
        name, _, path = spec.partition("=")
        if not name or name in players or "/" in name or not path:
            parser.error("choose a unique engine NAME=PATH")
        paths[name] = Path(path)
        players[name] = search_match.load_engine(paths[name], f"timed_{i}")
        if not hasattr(players[name], "search_timed"):
            parser.error(f"{name} lacks a native clock, use --against with a supported revision")
    matches = [tuple(pair.split("/")) for pair in args.match] or [("current", args.reference)]
    if args.reference not in players or any(
            len(pair) != 2 or any(v not in players for v in pair) for pair in matches):
        parser.error("register --reference and each --match player using --against or --engine")
    reference = players[args.reference]
    calibration = None
    if args.step_ms is None or args.check_clock:
        calibration = tc.calibrate(reference, args.jobs)
        if args.step_ms is None:
            args.step_ms = calibration["step_ms"]
    game_ms = args.game_ms if args.game_ms is not None else 20 * args.step_ms
    try:
        clock = tc.Clock(args.step_ms, game_ms, args.guard_ms)
    except ValueError as exc:
        parser.error(str(exc))
    if args.check_clock:
        calibration["backtest"] = tc.backtest(reference, calibration, clock)
        print({k: v for k, v in calibration["backtest"].items() if k != "samples"}, flush=True)
    metadata = dict(seed=args.seed, reference=args.reference, paired_eval=args.paired_eval,
                    commits=dict(x.split("=", 1) for x in args.commit),
                    sha256={name: selfplay.fingerprint(p) for name, p in paths.items()})
    print(asdict(clock), flush=True)
    prefixes = suite(reference, args.seed, args.pairs)
    reports = tournament(players, matches, prefixes, clock, args.jobs, args.out, metadata,
                         calibration=calibration)
    for pair, report in zip(matches, reports):
        print(*pair, report["candidate"]["wdl"], report["candidate"]["score_rate"],
              "timeouts", report["timeouts"])


if __name__ == "__main__":
    main()
