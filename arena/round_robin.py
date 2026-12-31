"""Screen trusted local Ruspy City engines on a common suite of swapped openings.

Each pairing plays two games per opening at equal node caps. By default every
engine faces every other engine once. With --opponents N, only challengers
face the first N entries. Results are descriptive screening scores, not
independent evidence of improvement. Confirm selections on unseen openings.
"""
import argparse
from contextlib import redirect_stdout
import importlib.machinery
import importlib.util
from pathlib import Path
import re
import sys


def _helpers(first):
    # The shared scripts import ruspy_city at module scope. The CLI can run
    # with just the supplied binaries, including in a Python without a wheel.
    if "ruspy_city" not in sys.modules:
        spec = importlib.util.spec_from_file_location("ruspy_city", first.resolve())
        if not spec or not isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
            raise ValueError(f"cannot load native module on this platform: {first}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules["ruspy_city"] = module
    if __package__:
        from . import search_match, selfplay
    else:
        import search_match
        import selfplay
    return search_match, selfplay


def _entrants(specs):
    entries = []
    names = set()
    for spec in specs:
        name, separator, filename = spec.partition("=")
        name = name.strip()
        if not name or not name.isprintable() or not separator or not filename:
            raise ValueError("expected --engine NAME=PATH")
        if name.casefold() in names:
            raise ValueError(f"duplicate engine name: {name}")
        names.add(name.casefold())
        path = Path(filename).resolve()
        if path.suffix.lower() not in (".pyd", ".so") or not path.is_file():
            raise ValueError(f"expected a local .pyd or .so for {name}")
        entries.append((name, path))
    return entries


def _standings(names, records):
    rows = []
    for name in names:
        vs = records[name]
        wdl = {result: sum(r["wdl"][result] for r in vs.values()) for result in "WDL"}
        points = wdl["W"] + wdl["D"] / 2
        games = sum(wdl.values())
        rows.append({"name": name, "games": games, "wdl": wdl, "points": points,
                     "score_rate": points / games, "vs": vs})
    # No timing tie-break. Equal points retain registration order.
    return sorted(rows, key=lambda row: -row["points"])


def tournament(specs, *, seed, nodes, pairs, jobs, out, opponents=0, commits=None):
    """Run one tournament in a fresh directory and return the result.json data.

    Loaded native modules live for the lifetime of this process. Start a
    new process for each tournament, especially when rebuilding in place.
    """
    if len(specs) < 2 or opponents not in (0, 1, 2, 3) or opponents >= len(specs):
        raise ValueError("supply at most three fixed opponents and at least one challenger")
    if nodes < 1024 or min(pairs, jobs) < 1:
        raise ValueError("require nodes >= 1024 and positive pairs and jobs")
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"choose a fresh output directory: {out}")
    entries = _entrants(specs)
    names = [name for name, _ in entries]
    commits = commits or {}
    if commits.keys() - set(names):
        raise ValueError("unknown engine in revision metadata")
    if any(not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", rev) for rev in commits.values()):
        raise ValueError("expected full Git commit IDs")
    search_match, selfplay = _helpers(entries[0][1])
    hashes = {name: selfplay.fingerprint(path) for name, path in entries}
    if len(set(hashes.values())) != len(names):
        raise ValueError("duplicate engine binary")
    # Do not initialize the bootstrap extension twice under different aliases.
    native = getattr(selfplay.ruspy_city, "ruspy_city", selfplay.ruspy_city)
    loaded = Path(native.__file__)
    engines = {}
    for i, (name, path) in enumerate(entries):
        engines[name] = (native.Game if loaded.is_file() and path.samefile(loaded)
                         else search_match.load_engine(path, f"league_{i}"))

    # The first engine generates one fixed suite before any match starts.
    opening_seed = f"{seed}/round-robin"
    prefixes = selfplay.generate(engines[names[0]], opening_seed, pairs, set())
    schedule = [(names[i], names[j]) for i in range(opponents or 1, len(names))
                for j in range(opponents or i)]
    config = {"seed": seed, "opening_seed": opening_seed, "opening_engine": names[0],
              "nodes": nodes, "pairs": pairs, "jobs": jobs, "opponents": opponents,
              "engines": names, "sha256": hashes, "commits": commits}
    out.mkdir(parents=True)
    selfplay.write_new(out / "settings.json", config)
    selfplay.write_new(out / "openings.json", prefixes)
    records = {name: {} for name in names}
    for number, (candidate, baseline) in enumerate(schedule, 1):
        # Never use engine labels as paths or import aliases.
        folder = out / f"match-{number:03}"
        settings = dict(seed=seed, opening_seed=opening_seed, opening_engine=names[0],
                        opening_sha256=hashes[names[0]], openings=list(range(pairs)),
                        stage="round-robin", jobs=jobs, nodes=nodes, other_nodes=nodes,
                        opponent="baseline", candidate=candidate, baseline=baseline,
                        candidate_sha256=hashes[candidate], baseline_sha256=hashes[baseline])
        for key, name in (("candidate", candidate), ("baseline", baseline)):
            if name in commits:
                settings[f"{key}_commit"] = commits[name]
        print(f"[{number}/{len(schedule)}] {candidate} vs {baseline}", file=sys.stderr, flush=True)
        with redirect_stdout(sys.stderr):
            report = selfplay.run_match(engines[candidate], engines[baseline], prefixes,
                                        settings, folder, jobs)
        for name, rival, side in ((candidate, baseline, "candidate"), (baseline, candidate, "baseline")):
            stats = report[side]
            records[name][rival] = {"wdl": stats["wdl"], "points": stats["points"],
                                    "score_rate": stats["score_rate"], "match": folder.name}

    # Fixed opponents have a different schedule. Keep their totals separate.
    result = {"settings": config, "matches": len(schedule), "games": len(schedule) * pairs * 2,
              "standings": _standings(names[opponents:], records),
              "fixed_opponents": _standings(names[:opponents], records)}
    selfplay.write_new(out / "result.json", result)
    return result


def print_table(result):
    def wdl(stats):
        return "/".join(str(stats["wdl"][r]) for r in "WDL")

    width = max(6, max(map(len, result["settings"]["engines"])))
    for title, key in (("Standings", "standings"), ("Fixed opponents", "fixed_opponents")):
        if not result[key]:
            continue
        print(f"{title} ({result['settings']['nodes']} nodes per move)")
        print(f"{'Engine':<{width}}  Games       W/D/L   Points    Score  Opponent W/D/L")
        for row in result[key]:
            details = ", ".join(f"{name} {wdl(r)}" for name, r in row["vs"].items())
            print(f"{row['name']:<{width}}  {row['games']:>5}  {wdl(row):>10}  "
                  f"{row['points']:>7.1f}  {row['score_rate']:>7.2%}  {details}")


def add_match_options(parser):
    parser.add_argument("--nodes", type=int, default=25_000)
    parser.add_argument("--pairs", type=int, default=20, help="swapped openings per matchup")
    parser.add_argument("--jobs", type=int, default=1, help="concurrent games per matchup")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--opponents", type=int, choices=(1, 2, 3), help="first N engines are fixed opponents")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--engine", action="append", required=True, metavar="NAME=PATH",
                        help="trusted local .pyd or .so, repeat for each engine, first generates openings")
    parser.add_argument("--engine-commit", action="append", default=[], help=argparse.SUPPRESS)
    add_match_options(parser)
    args = parser.parse_args()
    try:
        commits = dict(spec.split("=", 1) for spec in args.engine_commit)
        if len(commits) != len(args.engine_commit):
            raise ValueError("duplicate engine in revision metadata")
        result = tournament(args.engine, seed=args.seed, nodes=args.nodes, pairs=args.pairs,
                            jobs=args.jobs, out=args.out, opponents=args.opponents or 0,
                            commits=commits)
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))
    print_table(result)


if __name__ == "__main__":
    main()
