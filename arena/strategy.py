"""Offline 7x7 strategy experiments. Use run_expert.py strategy SUBCOMMAND."""
import argparse
import json
from pathlib import Path

if __package__:
    from . import (position_dataset, rescue_audit, strategy_cases, strategy_diagnosis,
                   strategy_match, strategy_stats, tactical_audit, turning_points)
else:
    import position_dataset
    import rescue_audit
    import tactical_audit
    import strategy_cases
    import strategy_diagnosis
    import strategy_match
    import strategy_stats
    import turning_points


def positive(word):
    n = int(word)
    if n <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    for task, doc in [
        ("dataset", "Extract features from the versioned archives"),
        ("compare", "Compare held-out prediction errors from dataset JSONL"),
        ("label", "Solve W/D/L and bounded tasks independently"),
        ("diagnose", "Run the fixed-depth factorial audit on label JSONL"),
        ("summarize", "Summarize diagnosis JSONL"),
        ("points", "Audit first divergences and same-player drops in a timed match"),
        ("recheck", "Replay score drops and independently verify interrupted loss claims"),
        ("trace", "Record the root windows and work at one selected position"),
        ("tactics", "Label short wins and positions defensible for ten plies"),
        ("reductions", "Compare reductions on identical tactical positions"),
        ("defences", "Prove loss deadlines for every legal move at delayed replacements"),
        ("outcomes", "Check game outcomes of tactical misses from reductions --clock"),
        ("follow-up", "Increase the proof horizon after a verified escape"),
        ("rescue", "Compare the interrupted-move policy with archived v6 decisions"),
        ("match", "Screen policies or confirm the winner against v6 and v3"),
    ]:
        p = sub.add_parser(task, help=doc)
        if task in ("defences", "outcomes", "follow-up", "reductions", "compare", "diagnose", "summarize", "points", "recheck", "trace"):
            p.add_argument("input", type=Path)
        if task in ("defences", "outcomes", "tactics", "reductions", "rescue", "dataset", "label", "diagnose", "points", "recheck", "match"):
            p.add_argument("--jobs", type=positive, default=2)
        if task == "recheck":
            p.add_argument("--match", type=Path, required=True)
        if task in ("points", "recheck", "trace"):
            p.add_argument("--nodes", type=positive, default=500000)
        if task in ("defences", "outcomes", "follow-up"):
            p.add_argument("--nodes", type=positive, default=12_000_000)
        if task == "follow-up":
            p.add_argument("--late", action="store_true", help="verify the delayed fallback instead")
        if task == "reductions":
            p.add_argument("--clock", action="store_true", help="sample attacks and defences at 925ms")
            p.add_argument("--count", type=positive, default=120, help="positions per task under --clock")
        if task == "trace":
            p.add_argument("--index", required=True, type=int, help="zero-based JSONL row or JSON array index")
            p.add_argument("--policy", default="base",
                           choices=["base", "no-tail", "no-reduction", "pressure", "shield", "risk",
                                    "sparse", "bound", "contact", "contour", "escape", "late-escape"])
            p.add_argument("--depth", type=int, default=0, help="0 for normal iterative budget mode")
            p.add_argument("--clock-table", action="store_true", help="use the timed 4M-sized table")
            p.add_argument("--full", action="store_true", help="full width at a specified fixed depth")
        if task == "match":
            p.add_argument("--reference", type=Path, help="trusted timed v3 library, launcher defaults to commit 84e012e")
            p.add_argument("--seed", type=int, required=True)
            p.add_argument("--pairs", type=positive, required=True)
            p.add_argument("--reductions", action="store_true", help="screen selective reductions")
            p.add_argument("--control", action="store_true", help="play the unmodified base against v3")
            p.add_argument("--screen", type=Path, help="completed screening directory for confirmation")
        p.add_argument("--out", type=Path, required=True, help="new file, or new directory for match")
    a = parser.parse_args()
    if a.out.exists():
        parser.error("Output already exists")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.task == "tactics":
        return tactical_audit.write_rows(tactical_audit.sample(), tactical_audit.prove, a.out, a.jobs)
    if a.task == "reductions":
        if a.clock:
            return tactical_audit.matched(a.input, a.out, a.jobs, a.count)
        return tactical_audit.run(a.input, a.out, a.jobs, 9, 500_000)
    if a.task in ("follow-up", "outcomes", "defences"):
        if a.nodes < 1024:
            parser.error("Use a proof budget of at least 1024 nodes")
        if a.task == "defences":
            return rescue_audit.defence_map(a.input, a.out, a.jobs, a.nodes)
        if a.task == "outcomes":
            return tactical_audit.outcomes(a.input, a.out, a.jobs, a.nodes)
        return rescue_audit.extend(a.input, a.out, a.nodes, late=a.late)
    if a.task == "rescue":
        return rescue_audit.run(a.out, a.jobs)
    if a.task == "dataset":
        return position_dataset.build(a.out, a.jobs)
    if a.task == "compare":
        return strategy_stats.run(a.input, a.out)
    if a.task == "label":
        return strategy_cases.label(a.out, a.jobs)
    if a.task == "diagnose":
        print(json.dumps(strategy_diagnosis.run(a.input, a.out, a.jobs), indent=2))
        return
    if a.task == "recheck":
        return turning_points.recheck(a.input, a.match, a.out, a.jobs, a.nodes)
    if a.task == "points":
        return turning_points.mine(a.input, a.out, a.jobs, a.nodes)
    if a.task == "match":
        if a.control and a.screen:
            parser.error("--control replays seeds directly and does not use --screen")
        if a.reference is None:
            parser.error("Use run_expert.py strategy match or pass --reference")
        return strategy_match.match(a.reference, a.seed, a.pairs, a.jobs, a.out,
                                    a.screen, reductions=a.reductions, control=a.control)
    if a.task == "summarize":
        with a.input.open(encoding="utf-8") as f:
            result = strategy_diagnosis.summary(list(map(json.loads, f)))
    else:
        if a.policy in ("escape", "late-escape") and (a.depth or not a.clock_table):
            parser.error("Use --clock-table and --depth 0 for the interrupted-search audit")
        if a.index < 0 or a.nodes < 1024 or not 0 <= a.depth <= 84 or (a.full and not a.depth):
            parser.error("Use a non-negative index, at least 1024 nodes and depth 1..84 for --full")
        with a.input.open(encoding="utf-8") as f:
            if a.input.suffix == ".jsonl":
                row = next((json.loads(s) for i, s in enumerate(f) if i == a.index), None)
            else:
                data = json.load(f)
                row = data[a.index] if isinstance(data, list) and a.index < len(data) else None
        if row is None:
            parser.error("Index not found")
        if isinstance(row, dict):
            row = row.get("case", row)["moves"]
        result = turning_points.trace(row, a.depth, a.nodes, a.full, a.policy, a.clock_table)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
