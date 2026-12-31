"""Build the local Rust engine and run the desktop app, matches, reviews or tests.

Uses the active Python environment as-is. No package installation or sync.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent


def resolve_commit(revision):
    """Pin a local revision before running any builds, including in partial clones."""
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "--end-of-options", revision + "^{commit}"],
        text=True, cwd=ROOT, stdout=subprocess.PIPE, env=dict(os.environ, GIT_NO_LAZY_FETCH="1"),
    )
    if result.returncode:
        raise ValueError(f"unknown local revision: {revision}")
    return result.stdout.strip()


def historical_engine(commit, directory, env, cargo, flags, library, extension, *, timed=False):
    """Build a resolved commit in its own source tree and Cargo cache."""
    dest = Path(directory) / commit
    dest.mkdir()
    archive = dest / "engine.zip"
    subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), commit,
                    "--", "Cargo.toml", "Cargo.lock", "src"], cwd=ROOT, check=True,
                   env=dict(env, GIT_NO_LAZY_FETCH="1"))
    with zipfile.ZipFile(archive) as file:
        file.extractall(dest)
    if timed:
        from arena.clock_native import instrument
        instrument(dest)
    build = ROOT / "target" / ("timed" if timed else "league") / commit
    subprocess.run([cargo, "build", *flags, "--target-dir", str(build)],
                   cwd=dest, env=env, check=True)
    shutil.copyfile(build / "release" / library, dest / extension)
    return dest / extension


def round_robin_args(argv):
    """Keep the registration order, with the working copy as the final challenger."""
    from arena.round_robin import add_match_options

    parser = argparse.ArgumentParser(
        prog="run_expert.py round-robin", allow_abbrev=False,
        description="Register trusted engines in order. The first generates openings. "
                    "The local build joins last as current.",
    )
    for option, value in (("against", "REV"), ("engine", "PATH")):
        parser.add_argument(f"--{option}", metavar=f"NAME={value}", action="append",
                            dest="entries", type=lambda s, kind=option: (kind, s))
    parser.add_argument("--with-v7", action="append_const", const=("local", "v7=v7"),
                        dest="entries", help="register the frozen v7 player here as v7")
    add_match_options(parser)
    args = parser.parse_args(argv)
    if not args.entries or (args.opponents or 0) > len(args.entries):
        parser.error("register at least one opponent with --against or --engine")
    if args.out.exists():
        parser.error("choose a fresh output directory")
    if args.nodes < 1024 or min(args.pairs, args.jobs) < 1:
        parser.error("require nodes >= 1024 and positive pairs and jobs")
    names = {"current"}
    entries = []
    commits = set()
    for kind, spec in args.entries:
        name, _, value = spec.partition("=")
        name = name.strip()
        if not name or not name.isprintable() or not value:
            parser.error(f"expected --{kind} NAME=VALUE")
        if name.casefold() in names:
            parser.error(f"duplicate or reserved name: {name}")
        names.add(name.casefold())
        if kind == "against":
            try:
                value = resolve_commit(value)
            except ValueError as error:
                parser.error(str(error))
            if value in commits:
                parser.error(f"duplicate revision: {spec}")
            commits.add(value)
        elif kind == "engine":
            path = Path(value).resolve()
            if path.suffix.lower() not in (".pyd", ".so") or not path.is_file():
                parser.error(f"expected a local .pyd or .so for {name}")
            value = str(path)
        entries.append((kind, name, value))
    args.entries = entries
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arena = {"train-v7": "train_v7", "train-v8": "train_v8", "strategy": "strategy",
             "match": "search_match", "review": "review_game", "bot": "bot",
             "replay-clock": "replay_clock", "league": "selfplay", "audit-search": "audit_search", "endgames": "endgames",
             "zugzwang": "zugzwang", "check-endgames": "check_endgames"}
    parser.add_argument("--v8", action="store_true", help="use the v8 challenger instead of Expert v7")
    parser.add_argument("mode", nargs="?", choices=["play", "test", "test-strategy", "round-robin", "timed", *arena], default="play")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="arguments for the selected arena tool")
    args = parser.parse_args()
    if args.mode in ("play", "test", "test-strategy") and args.args:
        parser.error(f"{args.mode} takes no additional arguments")
    research = args.mode in ("strategy", "test-strategy")
    if args.v8 and (research or args.mode in ("train-v7", "train-v8")):
        parser.error("research and training commands select their own reference engine")
    if args.mode == "test-strategy":
        args.mode = "test"
    if args.mode == "timed":
        outer = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        outer.add_argument("--against", action="append", default=[])
        outer.add_argument("--paired-eval", action="store_true")
        outer.add_argument("--with-v7", action="store_true")
        known, rest = outer.parse_known_args(args.args)
        if args.v8 and known.paired_eval:
            parser.error("the paired-eval control uses the v6 reference")
        if known.with_v7 and not (args.v8 or known.paired_eval):
            parser.error("current is already v7, use --v8 before timed to compare")
        historical = {}
        for spec in known.against:
            label, _, rev = spec.partition("=")
            if not label or not rev or label == "current" or label in historical:
                parser.error("use distinct --against NAME=REV entries")
            try:
                historical[label] = resolve_commit(rev)
            except ValueError as error:
                parser.error(str(error))
        if len(set(historical.values())) != len(historical):
            parser.error("duplicate clock revision")
    if args.mode == "round-robin":
        tournament = round_robin_args(args.args)
        if not args.v8 and any(kind == "local" for kind, _, _ in tournament.entries):
            parser.error("current is already v7, use --v8 before round-robin to compare")

    env = os.environ.copy()
    if not shutil.which("cargo") and sys.platform == "win32":
        # A standalone Rust toolchain can be present without rustup on PATH.
        tools = Path.home() / ".rustup" / "toolchains"
        candidates = list(tools.glob("*/bin/cargo.exe"))
        if len(candidates) == 1:
            env["PATH"] = str(candidates[0].parent) + os.pathsep + env["PATH"]
    cargo = shutil.which("cargo", path=env["PATH"])
    if not cargo:
        parser.error("Cargo is required. Add the Rust toolchain to PATH.")

    build_name = "strategy" if research else "expert"
    if args.v8:
        build_name = "expert-v8"
    if args.mode in ("train-v7", "train-v8"):
        build_name = "training"
    target = ROOT / "target" / build_name
    env["CARGO_TARGET_DIR"] = str(target)
    env["PYO3_PYTHON"] = sys.executable
    env.setdefault("RUSTFLAGS", "-C target-cpu=native")
    flags = ["--release", "--locked", "--offline", "--lib"]
    options = ["--features", "paired-eval"] if args.mode == "timed" and known.paired_eval else []
    if research:
        options = ["--features", "strategy"]
    if args.v8:
        options = ["--features", "v8"]
    if args.mode in ("train-v7", "train-v8"):
        options = ["--features", "training"]
    subprocess.run([cargo, "build", *flags, *options], cwd=ROOT, env=env, check=True)
    if args.mode == "test":
        subprocess.run([cargo, "test", *flags, *options, "--", "--nocapture"],
                       cwd=ROOT, env=env, check=True)

    # Keep Python's extension loader away from any older installed wheel.
    # A per-process copy also lets a second match build while a GUI is open.
    library, extension = {
        "win32": ("ruspy_city.dll", "ruspy_city.pyd"),
        "darwin": ("libruspy_city.dylib", "ruspy_city.so"),
    }.get(sys.platform, ("libruspy_city.so", "ruspy_city.so"))
    with TemporaryDirectory() as directory:
        shutil.copyfile(target / "release" / library, Path(directory) / extension)

        def local_v7():
            build = ROOT / "target" / "expert"
            subprocess.run([cargo, "build", *flags, "--target-dir", str(build)],
                           cwd=ROOT, env=env, check=True)
            dest = Path(directory) / "v7" / extension
            dest.parent.mkdir()
            shutil.copyfile(build / "release" / library, dest)
            return dest

        env["PYTHONPATH"] = os.pathsep.join([directory, str(ROOT)])
        command = [sys.executable, "-B"]
        if args.mode in ("league", "audit-search"):
            outer = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
            outer.add_argument("--against", help="trusted local Git revision")
            known, rest = outer.parse_known_args(args.args)
            if "--help" in rest or "-h" in rest:
                print("Use --against REV instead of --baseline PATH to build a trusted Git revision.", flush=True)
            if known.against and any(arg.split("=", 1)[0] in ("--baseline", "--baseline-commit")
                                     for arg in rest):
                parser.error("choose one of --against or --baseline")
            if known.against and "--help" not in rest and "-h" not in rest:
                try:
                    commit = resolve_commit(known.against)
                except ValueError as error:
                    parser.error(str(error))
                path = historical_engine(commit, directory, env, cargo, flags, library, extension)
                rest.extend(["--baseline", str(path), "--baseline-commit", commit])
            args.args = rest
        if (args.mode == "strategy" and args.args[:1] == ["match"]
                and not any(x.split("=", 1)[0] in ("-h", "--help", "--reference") for x in args.args)):
            path = historical_engine(resolve_commit("84e012e"), directory, env, cargo, flags,
                                     library, extension, timed=True)
            args.args.extend(["--reference", str(path)])
        if args.mode == "train-v7" and not {"--help", "-h"}.intersection(args.args):
            path = historical_engine(resolve_commit("26605fe"), directory, env, cargo, flags,
                                     library, extension)
            args.args.extend(["--teacher", str(path)])
        if args.mode in arena:
            command.extend([str(ROOT / "arena" / (arena[args.mode] + ".py")), *args.args])
        elif args.mode == "timed":
            if known.paired_eval:
                rest.append("--paired-eval")
            command.extend([str(ROOT / "arena/timed.py"), *rest])
            if known.with_v7 and not {"--help", "-h"}.intersection(rest):
                command.extend(["--engine", f"v7={local_v7()}"])
            for name, commit in historical.items():
                path = historical_engine(commit, directory, env, cargo, flags, library, extension,
                                         timed=True)
                command.extend(["--engine", f"{name}={path}", "--commit", f"{name}={commit}"])
        elif args.mode == "round-robin":
            command.extend([str(ROOT / "arena" / "round_robin.py"),
                            "--nodes", str(tournament.nodes), "--pairs", str(tournament.pairs),
                            "--jobs", str(tournament.jobs), "--seed", str(tournament.seed),
                            "--out", str(tournament.out.resolve())])
            if tournament.opponents:
                command.extend(["--opponents", str(tournament.opponents)])
            for kind, name, value in tournament.entries:
                path = value
                if kind == "against":
                    path = historical_engine(value, directory, env, cargo, flags, library, extension)
                    command.extend(["--engine-commit", f"{name}={value}"])
                elif kind == "local":
                    path = local_v7()
                command.extend(["--engine", f"{name}={path}"])
            command.extend(["--engine", f"current={Path(directory) / extension}"])
        elif args.mode == "test":
            env["QT_QPA_PLATFORM"] = "offscreen"
            command.extend(["-m", "unittest", "discover", "-s", str(ROOT / "test"),
                            "-p", "test_*.py", "-v"])
        else:
            command.append(str(ROOT / "game.py"))
        # Keep the test window's settings out of the user's config directory.
        cwd = directory if args.mode == "test" else ROOT
        return subprocess.call(command, cwd=cwd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
