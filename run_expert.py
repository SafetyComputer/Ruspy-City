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


def historical_engine(revision, directory, env, cargo, flags, library, extension):
    """Build a trusted local revision without switching branches or installing it."""
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"],
        text=True, cwd=ROOT,
    ).strip()
    dest = Path(directory) / "opponent"
    archive = Path(directory) / "engine.zip"
    subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), commit,
                    "--", "Cargo.toml", "Cargo.lock", "src"], cwd=ROOT, check=True)
    with zipfile.ZipFile(archive) as file:
        file.extractall(dest)
    build = ROOT / "target" / "league" / commit
    subprocess.run([cargo, "build", *flags, "--target-dir", str(build)],
                   cwd=dest, env=env, check=True)
    shutil.copyfile(build / "release" / library, dest / extension)
    return dest / extension, commit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arena = {"match": "search_match", "review": "review_game", "bot": "bot",
             "endgames": "endgames", "zugzwang": "zugzwang", "check-endgames": "check_endgames"}
    parser.add_argument("mode", nargs="?", choices=["play", "test", "league", *arena], default="play")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="arguments for the selected arena tool")
    args = parser.parse_args()
    if args.mode in ("play", "test") and args.args:
        parser.error(f"{args.mode} takes no additional arguments")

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

    target = ROOT / "target" / "expert"
    env["CARGO_TARGET_DIR"] = str(target)
    env["PYO3_PYTHON"] = sys.executable
    env.setdefault("RUSTFLAGS", "-C target-cpu=native")
    flags = ["--release", "--locked", "--offline", "--lib"]
    subprocess.run([cargo, "build", *flags], cwd=ROOT, env=env, check=True)
    if args.mode == "test":
        subprocess.run([cargo, "test", *flags, "--", "--nocapture"],
                       cwd=ROOT, env=env, check=True)

    # Keep Python's extension loader away from any older installed wheel.
    # A per-process copy also lets a second match build while a GUI is open.
    library, extension = {
        "win32": ("ruspy_city.dll", "ruspy_city.pyd"),
        "darwin": ("libruspy_city.dylib", "ruspy_city.so"),
    }.get(sys.platform, ("libruspy_city.so", "ruspy_city.so"))
    with TemporaryDirectory() as directory:
        shutil.copyfile(target / "release" / library, Path(directory) / extension)
        env["PYTHONPATH"] = os.pathsep.join([directory, str(ROOT)])
        command = [sys.executable, "-B"]
        if args.mode in arena:
            command.extend([str(ROOT / "arena" / (arena[args.mode] + ".py")), *args.args])
        elif args.mode == "league":
            outer = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
            outer.add_argument("--against", help="trusted local Git revision")
            known, rest = outer.parse_known_args(args.args)
            if "--help" in rest or "-h" in rest:
                print("Use --against REV instead of --baseline PATH to build a trusted Git revision.", flush=True)
            if known.against and any(arg.split("=", 1)[0] in ("--baseline", "--baseline-commit")
                                     for arg in rest):
                parser.error("choose one of --against or --baseline")
            if known.against and "--help" not in rest and "-h" not in rest:
                path, commit = historical_engine(known.against, directory, env, cargo,
                                                 flags, library, extension)
                rest.extend(["--baseline", str(path), "--baseline-commit", commit])
            command.extend([str(ROOT / "arena" / "selfplay.py"), *rest])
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
