"""Build the local Rust engine and run the desktop app, matches, reviews or tests.

Uses the active Python environment as-is. No package installation or sync.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=["play", "match", "review", "test"], default="play")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="match or game review options")
    args = parser.parse_args()
    if args.mode not in ("match", "review") and args.args:
        parser.error("extra arguments are only supported for match and review")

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
        if args.mode == "match":
            command.extend([str(ROOT / "arena" / "search_match.py"), *args.args])
        elif args.mode == "review":
            command.extend([str(ROOT / "arena" / "review_game.py"), *args.args])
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
