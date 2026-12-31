"""Freeze a release wheel and verify a clean extraction using Windows Qt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
NAME = "Ruspy-City"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.maxsize < 2**32:
        parser.error("build this package on 64-bit Windows")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    from ruspy_city import ENGINE_VERSION
    if ENGINE_VERSION not in ("expert-v7", "expert-v8"):
        parser.error("install the v7 or v8 release wheel before packaging")
    bundle = f"{NAME}-Expert-{ENGINE_VERSION.split('-')[-1]}-windows-x64"
    archive = out / (bundle + ".zip")
    report_dir = out / "verification"
    for path in [archive, out / NAME, report_dir, out / (bundle + ".sha256")]:
        if path.exists():
            parser.error(f"{path} exists. Use a fresh --out directory.")

    # PyInstaller resolves DLLs using PATH. A global Anaconda installation
    # can otherwise inject an older icuuc.dll ahead of the Windows Qt runtime.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("PYTHON", "QT_", "VIRTUAL_ENV", "CONDA"))}
    windows = Path(os.environ["SystemRoot"])
    system_path = os.pathsep.join(map(str, [windows / "System32", windows]))
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + system_path
    env["PYTHONNOUSERSITE"] = "1"

    with TemporaryDirectory() as folder:
        subprocess.run([
            sys.executable, "-m", "PyInstaller", "--onedir", "--windowed", "--noupx",
            "--name", NAME, "--icon", str(ROOT / "resources/logo/icon.ico"),
            "--workpath", folder, "--specpath", folder, "--distpath", str(out),
            "--exclude-module", "torch", "--exclude-module", "torchvision",
            "--exclude-module", "matplotlib", "--exclude-module", "numpy",
            "--exclude-module", "PySide6.QtWebEngineCore",
            "--exclude-module", "PySide6.QtWebEngineWidgets",
            str(ROOT / "game.py"),
        ], cwd=ROOT, env=env, check=True)
        shutil.make_archive(str(archive.with_suffix("")), "zip", out, NAME)
        # Test exactly what a user gets when they unzip the portable build.
        unpacked = Path(folder) / "unpacked"
        shutil.unpack_archive(archive, unpacked)
        exe = unpacked / NAME / (NAME + ".exe")
        env["PATH"] = system_path
        env["QT_QPA_PLATFORM"] = "windows"
        subprocess.run([str(exe), "--smoke-test", str(report_dir)], cwd=exe.parent,
                       env=env, check=True, timeout=240)
        report = json.loads((report_dir / "report.json").read_text(encoding="utf-8"))
        if (not report["ok"] or not report["frozen"] or report["platform"] != "windows"
                or report.get("engine") != ENGINE_VERSION):
            raise RuntimeError(report)

    with archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    archive.with_suffix(".sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    print(archive, digest)


if __name__ == "__main__":
    main()
