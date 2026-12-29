# Ruspy City

A local two-player territory game on a 7×7 board. Play a friend or challenge **Expert** and **Deep**, two search budgets for the same deterministic Rust engine, Expert v2. [中文使用说明、棋谱和测试结果](EXPERT.md)

## Play on Windows

Extract the full portable ZIP and launch `Ruspy-City/Ruspy-City.exe`. Keep the adjacent `_internal` folder. The portable app includes Python, Qt and the native engine. It needs no model files or GPU.

Choose **Play → + → Friend** for two people or **Play → + → Expert** for either color. Blue moves first. Click near an edge of an available square to move and build a wall. Every Expert and Deep move is saved to `games/autosave/` in the working directory. Rewinding and playing a new move keeps the previous line intact. **Save** writes a separate `.abc` file in `games/`. **Import** also opens older recordings. Appearance changes go to `config/expert.json` and leave the previous `config/config.json` intact.

## Build from source

Use Python 3.13, uv, Cargo and a native linker. On Windows use the MSVC Rust toolchain. Create a fresh environment for the desktop build. No existing environment needs to be removed or synchronized.

```powershell
uv venv --python 3.13 .venv-desktop
$python = ".\.venv-desktop\Scripts\python.exe"
uv export --locked --group build --no-emit-project -o .venv-desktop/requirements.txt
uv pip install --python $python --require-hashes -r .venv-desktop/requirements.txt
.\.venv-desktop\Scripts\maturin.exe build --release --locked -i $python -o .venv-desktop/wheels
$wheel = (Get-ChildItem .venv-desktop/wheels/*.whl).FullName
uv pip install --python $python --no-deps $wheel
& $python game.py
```

The only direct application dependencies are PySide6 and PySide6-Fluent-Widgets. Maturin and PyInstaller are build tools. If the Qt dependencies and Cargo cache are already available, `python run_expert.py` can build and load a local extension offline without installing a wheel.

## Review a game

With the Rust toolchain and dependencies available, run `python run_expert.py review path/to/game.abc --nodes 250000`. Add `--output report.json` to keep the analysis. Each row shows the actual and suggested moves, followed by the engine score for the player to move and the completed search depth. A flagged reply is a position to investigate with a larger budget. Selective search can miss a defence.

The paired arena can compare a trusted baseline extension with the current build. See [the benchmark protocol](EXPERT.md) for build commands, opening seeds, results and limitations.

## Test and package

```powershell
cargo test --locked --release --lib
& $python -m unittest discover -s test -p "test_*.py" -v
& $python arena/search_match.py --nodes 15000 --other-nodes 4096 --openings 0 1
& $python tools/package_windows.py --out dist
```

The packaging script requires the current Rust wheel in the selected environment. It creates a portable x64 ZIP, extracts it into a temporary directory, then exercises the Windows Qt application, both Expert budgets and replay controls. The output includes a SHA-256 checksum and a `verification/` directory. Use a new `--out` directory for each build.

The desktop command line and GUI no longer expose the old training, territory, Minimax or MCTS engines. See [historical experiments](archive/README.md) for the retained research material.
