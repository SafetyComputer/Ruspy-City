# Ruspy City

A local two-player territory game on a 7×7 board. Play a friend or challenge **Expert** and **Deep**, two search budgets for the same deterministic Rust engine, Expert v6. Iterative deepening uses the work spent on each root move to order the next search. See the [v6 self-play results and limits](arena/V6.md). [中文使用说明、棋谱和测试结果](EXPERT.md)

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

With the Rust toolchain and dependencies available, run `python run_expert.py review path/to/game.abc --nodes 250000`. Add `--output report.json` to keep the analysis. Each row shows the actual and suggested moves, followed by the engine score for the player to move and the depth reached for that move. A completed root comparison can change the move even if the iteration ends early. A flagged reply is a position to investigate with a larger budget. Selective search can miss a defence.

## Run a self-play experiment

Run from a Git checkout with a populated Cargo cache. Use a fresh output directory and a trusted local commit for the opponent. The launcher builds both revisions offline without switching branches or installing packages.

```powershell
python run_expert.py league --against 84e012e --seed 301773 --pairs 8 --nodes 20000 --verify-pairs 128 --verify-nodes 150000 --jobs 4 --out target/league-01
python arena/report.py target/league-01/verify/match.json
```

To compare multiple local builds on identical openings, run `python run_expert.py round-robin --against v3=84e012e --against v4=2abc48c --seed 1729 --pairs 24 --nodes 68000 --jobs 4 --out target/round-01`. The current checkout joins automatically. Use `--green-to-move` with `league` to generate odd-length openings.

Each opening is played with colors swapped. Only the candidate selected during screening faces the separate verification set. The engine also accepts one JSON request per line via `python run_expert.py bot --nodes 150000`. See [the league and bot protocol](arena/README.md) and [results and limitations](EXPERT.md).

## Endgame analysis

`python run_expert.py endgames --table` measures the width of real positions in the archived v3 matches. Use `python run_expert.py zugzwang --max-edges 36 --nodes 1000000 --distances --out target/proofs.json` to solve both turns on the same boards. The Python method `Game.solve_endgame(nodes, switch_turn=False, distance=False)` returns an optimal action, the outcome for the selected mover (+1, 0, −1), the node count and optional decisive plies. It returns `None` on exhaustion. See [the analysis and results](arena/V4.md).

For a bounded proof, call `game.can_force_win(9, 1_000_000, opponent=False)`. A completed search returns `(answer, nodes)`. A negative answer only rules out a win in the next nine plies. Exhaustion returns `None`. Setting `opponent=True` keeps the same player on move and checks whether the opposing side can force a win. Run `python run_expert.py audit-search arena/cases/v6-horizon.json --against 84e012e --budgets 200000 1200000 --win-in 9 --jobs 4` to check forced lines and count move changes on historical positions.

## Test and package

```powershell
cargo test --locked --release --lib
& $python -m unittest discover -s test -p "test_*.py" -v
& $python arena/search_match.py --nodes 15000 --other-nodes 4096 --openings 0 1
& $python tools/package_windows.py --out dist
```

The packaging script requires the current Rust wheel in the selected environment. It creates a portable x64 ZIP, extracts it into a temporary directory, then exercises the Windows Qt application, both Expert budgets and replay controls. The output includes a SHA-256 checksum and a `verification/` directory. Use a new `--out` directory for each build.

The desktop command line and GUI no longer expose the old training, territory, Minimax or MCTS engines. See [historical experiments](archive/README.md) for the retained research material.
