## Introduction:
An implementation of the board game besieged city with a rust backend and a pyQt GUI, supporting both PVP and PVE.

## Expert AI

See [Expert 棋力测试和运行方法](EXPERT.md) for the deterministic Rust engine,
paired matches and replay instructions. On Windows with the CPU environment
and Rust dependencies already present, run `.venv\Scripts\python.exe run_expert.py`,
then choose **Play → + → Expert**. The launcher builds offline in a separate
target directory and leaves the Python environment unchanged.

## Build:
1. Configure build settings.
If cuda is not required, replace the default setting with the following in pyproject.toml to optimize size of the binarry.
```toml
[tool.uv.sources]
torch = [
  { index = "pytorch-cpu"},
]
torchvision = [
  { index = "pytorch-cpu"},
]
```
2. Use git to download source code and enter the directory.
```bash
git clone https://github.com/SafetyComputer/Ruspy-City
cd Ruspy-City
.venv/Scripts/activate
```
3. Use uv to download necessary python packages.
```bash
uv sync
```
4. Use maturin to compile rust libraries and convert them to python.packages
```bash
maturin develop --release
```
5. Use pyinstaller to bundle the python application (Optional).
```bash
pyinstaller --onefile game.py
```
