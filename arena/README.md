# 自对弈与比赛接口

在仓库根目录运行。需要 Python、Rust 和已缓存的 Cargo 依赖，桌面构建方式见[项目说明](../README.md)。下面假设本地 Git 历史里有 Expert v3 的提交 `84e012e`。运行时只用当前 Python 环境。历史代码会在临时目录中构建，原生库会在当前进程加载，请仅使用可信的提交或文件。

## 试用 v8

在命令名前加 `--v8` 选择挑战者。例如 `python run_expert.py --v8 timed --with-v7 --against v3=84e012e --match current/v7 --seed 1003 --pairs 4 --jobs 2 --step-ms 925 --out target/v8-local`。命令中的 v3 负责生成开局。`--with-v7` 在本地构建 v7，不依赖已安装的轮子。[比赛记录与复测方法](V8.md)列出两种预算下的结果。

## Expert v7

默认桌面端和命令行棋手使用 v7。见[换色计时比赛、等节点对照与训练方法](V7.md)。原有的 `strategy` 与 `paired-eval` 研究构建继续使用 v6 作为对照。

## 中盘战略分析

[研究报告与完整命令](STRATEGY.md)包含六类图结构特征、精确标签、同深度消融、分歧复核和计时验收。用 `python run_expert.py strategy --help` 查看入口。研究功能独立构建。

[搜索减深与中断复盘](REDUCTIONS.md)记录同深度和同步时战术题、整局换先对照、限手验证与实际操作命令。

## 实际步时与局时

```powershell
python run_expert.py timed --against v3=84e012e --check-clock --pairs 32 --jobs 4 --seed 770001 --out target/timed-local
python run_expert.py replay-clock target/timed-local/match-0/match.json
python arena/report.py target/timed-local/match-0/match.json
```

`timed` 直接用单调时钟结束搜索，默认用 v3 每手 400 万节点在本机测得步时。用 `--step-ms` 和 `--game-ms` 固定每手与每方全局毫秒数。超时走法不会上盘，原始记录保留该次尝试。可用 `--match current/v3` 等参数指定对手。每个开局交换双方执色，随机前缀长短交替。详见[定标、复核、历代对照与候选筛选](CLOCK.md)。固定节点的 `league` 和 `round-robin` 仍可用于确定性复现。

## 并行筛选和循环赛

在仓库根目录执行下面的命令，v3、v4 和工作区构建的 `current` 将进行三场比赛，每场 24 组换先，共 144 局。命令不会切换分支，所有构建均离线。可重复添加 `--against 名称=提交号` 或 `--engine 名称=路径`。每次联赛请启动新的进程，让原生库与本次构建对应。

```powershell
python run_expert.py round-robin --against v3=84e012e --against v4=2abc48c --pairs 24 --nodes 68000 --jobs 4 --seed 1729 --out target/round-01
```

- 首先报名的引擎负责生成唯一一套公共开局。工作区版本自动最后参赛。默认所有组合都对打。加 `--opponents N` 只让后续候选对阵最先报名的 N 个固定对手，N 可为 1、2 或 3。
- 已有可信的原生库时，可直接运行 `python arena/round_robin.py --engine A=路径1 --engine B=路径2 --seed 1729 --out target/round-02`。此时只使用命令行指定的库。路径指向兼容当前平台及 Python 的 `.pyd` 或 `.so`。
- `result.json` 列出总分、各对手胜和负与分组排名，平分时保留报名顺序。每个 `match-NNN` 目录保存单场棋谱、节点、时间、二进制摘要和配对统计。各场共用前缀，排名只用于筛选。另选新种子用 `league` 验收。详见 [v5 实验](V5.md)。

## 用一轮实验判断改动是否值得保留

1. 固定对手，每轮只改一个因素。可先用小预算试多个候选，在测试结果中记录落选方案。
2. 先确定验收预算、开局数量和新种子，再运行比赛。示例复现 v4 的 15 万节点验收。后续调参请更换种子，已看过的开局适合用于回归检查。
3. 查看换先总分、执色表现、置信区间和实际耗时。审查败局，再用新种子复验。脚本不会自动修改引擎或替换基线。

```powershell
python run_expert.py league --against 84e012e --seed 301773 --pairs 8 --nodes 20000 --verify-pairs 128 --verify-nodes 150000 --jobs 4 --out target/league-01
python arena/report.py target/league-01/verify/match.json
```

- 用 `--baseline path/to/ruspy_city.pyd` 或 `.so` 可直接指定对手。当前代码是候选 0。重复添加 `--challenger PATH` 可让多个版本共用相同的初筛对手和开局。各版本需要兼容 Ruspy-City 的 Python 原生接口。初筛总分相同按参数顺序选最早的版本。
- 双方每手预算默认相同。`--calibrate` 另取 10 个局面，以交替顺序各测两次，取每节点耗时比的中位数，换算候选的固定节点上限。校准单次最多 8 万节点。比赛中不按时间截断。用 `--verify-candidate-nodes N` 复用已测出的上限。自定义预算时，结论只适用于该预算组合。
- `--jobs` 控制并发局数。降低并发可减少机器负载。使用新输出目录，已有结果受保护。只跑固定空盘或短前缀时，用 `python run_expert.py match --baseline PATH --nodes 4000000 --openings 0`。

## 数据与判据

- `openings.json` 在比赛前写入初筛和验收前缀。两组使用分离的随机种子，随机前缀的长度按 4、4、6、6、8、8 手循环。第 2、4、6 等偶数个开局再用固定对手每手 4,096 节点续下 4 手。排除终局、浅搜已判胜负的局面、重复局面和沿出发对角线反射后的重复局面。不能排除深搜才发现的必胜局。
- `league --green-to-move` 将随机前缀长度改为 5、5、7、7、9、9 手，浅搜续下的规则不变。绿方首先自由决策。用同一种子和对手检查开局长度的影响时，追加的随机着也改变了局面。结果不适合当作独立样本追加到原验收。
- `screen-N/` 与 `verify/` 分别保存该阶段的规则、逐对棋谱、整场 `match.json` 和 `summary.json`。双方引擎独立维护棋盘，共同校验动作与结果。`Moves` 含预置前缀，`depths`、`nodes`、`seconds` 均按蓝、绿排列，排除前缀。`selection.json` 记录候选摘要、初筛分数、入选序号及预算。复现时核对前缀、走法、深度、节点与比分。墙钟耗时和不同编译产物的文件摘要可能变化。
- `result.json` 给出胜和负、分色表现、每手均耗和得分率。每胜 1 分，每和 0.5 分。相同前缀两盘合计超过 1 分算该对胜，等于 1 分算平。按整对开局固定种子重采样 20,000 次，给出得分率的 95% 百分位区间。双侧精确符号检验排除平对，只比较胜对与负对的数量。
- `evidence_of_gain` 只针对选定版本在指定对手与预算下的一次验收。至少 30 对、区间下限超过 50%、胜对多于负对且符号检验 p 小于 0.05 时为真。所有对得分相同时区间为 `null`，改用 Hoeffding 下界。该判断依赖不同开局近似独立的假设。反复用同一验收集筛选会夸大优势。跨预算、跨对手的分数各自报告。

## 对接第三方裁判

```powershell
'{"Moves":[]}', '{"Moves":[83,7]}' | python run_expert.py bot --nodes 150000
```

启动一次后，可在标准输入每行发送一个 JSON 对象。每次传入 7×7 棋局的完整整数动作序列，编码与 `.abc` 棋谱相同。蓝方先行，动作编码为位移编号乘 4 加墙方向编号，方向按上、左、下、右依次为 0 至 3，位移表见 [action_to_pos](../src/lib.rs)。引擎独立重建每个局面，立即在标准输出返回一行 JSON。默认每手 400 万节点，命令行统一设置，单条请求无法改变。

| 返回字段 | 含义 |
| --- | --- |
| `action` | 推荐的合法动作编号 |
| `score` | 当前行棋方视角的搜索分 |
| `depth` | 所选走法完成比较的深度。从 v5 起可能尚未搜完该层其他候选 |
| `nodes` | 实际访问节点数 |
| `error` | 请求非法或已终局时仅返回此字段，仍可处理下一行 |

已打包的 Windows 命令行棋手可直接用 `Ruspy-City-Bot-v7.exe --nodes 150000`，输入输出协议相同。若需从源码生成，使用[桌面版构建环境](../README.md)里安装了当前引擎的 Python，从仓库根目录运行以下命令，输出目录请选新路径。

```powershell
& $python -m PyInstaller --console --onefile --noupx --name Ruspy-City-Bot-v7 --icon "$PWD/resources/logo/icon.ico" --workpath target/bot/build --specpath target/bot --distpath dist/bot --exclude-module torch --exclude-module PySide6 arena/bot.py
```

外部裁判负责执色、总计时、动作合法性及终局裁决。此接口可供本地比赛使用，具体赛事若另有协议，仍需按其规则对接。


## 复查搜索中的强制胜负

```powershell
python run_expert.py audit-search arena/cases/v6-horizon.json --against 84e012e --budgets 200000 1200000 4000000 --proof-nodes 1000000 --win-in 9 --jobs 4 --out target/audit-v6.json
```

输入是 JSON 二维数组，每行是一份从 7 路空盘开始、尚未终局的动作序列。可去掉 `--against` 只查当前引擎，或以 `--baseline` 加载可信的本地原生库。可用 `--out` 将每次选招和结论写入新文件。预算必须严格递增。各项计数按引擎和预算分别统计。

- `confirmed` 表示全宽搜索确认了本方所选走法能在报出的手数内取胜，或对方无论本方如何抵抗都能在该期限内取胜。允许更快取胜。`refuted` 表示无法在该期限内做到，不代表最终胜负颠倒。`unknown` 表示验证耗尽预算。`heuristic` 指没有报出强制胜负。
- `changed` 表示相对上一档预算换招的局面数。多种走法可能同样好。
- `--win-in 9` 还会独立检查 9 手内是否有必胜招。`kept` 和 `missed` 分别表示保留或错过该期限内的胜利，`unavailable` 表示不存在该机会。`unknown_position` 和 `unknown_move` 区分未能证明原局面和未能验证所选走法。每次证明都有独立的节点上限。
- [样本来源和局限](V6.md)中有完整说明。这个集合含有来自同一盘棋的相邻局面，不能用于推算比赛胜率。
