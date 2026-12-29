# Expert 确定性棋手

## Expert v5 搜索实验

v5 在根节点给前六种非终局走法完整深度，调整了后续候选的减深幅度，保留预算耗尽前已完成的同深度比较。叶节点评价和浅层走法排序采用不同的权重。保留 v4 的精确终局求解接口。未使用神经网络、随机选招或开局应手表。

7 路每手 15 万节点，两个对手各 128 组换色，v5 对 v3 得分率 48.4%，对 v4 得分率 51.0%。默认 400 万节点各 32 组，对 v3、v4 分别为 54.7% 和 46.1%。这轮没有确认稳定领先，继续保留旧基准。详见 [v5 实验、局限和复现](arena/V5.md)、[原始棋谱](arena/results/v5) 和[循环赛用法](arena/README.md)。

## Expert v4 残局求解与自对弈

v4 是实验版本，默认预算对 v3 的 32 组换先赛为 32 胜 10 和 22 负，得分率 57.8%。15 万节点下合计 240 组得分率 51.25%，总体优势尚未得到确认。当前版本支持直接证明残局胜负、计算最短胜与最长抵抗手数、切换行棋方检验被迫让步。桌面端仍提供 400 万和 1,600 万两个节点档位。详见 [v4 研究记录、局限和复测方法](arena/V4.md) 与 [7 路原始比赛棋谱](arena/results/v4)。

## Expert v3 自对弈结果

新版本以 v2（`9993efe`）为本轮基线。保留初代（`56d23cc`）检验跨版本效果。两版对手分别冻结，双方同机同编译选项，每个开局交换执色。每胜得一分，每和得半分。**表中得分率均为 v3 视角，各行分开解读。**

| 对手 | 每手节点上限（v3 / 对手） | 换先组数 | 胜 / 和 / 负 | 得分率 | 得分率 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v2 | 15 万 / 15 万 | [80](arena/results/v3/holdout-150k.json) | 116 / 10 / 34 | 75.6% | 68.8%–82.2% |
| v2 | 206,856 / 200,000 | [64](arena/results/v3/calibrated-200k.json) | 83 / 17 / 28 | 71.5% | 64.1%–78.5% |
| v2 | 400 万 / 400 万 | [32](arena/results/v3/holdout-4m.json) | 42 / 7 / 15 | 71.1% | 60.2%–81.3% |
| v2 | 400 万 / 400 万（空盘） | [1](arena/results/v3/start-4m.json) | 1 / 0 / 1 | 50.0% | 样本不足 |
| 初代 | 15 万 / 15 万 | [48](arena/results/v3/v1-150k.json) | 72 / 6 / 18 | 78.1% | 70.3%–85.4% |

- **默认档。** 在 32 组开局中，v3 执蓝 24 胜 4 和 4 负，执绿 18 胜 3 和 11 负。换先总分领先 19 组、相同 9 组、落后 4 组。第一批 20 组为 26 胜 3 和 11 负，第二批 12 组为 16 胜 4 和 4 负。两批种子不同，第二批在第一批进行中启动，期间没有调整引擎。两批单独都少于联赛建议的 30 组。合计胜率 65.6%，整对开局重采样的得分率区间见表，忽略平对的双侧符号检验 p 约为 0.0026。区间是本组开局上的描述性估计。
- **耗时。** 校准组在 10 个其他局面上估计每节点用时后固定预算。实测每手平均用时 v3 为 93.4 毫秒、v2 为 98.9 毫秒。默认档等节点对照为 1.29 秒和 1.43 秒。并行对弈、编译和系统调度会干扰计时，这些数值不保证单独运行的时延。
- **弱点。** 默认空盘的两局都是蓝方获胜。v3 执蓝 7 比 5 胜，执绿 22 比 26 负。取执绿败局前 25 手，400 万节点完成 13 层，建议动作 99，分数 −315。1,600 万节点完成 15 层，改选 96，返回 −29,988。在第 24 手，深搜已建议与实战不同的动作 80。选择性搜索可能漏掉防守，尚无穷举证明确认败因。
- **适用范围。** 内部对手有相同的搜索框架。随机开局和浅搜续弈无法代表所有比赛局面。v3 尚未与真人或独立开发的引擎比赛，无法据此估算人类等级分。初代的真人反馈只属于初代。

### 本轮算法取舍

原有距离、三步活动范围与回合先到估值会低估地形的差别。面积相同的四格，排成一列时切断中间一条边就能分开，排成通路完整的 2×2 方块时还有绕行路线。v3 在叶节点评估和走法排序中加入双方严格先到领地内的独立回路数之差，每个回路 90 分。只用位图计算内部横、纵边数和格数。连通性检查在找到对手时提前返回，跳过孤立墙组，无可切断通路的叶节点省去生成动作。

筛选数据与表中验收数据分离。试过 12 个搜索调整，其中一个浅层剪枝方案在第二轮 48,000 节点下为 42 胜 4 和 42 负。另从 5,376 个已有自对弈局面拟合线性排序权重，混合排序在 65,000 节点下为 56 胜 7 和 41 负。随后比较回路权重、随局面变化的权重及混合排序。固定 90 分在 66,000 节点下对 v2 取得 77 胜 9 和 18 负，在 105,000 节点下对混合方案为 35 胜 7 和 22 负，对动态权重方案为 28 胜 11 和 25 负。后两项差距不足以认定全局最优。最终选择只增加一个固定权重的版本。没有训练神经网络，也没有在发布版本中引入拟合模型。

### 复测与下一轮

详见[联赛命令、统计方法与 JSON 行协议](arena/README.md)。`--against` 指定可信本地提交。历史复测请固定 v3 源码，真实选型需另选未使用的种子。生成开局使用冻结的对手，生成后只在开局之间并行。以下命令使用新的输出目录。

```powershell
python run_expert.py league --against 9993efe --seed 88123 --pairs 12 --nodes 20000 --verify-pairs 80 --verify-nodes 150000 --jobs 5 --out target/verify-150k
python run_expert.py league --against 9993efe --seed 33173 --pairs 8 --nodes 25000 --verify-pairs 64 --verify-nodes 200000 --verify-candidate-nodes 206856 --jobs 4 --out target/verify-cost
python run_expert.py league --against 9993efe --seed 913863 --pairs 6 --nodes 25000 --verify-pairs 20 --verify-nodes 4000000 --jobs 6 --out target/verify-4m-a
python run_expert.py league --against 9993efe --seed 648021 --pairs 4 --nodes 25000 --verify-pairs 12 --verify-nodes 4000000 --jobs 4 --out target/verify-4m-b
python run_expert.py league --against 56d23cc --seed 772513 --pairs 5 --nodes 15000 --verify-pairs 48 --verify-nodes 150000 --jobs 3 --out target/verify-v1
python arena/report.py arena/results/v3/holdout-4m.json
```

默认档合并记录的编号 0 至 19 属于第一批，20 至 31 属于第二批。校准组复测使用原测得的上限，重新校准时把 `--verify-candidate-nodes 206856` 换为 `--calibrate`。不同二进制的文件摘要可能不同。每手动作、搜索节点、完成深度和终局比分可以核对。

## Expert v2 对照测试

初代基线为 `56d23cc`。使用者反馈该版与真人下了 10 局，获胜 7 局。原始棋谱已遗失，另 3 局的结果、交手人数、双方执色和搜索档位均未核实。这组反馈只用来确定开发起点，v2 尚未参加这项真人测试。

下表从 v2 视角统计。双方在同一台机器上按相同编译选项构建，每手给定相同的最大节点数。每个前缀交换两种引擎的执色各下一局，包含预置走法的原始记录可逐手复核。得分率按胜 1 分、和 0.5 分计算。

| 每手节点上限 | 开局来源 | 胜 | 和 | 负 | 得分率 |
| --- | --- | ---: | ---: | ---: | ---: |
| 15 万 | [60 组留出开局](arena/results/v2/holdout-150k.json) | 73 | 11 | 36 | 65.4% |
| 400 万 | [8 组固定开局](arena/results/v2/fixed-4m.json) | 9 | 3 | 4 | 65.6% |
| 400 万 | [16 组补充开局](arena/results/v2/holdout-4m.json) | 16 | 6 | 10 | 59.4% |
| 1,600 万 | [空盘换先](arena/results/v2/start-16m.json) | 1 | 1 | 0 | 75.0% |

**默认 400 万节点共 25 胜、9 和、14 负，胜率 52.1%，得分率 61.5%。** 执蓝 13 胜 5 和 6 负，执绿 12 胜 4 和 8 负。按每组开局的两局总分，24 组中有 12 组领先、7 组平分、5 组落后。每方前十次搜索的平均完成深度约为 12.36 和 10.00 层。选择性缩减会让实际分支深度不同，深度本身不代表棋力。

- **空盘有弱点。** 默认档 v2 执蓝以 12 比 14 负，执绿 5 比 5 和。Deep 档执蓝 24 比 8 胜、执绿 24 比 24 和，仅两局，不能据此估算长期胜率。两组比赛都同时调整双方预算。
- **复盘实例。** 取默认档空盘执蓝败局的前 33 手，用 v2 分析绿方第 34 手。400 万节点完成 18 层，建议 d6U，估值 +400。1,600 万节点完成 20 层，改选实战的 c6U，返回 +29,981。低预算复盘更晚才标记出危险，不能据此判定最后被标记的一手就是败因。
- **样本有相关性。** 400 万节点补充批的编号 4 和固定编号 7 前缀重复，只计固定批。24 个不同前缀共生成 46 条不同走法序列。空盘执蓝与固定编号 3 执蓝走成同一局，补充编号 9 两方换先都能第一手取胜。保留整组结果，避免只删除一方的胜局。并发与系统调度会影响计时，比赛按节点对齐，没有强制等时。
- **筛选与复验分开。** 初筛尝试过相邻深度估值平均、不同的三步领地权重、历史排序和缩减幅度。相邻层平均在 6 万节点的 60 局中是 27 胜 6 和 27 负。选定版本在 7 万与 30 万节点的筛选局中分别取得 63 胜 7 和 34 负、40 胜 3 和 17 负。表中的留出局使用其他前缀，未用于挑选参数。
- **杀棋和误差。** 从 146 盘旧棋谱各取终局前 5 至 10 手的局面，共 876 题。每手 3 万节点，v2 在其中 69 题给出初代未找到的胜负分，初代也有 5 题领先。这个统计只比较搜索返回值。[七手战术回归](test/test_expert.py)另用原棋规验证初代开发对照第 104 局的胜法，逐层枚举守方的每一种应对。不能把其余局面的搜索分数都视为独立证明。

### 本地复盘与复测

真人对局结束后，在仓库根目录选择一份自动棋谱进行复盘。下面假定已按 [README](README.md) 准备好 Python、Rust 与离线构建缓存。

```powershell
$python = ".\.venv-desktop\Scripts\python.exe"
$game = Get-ChildItem .\games\autosave\*.abc | Sort-Object LastWriteTime -Descending | Select-Object -First 1
& $python run_expert.py review $game.FullName --nodes 250000 --output target/review.json
```

便携版请把 `$game.FullName` 换成实际棋谱路径。报告列出实战、建议、当前行棋方视角的分数与完成深度。`Check reply` 表示走完这手后，搜索开始看到对方的强制胜法。它可能早就存在，应加深复查后再判断哪手出了问题。分数不能直接换算为胜率。

以下是复现 v2 历史结果的命令，在提交 `9993efe` 的独立工作副本中运行。命令用旧提交构建独立的基线扩展，不安装或覆盖当前环境中的扩展。请在 Windows PowerShell 使用一个新的目录，仅加载自己信任的原生库。

```powershell
$work = New-Item -ItemType Directory -Path "target/compare-v2"
git archive --format zip -o "$work/base.zip" 56d23cc -- Cargo.toml Cargo.lock src
Expand-Archive -LiteralPath "$work/base.zip" -DestinationPath "$work/base"
$env:PYO3_PYTHON = (Resolve-Path $python).Path
$env:RUSTFLAGS = "-C target-cpu=native"
cargo build --offline --locked --release --lib --manifest-path "$work/base/Cargo.toml" --target-dir "$work/build"
Copy-Item "$work/build/release/ruspy_city.dll" "$work/baseline.pyd"
$old = "$work/baseline.pyd"
& $python run_expert.py match --baseline $old --nodes 150000 --seed 73319 --openings (1..60) --jobs 4 --output "$work/holdout.json"
& $python run_expert.py match --baseline $old --nodes 4000000 --openings (0..7) --jobs 4 --output "$work/fixed.json"
& $python run_expert.py match --baseline $old --nodes 4000000 --seed 851104 --openings (1..3 + 5..17) --jobs 4 --output "$work/extra.json"
& $python run_expert.py match --baseline $old --nodes 16000000 --openings 0 --jobs 2 --output "$work/deep.json"
```

`--baseline` 默认使双方预算相等。使用 `--seed` 时仅对开局的 2、4、6 手前缀做固定种子的抽取，编号 0 始终为空盘，搜索本身不采样。两个原生库分别验证走法与终局计分。对比复现结果时可核对 `Moves`、`depths`、`nodes` 和 `score`。不同机器的计时和编译后二进制文件摘要可能不同。

## 初代 Expert 历史实战记录

以下为精简前保存的 7×7 换先对局，按表中左方统计。没有高水平真人参赛，也没有用真人棋谱校准等级分。**这些结果只能说明本批机器对手上的表现。**

| 待测方 | 对手 | 胜 | 和 | 负 | 棋谱 |
| --- | --- | ---: | ---: | ---: | --- |
| Expert，400 万节点 | 原版 Minimax | 12 | 0 | 0 | [6 个开局](arena/results/legacy.json) |
| Expert，400 万节点 | TerritoryMCTS，1,000 次 | 4 | 0 | 0 | [2 个开局](arena/results/mcts1000.json) |
| Expert，400 万节点 | TerritoryMCTS，10,000 次 | 4 | 0 | 0 | [2 个开局](arena/results/mcts10000.json) |
| Expert，400 万节点 | 同引擎，25 万节点 | 8 | 1 | 3 | [6 个开局](arena/results/short.json) |
| Deep，1,600 万节点 | Expert，400 万节点 | 2 | 1 | 1 | [2 个开局](arena/results/deep.json) |
| 最终版，20 万节点 | 开发初版，20 万节点 | 74 | 7 | 29 | [55 个开局](arena/results/prototype.json) |

标准开局对原版 Minimax，Expert 执蓝先手 42 比 1，执绿后手 38 比 11。编号 2 的两局都只赢一格。可以在 **Play → Import** 导入[先手样例](arena/results/Expert-Blue-vs-Minimax.abc)。双方隔断后，无人区不计分，双方得分之和可能小于 49。

### 如何解读

- 对手来自原项目 `4d74fb5`。仓库没有附带神经网络权重，也没有为所有机器人排定强弱。测试选了桌面版的 Rust Minimax 和无模型 TerritoryMCTS，后者按默认探索常数 4 初始化。没有修改其搜索或选招逻辑。
- 原版 Minimax 在前 6 手最多搜 4 层，之后最多搜 6 层。每轮加深前检查 3 秒限制，单轮搜索可以远超 3 秒，同分随机选招。重跑可能改变对局。新引擎以固定节点数决策，双方没有强制等时。多局并发、同时进行其他测试，耗时只作参考。对 Minimax 的 12 局中，Expert 平均每手约 2.31 秒，完成深度中位数 10，Minimax 平均约 13.56 秒。
- Deep 与 Expert 互打时平均每手分别约 7.18 秒和 1.85 秒。Deep 执绿两胜，执蓝一和一负。仅凭 4 局不能确定更大预算能稳定提升棋力。日常对弈可先用普通档，愿意等待时再使用 Deep。
- 初版采用较简单的距离领地和活动空间评估，对原版 Minimax 的首批 4 局为 3 胜 1 负。之后比较过不同领地权重、历史排序和更激进的缩减，最终保留分级距离评估、较保守的缩减和小残局全宽搜索。20 万节点的对照单独使用 55 个不同的两手前缀，按固定种子生成，编号独立。该行是开发实验，保留完整走法供核验，初版没有作为产品模式发布。
- 棋规差分测试在 128 盘中检查了 2,809 个局面、114,950 个动作，含 3,176 次切出无人区，149 个有一步胜法的局面均找到胜着。另用原版棋规独立穷举了 128 个 3×3 残局和 128 个 7×7 小残局，所选走法的胜和负与穷举一致。后者只取当前连通区域剩 5～7 条边、没有一步胜法的局面。这不代表已解出 7×7 全局。
- [战术回归题](test/test_expert.py)中绿方有 37 种动作。只有动作 66 能避开蓝方立即获胜，蓝方之后的 22 种应对都会使绿方当场或下一手获胜。测试用原版规则逐个分支检查。

## 开始对局

Windows 便携包请完整解压，保留 `_internal` 文件夹，双击 `Ruspy-City/Ruspy-City.exe`。无需安装 Python、PyTorch 或 CUDA。

开发环境已有界面依赖和 Cargo 缓存时，可在仓库根目录用下面的命令启动。新环境的构建流程见 [README](README.md)。

```powershell
.\.venv\Scripts\python.exe run_expert.py
```

新版首页标有 **Expert v5**。每手自动更新工作目录下的 `games/autosave/*.abc`，记录引擎版本、执色、预算和终局比分。回放不会改写文件，悔棋后另走一手会开始新的棋谱。`Prefix Length` 之前的走法来自原局，统计真人对局时应避免把变化图和未完局算进去。**Save** 单独保存一份。

打开 **Play → + → Expert**。选 **Play as Blue** 执蓝先手，选 **Play as Green** 执绿后手。普通档每手最多访问 400 万个搜索节点，**Deep** 档为 1,600 万。搜索在后台线程运行，复杂局面的等待时间可能较长。旧机器人、Minimax、MCTS 和神经网络入口已经停用，历史棋谱仍可导入。

启动器使用现有 Python 环境、Rust 工具链和本机 Cargo 缓存。它执行离线 release 构建，产物在 `target/expert`，仅给子进程加载临时复制的扩展。首次构建较慢。没有安装或同步 Python 包的步骤。构建后也可沿用项目原有的打包流程，但旧版 Python 扩展需要重新编译才能使用新接口。

## 初代精简时的验证和同版本对弈命令

初代精简后曾用当时的扩展复跑 6 个开局的 12 局对照，结果为 8 胜 1 和 3 负。除预置前缀外，469 手动作、完成深度和终局比分均与原始记录一致。测试另逐手核验 146 盘历史记录的合法性和结局。旧对手的结果是历史数据，不会在新版里重新调用旧引擎。

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python run_expert.py test
& $python run_expert.py match --nodes 4000000 --other-nodes 250000 --openings 6 7 8 9 10 11 --jobs 3 --output target/short.json
& $python run_expert.py match --nodes 16000000 --other-nodes 4000000 --openings 0 2 --jobs 2 --output target/deep.json
```

只想快速确认运行时，可以用低预算试两局。用 **Import** 打开生成的单局 `.abc`，再点 **Next** 或 **Last** 回放。重复运行时请换一个新目录存放棋谱。

```powershell
& $python run_expert.py match --nodes 15000 --other-nodes 4096 --save-games target/quick-games
```

输出路径和棋谱目录使用新路径，以免覆盖旧记录。不指定 `--seed` 时，每个编号指定一个固定的开局。0 从空棋盘开始，其他编号先按 [OPENINGS](arena/search_match.py) 走两手。每个开局对弈两次，交换双方引擎。每手由原版 `Game.do_action(action, True)` 验证，原版 `game_over()` 和 `game_result()` 裁决。输出 W/D/L 依次是待测方的胜、和、负。JSON 中 `score`、`seconds`、`depths` 均按蓝、绿顺序排列，`Moves` 包含预置开局，耗时和搜索深度不含预置手。并发只发生在不同对局之间。减少 `--jobs` 可以降低机器负载。

## 搜索原理

- 7×7 棋盘按每行 8 位编码。两个位图分别保存可通行的右边和下边，位运算同时扩展整层可达格。走子时对方棋子挡路，判终局时只考虑墙。
- 把墙看作棋盘顶点间的线段。若一条新墙的两个端点已通过墙或外框连通，它会关闭格子通路图中的一条桥。引擎逐一验证这些候选，计算两枚棋子各自所在连通分量。只圈出无人区时棋局继续。在搜索深度上限，叶节点取静态估值与可立即切割结果的较优值。如果唯一邻格是对手，则直接计算唯一终局。否则至少存在一手不分胜负的走法，静态估值本身足以截断时可以省去切割检查。
- 静态评估同时扩展两方距离。先到格子的优势按领先 1 步、2 步、至少 3 步分别计 11、21、35 分，另按 1、2、3 步范围内的活动空间差加权。v2 还把距离折算为回合数，每三步结算一次首次可达的格子。先一回合可达的格子差每格 20 分，同回合首次可达的格子给先行动的一方加 12 分。v3 进一步计算双方严格先到的连通区域内的独立回路数。每个区域包含本方所在格。回路数等于区域内可通行的相邻格对数减格数加一，双方每差一个回路计 90 分。手工估值不能解释为胜率。有关距离领地和通道的设计背景可参阅 [Tron 竞赛复盘](https://www.a1k0n.net/2010/03/04/google-ai-postmortem.html)。
- 迭代加深配合 Alpha-Beta、[主变搜索](https://www.chessprogramming.org/Principal_Variation_Search)、置换表与杀手走法。置换表核对完整盘面，存储精确值或上下界。排序靠后的着法先少搜 2 或 4 层，若提高当前下界则恢复深度复查。这样保持搜索层数的奇偶性。同一置换表槽位优先保留较深的结果。v2 在剩余深度为 2 至 6 层的内部节点，还会在已有非杀棋分数、搜索足够多的候选后，跳过静态排名靠后的部分着法。根节点不做这种跳过。根局面双方所在区域剩余可封边不超过 12 条时，整次搜索关闭缩减和跳过。
- 固定节点数，固定同分顺序，每次新建置换表。预算耗尽时返回上一轮完整搜索的答案。没有随机模拟、模型权重或神经网络训练。选择性搜索可能低估排序靠后的妙手，预算也可能在残局完全求解前用完。

## Python 接口

在加载了新版 Rust 扩展的 Python 中可直接分析局面。

```python
from ruspy_city import Game

game = Game(7, 7)
action, score, depth, visited = game.search_analysis(4_000_000)
assert action == game.search_best_move(4_000_000)
assert game.do_action(action, True)
```

评估分以当前行棋方为正。终局胜负分的绝对值是 30,000 减去搜索中距根的手数。深度是所选走法完成比较的深度，v5 可能尚未搜完该层全部候选。实际分支可能更短或因检查立即胜负多看一手。节点数统计进入搜索函数的次数，不含排序时的静态评估。最小预算为 1,024，终局调用会抛出 `ValueError`。
