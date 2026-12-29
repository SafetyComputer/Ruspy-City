# Expert 确定性棋手

## 实战记录

以下为本机 7×7 换先对局，按表中左方统计。没有高水平真人参赛，也没有用真人棋谱校准等级分。**这些结果只能说明本批机器对手上的表现。**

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

在仓库根目录的 PowerShell 中运行以下命令。

```powershell
.\.venv\Scripts\python.exe run_expert.py
```

打开 **Play → + → Expert**。选 **Play as Blue** 执蓝先手，选 **Play as Green** 执绿后手。普通档每手最多访问 400 万个搜索节点，**Deep** 档为 1,600 万。搜索在后台线程运行，复杂局面的等待时间可能较长。桌面版原有的 Minimax 和 MCTS 仍可单独选择。

启动器使用现有 Python 环境、Rust 工具链和本机 Cargo 缓存。它执行离线 release 构建，产物在 `target/expert`，仅给子进程加载临时复制的扩展。首次构建较慢。没有安装或同步 Python 包的步骤。构建后也可沿用项目原有的打包流程，但旧版 Python 扩展需要重新编译才能使用新接口。

## 复现测试

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python run_expert.py test
& $python run_expert.py match --opponent minimax --openings 0 1 2 3 4 5 --jobs 6 --output target/minimax.json
& $python run_expert.py match --opponent mcts --iters 1000 --openings 0 1 --jobs 1 --output target/mcts1000.json
& $python run_expert.py match --opponent mcts --iters 10000 --openings 0 1 --jobs 2 --output target/mcts10000.json
& $python run_expert.py match --opponent search --nodes 4000000 --other-nodes 250000 --openings 6 7 8 9 10 11 --jobs 3 --output target/short.json
& $python run_expert.py match --opponent search --nodes 16000000 --other-nodes 4000000 --openings 0 2 --jobs 2 --output target/deep.json
```

只想快速确认运行时，可以用低预算试两局。用 **Import** 打开生成的单局 `.abc`，再点 **Next** 或 **Last** 回放。重复运行时请换一个新目录存放棋谱。

```powershell
& $python run_expert.py match --opponent search --nodes 15000 --other-nodes 4096 --save-games target/quick-games
```

每个编号指定一个固定的开局。0 从空棋盘开始，其他编号先按 [OPENINGS](arena/search_match.py) 走两手。每个开局对弈两次，交换双方引擎。每手由原版 `Game.do_action(action, True)` 验证，原版 `game_over()` 和 `game_result()` 裁决。输出 W/D/L 依次是待测方的胜、和、负。JSON 中 `score`、`seconds`、`depths` 均按蓝、绿顺序排列，`Moves` 包含预置开局，耗时和搜索深度不含预置手。并发只发生在不同对局之间。减少 `--jobs` 可以降低机器负载。

## 搜索原理

- 7×7 棋盘按每行 8 位编码。两个位图分别保存可通行的右边和下边，位运算同时扩展整层可达格。走子时对方棋子挡路，判终局时只考虑墙。
- 把墙看作棋盘顶点间的线段。若一条新墙的两个端点已通过墙或外框连通，它会关闭格子通路图中的一条桥。引擎逐一验证这些候选，计算两枚棋子各自所在连通分量。只圈出无人区时棋局继续。搜索到达深度上限也会检查立即胜负和可选的和棋。
- 静态评估同时扩展两方距离。先到格子的优势按领先 1 步、2 步、至少 3 步分别计 11、21、35 分，另按 1、2、3 步范围内的活动空间差加权。这些是手工设定的估值，不能解释为胜率。有关距离领地和通道的设计背景可参阅 [Tron 竞赛复盘](https://www.a1k0n.net/2010/03/04/google-ai-postmortem.html)。
- 迭代加深配合 Alpha-Beta、[主变搜索](https://www.chessprogramming.org/Principal_Variation_Search)、置换表与杀手走法。置换表核对完整盘面，存储精确值或上下界。排序靠后的着法先少搜 2 或 4 层，若提高当前下界则恢复深度复查。这样保持搜索层数的奇偶性。双方所在区域剩余可封边不超过 12 条时，根局面起整次搜索关闭这一缩减。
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

评估分以当前行棋方为正。终局胜负分的绝对值是 30,000 减去搜索中距根的手数。深度是已完成的迭代层数，实际分支可能更短或因检查立即胜负多看一手。节点数统计进入搜索函数的次数，不含排序时的静态评估。最小预算为 1,024，终局调用会抛出 `ValueError`。
