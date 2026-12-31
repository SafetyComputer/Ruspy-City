# 7 路搜索减深与中断复盘

**保留 v6。** 这次从[上轮研究](STRATEGY.md)里两个具体的漏着原因出发，分别检查后续着法减深和根节点中断。所有变体只在 `strategy` 研究构建中启用。没有更换默认权重、训练网络或发布新版本。v3 的独立 [PR #3](https://github.com/SafetyComputer/Ruspy-City/pull/3) 截止于 `84e012e`，不含本轮代码。

## 计时比赛决定是否采用

使用[既有计时标准](CLOCK.md)，双方每步最多 925 毫秒，每方每局 18.5 秒，通常预留 35 毫秒，12 个并发对局。引擎选择按实际时限比较。表中胜和负按左侧引擎统计，得分率为胜加半个和除以局数。每个 7×7 开局交换颜色各下一局，区间按开局整体重采样，符号检验忽略总分打平的开局。无人工选局。

按[事先记录的次序](reduction-results/plan.txt)，在种子 902171 的 16 对开局上筛选。对本地原版策略 base（v6），[sparse](reduction-results/screen-sparse-base.json) 13 胜 4 和 15 负，[bound](reduction-results/screen-bound-base.json) 14 胜 4 和 14 负，[contour](reduction-results/screen-contour-base.json) 12 胜 8 和 12 负。后两个同为 50%，按预定顺序选 bound。另取种子 902189 的 48 个开局，不改参数，对 base 和 v3 分别验收。看到两场相反的方向后，追加相同开局的 base 对 v3 对照。追加赛不参与筛选和晋级。

| 对局 | 胜 / 和 / 负 | 得分率 | 配对 95% 区间 | 开局组胜 / 平 / 负 | 双侧 p |
| --- | ---: | ---: | ---: | ---: | ---: |
| [bound 对 v6](reduction-results/confirm-bound-base.json) | 31 / 12 / 53 | 38.5% | 30.7%–46.4% | 6 / 23 / 19 | 0.0146 |
| [bound 对 v3](reduction-results/confirm-bound-v3.json) | 48 / 21 / 27 | 60.9% | 54.2%–67.7% | 21 / 19 / 8 | 0.0241 |
| [追加 v6 对 v3](reduction-results/control-base-v3.json) | 42 / 21 / 33 | 54.7% | 46.4%–63.0% | 16 / 19 / 13 | 0.7111 |

bound 对 v6，双方各有一次耗尽局时，超出 5.12 和 0.68 毫秒。去掉受影响的两个完整开局组后，得分率为 38.0%。bound 对 v3 无超时。bound 在两场中盘平均完整深度为 13.68 和 13.67，v6 为 13.98，v3 为 12.46。不同减深策略的标称深度只说明资源分配，不能等同实际覆盖。验收与筛选期间机器还承担了少量其他工作，和前轮的每步节点数有差异。时间截断可改变决定。追加对照随后单独运行，各场的计时与深度见[汇总](reduction-results/summary.json)。

追加赛无超时。v6 和 v3 每手中盘节点中位数分别为 301 万和 319 万，验收比赛中两者约为 190 万和 196 万。两场验收结果都不能单独代表代际强度。去掉与旧档前四手重合的一对后，三场依次为 38.3%、61.2%、54.8%。只保留没有浅搜续弈的 24 个随机开局，三场依次为 41.7%、56.3%、59.4%。三场前缀后先自由行动一方得分率分别为 53.1%、54.7%、53.6%，均不足以断言有稳定先手优势。

开局为随机合法前缀，以及一半在随机前缀后再由 v3 进行 4 手浅搜的混合样本。起始 4–13 手，双方先自由决策的开局数相等。64 个完整起始局面按镜像去重，与旧档案无重合。只看前 4 手则筛选编号 2 和验收编号 43 各与历史数据有一处重合。对局报告保留全部样本。多轮探索、共用开局和机器负载都限制外推，不能据此换算人类等级分或判断空盘胜负。

## 哪些走法值得多搜两层

[搜索实现](../src/search.rs)延用原版排序和尾部跳过，只在实验构建的减深位置切换四种策略。全宽求解不使用这些调整。

- **sparse** 在只剩至多 10 种非终局走法的节点取消减深。
- **bound** 在已搜最佳值仍处于必败分区间，或零窗口贴着胜负分区间时取消减深。
- **contour** 对内部节点深度至少 4、常规排序静态分离首选至多 45 分的走法，少减 2 层。优先尝试的置换表着法和杀手着法单独处理。
- **contact** 对制造新桥且假如紧接着还能走就能利用新桥取胜的着法，深度至少 4 时少减 2 层。连续行动只用来计算特征，真实搜索仍轮流行动。固定深度攻击题未改善，止于初筛。

[出题与复核](tactical_audit.py)取上轮 288 局中非超时棋局，距终局 5 至 14 手，至少已走 16 手，折叠重复和对角镜像。2,757 个局面去掉 238 个五手内胜、667 个十手内已经必败、74 个证明超限，得到 473 个九手内可胜的攻击题和 1,305 个可避免十手内失败的防守题。所有期限含当前着，按双方单步计。题目筛选用全宽搜索，每问最多 50 万节点，逐着检验另开表用 150 万节点。题目有同局相关性，也偏向对局后段。

| 策略 | 深度 9 攻击 | 深度 9 防守 | 防守平均节点 | 相同步时攻击 / 120 | 相同步时防守 / 120 | 相同步时防守平均完整深度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v6 | 389 | 1,193 | 15,153 | 114 | 120 | 21.88 |
| sparse | 397 | 1,200 | 16,417 | 111 | 119 | 21.43 |
| bound | 391 | 1,202 | 16,193 | 113 | 118 | 21.27 |
| contour | 393 | 1,212 | 19,118 | 113 | 120 | 21.04 |
| contact | 387 | 1,201 | 15,194 | — | — | — |

定深每题最多 50 万节点，遇到胜负分可提前返回。按步时对照用种子 902213 随机抽每类 120 题，乱序交错执行。每次请求 890 毫秒，实测上限 925 毫秒，无超时，计时结束后才验证答案。此处允许引擎使用平时的残局求解和提前停止逻辑，不能把平均完整深度直接当作中盘搜索深度。contour 同深防守比原版多对 19 题，平均多用 26% 节点。换成相同步时，防守打平，攻击少对 1 题，题量也不足以区分这么小的差距。

**计时攻击题里全都保住了胜势。** 四个引擎一共 29 次未能选到九手内获胜的动作，合并相同局面和动作后剩 24 条，来自 16 个局面。逐着全宽验证，21 条可在 11 手内赢，2 条在 13 手内赢，1 条在 17 手内赢。[逐题核验](reduction-results/outcomes.jsonl)采用每问 1,200 万节点，包含[同一着被三种策略选中](reduction-results/longer-win.json)的实例。计时防守题的 3 次失误都允许十手内被击败，但[复查整局](reduction-results/defences.jsonl)发现 bound 漏掉的两题无论如何都在 12 手内失败。sparse 漏掉的一题可避开 12 手败，4,000 万节点未能判定 14 手期限。只核查未过关的着法，不能推断通过防守题的着法一定保住了胜和。

## 搜索中断时的备选着

[验证逻辑](../src/search/strategy.rs)只在迭代加深重新搜索原首选、预测 2–10 手内失败时触发。独立全宽表先证原着会在该期限内失败，按上轮消耗节点数从高到低至多尝试三个非终局备选。只有证明备选能避开同一期限、当层未完成且首选尚未被正常比较替换时才换着。返回备选的静态分，沿用此前深度，不能理解为备选已完成该深度。证明消耗计入总预算，定节点复盘最多用总量 20% 且不超过 40 万节点。定时模式用同一截止时刻和 40 万节点上限，不保证只用 20% 时间。`late-escape` 增加预算过半条件。

[复盘](rescue_audit.py)从六份历史对局取本方相邻两次评估跌幅至少 500 的最大跌分点，按记录的节点数和计时表容量重放。155 条中 148 条复现动作、分值与深度。8 条在后续未完成迭代已出现可复核的短败警报，全部匹配原记录。3 条对任意着都能证明在同一期限内失败，5 条存在防守。

| 方案 | 启动证明的局面 | 改变着法 | 直接触发备选 | 避开可防短败 |
| --- | ---: | ---: | ---: | ---: |
| escape | 24 | 6 | 4 | 4 / 5 |
| late-escape | 9 | 5 | 5 | 5 / 5 |

[逐条复盘](reduction-results/verified.jsonl)区分正式启用备选和证明占用预算导致的间接改变。原方案另有两处间接换着，[加深复查](reduction-results/long.jsonl)显示两处都没有改变必败结果。复盘使用同一批样本开发与核查规则，不能据此估计实战增益。

[延长证明期限](reduction-results/follow-late.jsonl)后，三个 8 手败改为 10 手败，一个 10 手败改为 16 手败。剩下的是历史 v6 对 v3 的 `games[44]` 第 31 手，原动作 76 在 10 手内必败。1,943,296 节点复盘中，延后验证耗费 148,160 节点，换成 62。[进一步求解](reduction-results/longer.jsonl)排除了 16 手内败，在 89,058,097 个节点后证明 18 手内必败。原先比较的 57 则在 16 手内必败。

[逐个合法动作验证](reduction-results/map.jsonl)将五个局面的 152 个动作分别交给全宽搜索，节点上限按每个动作和期限单独计算。原局面是否已经必败，必须检查全部选择。表中行号从 0 开始，对应 `verified.jsonl`，数值是从原局面开始算的手数。

| 行号 | 合法着数 | 原着 → 备选 | 备选失败期限 | 全局判断 |
| --- | ---: | --- | ---: | --- |
| 14 | 33 | 76 → 62 | 18 | 全部必败，62 是唯一能避免 16 手内败的动作 |
| 52 | 19 | 88 → 79 | 10 | 全部必败，另有两着能撑到第 12 手 |
| 68 | 19 | 36 → 41 | 10 | 全部必败，最长 10 手 |
| 88 | 47 | 40 → 45 | 10 | 全部必败，另有一着能撑到第 12 手 |
| 125 | 34 | 95 → 73 | 16 | 28 着必败，余下 6 着能避免 18 手内败 |

第 125 行的 4、24、27、70、87、89 分别用一亿节点[求最终胜和负](reduction-results/unresolved.jsonl)，均未解。这里的未解不能算和。五个实际备选都已证败，没有一例能确认救回了胜分。

## 下一轮的实验方向

从已经证明全败的节点向前回溯同一方两个至四个决策，优先寻找存在已证和棋或胜棋走法、实战动作被证败的局面。先检查同一走法在全宽、原版减深和更深搜索中的选择差异，再对照浅层静态排序。若全宽同深就能改正，优先检查减深和尾部跳过。若全宽要加深才改正，记录形势分反转和首次出现强制着的位置。未能证明替代着有胜分时单列，不把延长抵抗当作挽回胜分。最终仍按新种子的整局计时换先成绩取舍。

## 本地复测

在包含本地研究代码的仓库根目录运行，使用已有 Python 和缓存的 Rust 依赖。历史 v3 由本地 Git 提交构建。命令要求新输出路径，重复运行需换目录。计时赛应依次单独运行。

```powershell
$dir = 'target/reductions'
python run_expert.py strategy tactics --jobs 10 --out "$dir/labels.jsonl"
python run_expert.py strategy reductions "$dir/labels.jsonl" --jobs 10 --out "$dir/nine.jsonl"
python run_expert.py strategy reductions "$dir/labels.jsonl" --clock --count 120 --jobs 12 --out "$dir/matched.jsonl"
python run_expert.py strategy outcomes "$dir/matched.jsonl" --nodes 12000000 --jobs 10 --out "$dir/outcomes.jsonl"
python run_expert.py strategy match --reductions --seed 902171 --pairs 16 --jobs 12 --out "$dir/screen"
python run_expert.py strategy match --reductions --seed 902189 --pairs 48 --jobs 12 --screen "$dir/screen" --out "$dir/confirm"
python run_expert.py strategy match --reductions --seed 902189 --pairs 48 --jobs 12 --control --out "$dir/control"
python run_expert.py strategy rescue --jobs 2 --out "$dir/verified.jsonl"
python run_expert.py strategy follow-up "$dir/verified.jsonl" --nodes 12000000 --out "$dir/follow.jsonl"
python run_expert.py strategy follow-up "$dir/verified.jsonl" --late --nodes 12000000 --out "$dir/follow-late.jsonl"
python run_expert.py strategy defences "$dir/verified.jsonl" --jobs 10 --nodes 90000000 --out "$dir/map.jsonl"
python run_expert.py strategy trace arena/strategy-results/points.jsonl --index 56 --clock-table --nodes 1943296 --policy late-escape --out "$dir/trace.json"
$files = (Get-ChildItem arena/reduction-results -Filter '*.json' | Where-Object Name -Match '^(screen|confirm|control)-').FullName
python run_expert.py replay-clock @files
python run_expert.py test-strategy
python run_expert.py test
```

`match --screen` 按该次筛选的实际结果选取最高分方案。计时波动可能改变晋级者和棋谱。原始 6 份比赛及汇总见[结果目录](reduction-results)。本轮先用带实验策略的本地构建跑比赛，随后为中断复盘补充延后启动与记录接口。对局文件保留实际使用的二进制摘要，不要求后续本地重编译逐字节相同。
