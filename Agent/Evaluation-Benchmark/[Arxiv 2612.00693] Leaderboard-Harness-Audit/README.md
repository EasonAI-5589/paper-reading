# Can Coding-Agent Leaderboards Tell Whether a Harness Advantage Is Model-Specific? An Audit of Terminal-Bench and SWE-bench

| 元信息 | |
|---|---|
| **标题** | Can Coding-Agent Leaderboards Tell Whether a Harness Advantage Is Model-Specific? An Audit of Terminal-Bench and SWE-bench |
| **作者** | Yuanyuan Tan¹, Yingxin Jia¹, Youwen Zhu¹, Weijia Han², Shijin Wang¹, Jinming He¹ |
| **机构** | Independent Researchers (1)；University of Washington (2) |
| **发表** | arXiv 预印本（v1，2026-12-01，10 页，cs.AI） |
| **arXiv** | [arXiv:2612.00693](https://arxiv.org/abs/2612.00693) |
| **代码 / 数据** | 正文附录 A 提及随制品附带带 SHA-256 哈希的冻结榜单副本，附录 B 指出仅 `NexAU-AHE`、`Meta-Harness`、`WOZCODE plugin` 3 项 Terminal-Bench 提交附有公开制品链接；v1 PDF 正文未直接打印公开仓库 URL |
| **类型** | 榜单实证审计与实验设计论文（二部图 2×2 交互覆盖审计、MILP 最小补测设计、任务配对交互检验与最小可检测效应量化） |
| **Zotero** | 待补录（2026-12-03 离线通读建档，Zotero 条目与本地目录索引待补齐；见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整通读 + 全图表提取与红框标注（2026-12-03 通读 arXiv v1 全文 10 页，涵盖 Abstract、Sections 1–7 及 Appendices A–C，完整核验正文与附录全部 2 张图与 6 张表）。

## 一句话总结

判断“某个 Harness 的优势是否具有模型特异性（model-specific）”本质上是一个 **2×2 双重差分交互对比（两个模型 × 两个 Harness 全部四个格子且同协议可比）**；本文对 **Terminal-Bench 2.0（142 行，134 行单模型）** 与 **SWE-bench Verified（180 行，132 行单模型）** 两大公开榜单进行逐条审计后发现：**Top 20 中没有任何一条榜单记录能够认证出干净的模型特异性 Harness 交互效应**——在保守标签对齐下，单模型 Top-20 条目中分别仅有 **9/17**（Terminal-Bench）和 **8/13**（SWE-bench）落入至少一个完整 2×2 方阵，而在最新 30 天内提交的条目中几乎全军覆没（**0/6** vs **1/4**）；即便放宽到混合历史记录，一旦要求四个格子同在 30 天窗口且记录一致的 Harness 版本号，覆盖率立刻跌至 **0/17** 与 **0/13**。作者进一步用整数规划（MILP）证明补齐当前空白的成本并不高：在复用历史提交下仅需补测 **5 次（严格厂商约束下 6 次）** 和 **3 次** run 即可让全部单模型 Top-20 拥有至少一个方阵，而在统一协议下重新执行干净 Top-20 交互设计则分别需要 **28 次** 与 **20 次** run；同时利用存档轨迹计算任务配对标准误，指出在任务总体推断下即便无限重复试验也存在约 **3.4 个百分点（pp）** 的任务抽样下界（80% 检验效能的最小可检测交互效应 **MDE ≈ 9.5 pp**，SWE-bench 单次运行则为 **5–6 pp**），已大于当前榜单 Top 20 相邻名次的全部得分差距。

## 核心贡献

1. **将“模型×Harness 交互可辨识性”形式化为二部图方阵覆盖与协议干净性审计（Sec 3–4，Table 1 & Figure 1）**：基于经典不完全双因素表（Weeks & Williams, 1964）与网络 Meta 分析不一致性自由度理论，指出仅当两个模型在两个 Harness 上形成完整 4 格环（2×2 square）时才能消去加性主效应并估计交互对比 $\Delta_{mh}$；逐条审计发现 Terminal-Bench 2.0（`9/17`）与 SWE-bench Verified（`8/13`）的缺口集中在最近 30 天内的新条目（`0/6` 与 `1/4`），且版本/预算筛选后均为 `0`。
2. **历史时间线回放揭示“榜首即盲区”的时间滞后（Sec 4，Table 2 & Figure 2）**：回放 2023–2026 年逐日榜首演变，发现新晋单模型榜首在登顶当天即拥有 2×2 方阵的仅占 **4–6 / 16**（Terminal-Bench）与 **3–4 / 19**（SWE-bench），整个快照期在位榜首仅有 **31–51%** 与 **22–50%** 的天数具备对比方阵；Top-10 后来补齐方阵的中位等待时间在 SWE-bench 上长达 **71 天**（Terminal-Bench 为 **3 天**）。
3. **考虑厂商绑定约束的 MILP 最小补测与全新干净实验设计（Sec 5 & Appendix B，Table 3 & Table 4）**：将补齐所有目标条目的 2×2 方阵建模为混合整数线性规划（MILP）图增强问题并验证标签对齐敏感性，定量给出「复用历史（5–6 / 3 次）」「单固定锚点对（8 / 5 次）」「全量锚点设计（40 / 60 次）」与「同协议全重跑最小集（28 / 20 次）」四档设计预算与任务尝试次数（12,460 与 50,000 次尝试）。
4. **基于任务配对协方差的真实交互对比与检验效能下界（Sec 5 & Appendix C，Table 5 & Table 6）**：计算全部可获取逐题数据的 10 组真实 2×2 对比（含 4 组 Terminal-Bench 轨迹和 6 组 SWE-bench Top-20 对比），证明配对计算能显著压低 SE（单试次 `9.8 → 6.0 pp`，五试次 `8.4 → 4.0 pp`），并通过方差分解 $\text{SE}^2(k) = a + b/k$ 导出跨任务总体推断的 MDE 下界（**9.45 pp** vs SWE-bench **5–6 pp**），说明现有榜单交互信号几乎全落在统计噪声区或混入了长达 14 个月的协议漂移。

## 对我们的用处

- **评估组件/脚手架与底座模型交互效应时，必须前置“2×2 方阵完整度 + 协议干净性”双重检查**：任何宣称「某脚手架（Harness）对 A 模型比对 B 模型更有效」或「某模型脱离原配脚手架仍保持领先」的结论，都不能只看单列榜单或单脚手架固定对比，而必须核查四个单元格是否在同一版本、同一预算、同一任务集和同一重试/采样策略下成对运行。
- **使用“最小锚点复用 / 全重跑整数规划”控制跨模型×跨脚手架评测预算**：当待对比的 `(模型, 脚手架)` 矩阵因 API/计算成本无法做全笛卡尔积时，不必盲目全交叉，可借鉴本文的二部图 4-环增广思路——在确保所有目标条目都至少落入一个同协议 2×2 方阵（或连接至固定强锚点对）的前提下求最小实验集合，把有限算力优先投入“断环补边”。
- **按“任务配对差分 + 方差分解”事先规划样本量与试次数（Pre-registered Paired MDE）**：在汇报两因子交互差值 $\Delta$ 时，必须逐题保留配对协方差计算 $d_t = y_{mh,t} - y_{mh',t} - y_{m'h,t} + y_{m'h',t}$ 的配对标准误；同时需明确区分「仅对当前固定测试集做比较」（多跑试次 $k$ 可持续压低重复随机方差 $b/k$）与「推广至同类任务总体」（受制于任务抽样方差下界 $\sqrt{a}$，单靠盲目堆高 $k$ 无法突破 MDE 下限，必须扩大题量 $N$）。

---

## 1. 问题定义：榜单能回答“谁最好”，却回答不了“换了 Harness 还灵不灵”（Sec 1–3）

公开榜单（如 Terminal-Bench 2.0 榜首 `NexAU-AHE + GPT-5.5 = 84.7%`）回答的是**完整系统（complete system）**的排名问题；但实际选型者往往想问第二个问题：**如果把榜首模型放进我自己的 Harness（或把某第三方的先进 Harness 套在另一个模型上），它的相对优势还会保留多少？**

既有多因子交叉研究已反复发现 Harness 单独即可造成 **10–30 个百分点（pp）** 的波动并引发名次倒挂：例如在 Holistic Agent Leaderboard（Kapoor et al., 2025）覆盖的 7 个基准中，满足「至少在两个共享脚手架上绝对分差 $\ge 5\text{ pp}$」的 **304 个同基准模型对**里，多达 **66 对（21.7%）** 在不同脚手架间发生**名次反转**。

为形式化检验公开榜单是否携带这一信息，作者在百分点尺度上将单元平均通过率分解为：
$$y_{mh} = \mu + M_m + H_h + I_{mh} + \varepsilon_{mh}$$
给定两个模型 $(m, m')$ 与两个 Harness $(h, h')$，2×2 交互对比定义为：
$$\Delta_{mh} = y_{mh} - y_{mh'} - y_{m'h} + y_{m'h'} = I_{mh} - I_{mh'} - I_{m'h} + I_{m'h'} + \text{noise}$$
（在 Appendix C 与 Table 5 中，记作 $(A_1 - B_1) - (A_2 - B_2)$。）
该式精确消去了模型主效应 $M_m$ 与脚手架主效应 $H_h$，但在阅读上必须注意两点：
1. **对偶结构对称性**：若某厂商 Harness 专门针对对比模型 $m'$ 调优，它同样会进入 $\Delta_{mh}$；同一条目隶属不同方阵时也会得出不同交互估值（长环路虽亦能给出对比，但需要更多配对单元）。
2. **“完整方阵（complete square）” vs “干净方阵（clean square）”**：
   - **完整方阵**：二部图（模型为左部点、Harness 为右部点）中存在一个 4-环（四个格子在榜单上均有分数记录）。
   - **干净方阵**：必须满足同一套评估协议——固定两个模型各自的 checkpoint、固定两个 Harness 各自的 commit/版本号、一致的任务集、一致的推理预算（effort/tokens/timeout）与一致的试次选取规则（剔除提交者多跑取优 Best-of-N 造成的虚高）。**混合协议拼出的方阵只能刻画“四个历史提交系统的得分代数和”，无法辨识真正的模型特异性 Harness 交互效应。**

---

## 2. 两大榜单实证审计：覆盖率、时序滞后与协议筛选（Sec 4 & Appendix A）

作者冻结了两个最具代表性的编程 Agent 榜单作为审计对象：
- **Terminal-Bench 2.0**：Internet Archive `2026-08-26` 快照（共 **142 行**，最新条目日期 `2026-05-15`；Appendix A 亦交叉核对了 `2026-05-19` 的 143 行快照，当时 Top-20 单模型 `7/16` 有方阵、前 6 名 `0/3`）。
- **SWE-bench Verified**：`2026-10-13` 官方网站全部 Agent 视图（默认页面仅展示 bash-only 轨道；全部视图共 **180 行**）。

### 2.1 Top-20 稀疏性与红框架构拆解（Figure 1 & Table 1）

![Figure 1 编号红框标注](images/annotated/fig1-square-and-coverage-boxes.png)

*Figure 1（原文 p.4，编号红框标注版；[原图](images/fig1-square-and-coverage.png)）：榜单 Top-20 方阵覆盖与版本混杂问题。*

结合上图红框标注与 Table 1 全表数据进行逐区拆解：
- **`[1]` 看似完整却版本混杂的 2×2 方阵示例（A square on Terminal-Bench）**：`TongAgents` 与 `Terminus-KIRA` 在 `Gemini 3.1 Pro` 和 `Claude Opus 4.6` 上构成了表面完整的四格方阵，但 `TongAgents` 在两个模型上使用了**不同版本**（`v0.8.0` 拿 `80.2%` vs `v0.7.0` 拿 `71.9%`），而 `Terminus-KIRA` 保持 `v3.3.0`（`74.8%` vs `74.7%`）。算出来的交互差值为 $(80.2 - 74.8) - (71.9 - 74.7) = +8.2\text{ pp}$，却无法区分这是“模型偏好差异”还是“`v0.8.0` 对 `v0.7.0` 的软件升级收益”。
- **`[2]` Terminal-Bench 2.0 Top-20 覆盖分布（9 / 17 单模型条目有方阵）**：榜单前 20 中有 **3 条**标注为多模型系统（灰条 `multi`），余下 **17 条**单模型记录里仅 **9 条**处于完整方阵中；尤其触目惊心的是排名 **前 6 位的 4 条单模型条目（第 1、3、4 名均为 `GPT-5.5`，第 6 名为 `Opus 4.7`）全部处于“无方阵 + 最后 30 天提交”红斜线状态**，而在最后 30 天内发布的 Top-20 单模型新条目方阵覆盖率为 **`0 / 6`**（14 天内亦为 `0/5`，60 天内亦为 `0/6`；相比之下 30 天前老条目为 `9 / 11`）。此外，在有方阵的 9 条记录中，有 **4 条**其实共享同一个方阵（`TongAgents + Terminus-KIRA`），且没有任何一条依靠最大锚点 `Terminus 2`（整榜 33 个模型）成环。
- **`[3]` SWE-bench Verified Top-20 覆盖分布（8 / 13 单模型条目有方阵）**：Top-20 中多模型系统占 **7 条**（集中在第 3–18 名，得分 `74.4–78.8%`，处于 Top-20 区间 `74.4–79.2%` 内）；13 条单模型条目中 **8 条**落入方阵（其中 **6 条**高度依赖 `mini-SWE-agent`，而另 3 条基于 `mini-SWE-agent` 的 Top-20 条目找不到第二款 Harness 配对），最近 30 天内覆盖率同样跌至 **`1 / 4`**（30 天前为 `7 / 9`）。
- **`[4]` 图例与全局统计口径**：斜线标示「各榜单最后 30 天内发布的条目」。由于提交停滞，这些新建模差距在快照冻结前始终未能闭合。

![Table 1: Square coverage on the two boards](images/table1-square-coverage.png)

*Table 1（原文 p.3）：Terminal-Bench 2.0 与 SWE-bench Verified 全榜及 Top-20 覆盖率、环秩与协议筛选审计统计（保守标签对齐；方括号为标签敏感区间）。*

Table 1 揭示了最致命的一组数字：一旦加上最基本的协议一致筛选（`square within 30 days` + `also consistent recorded harness versions`）：
- **30 天时间窗过滤**将方阵覆盖率从 `9/17` 砍到 **`6/17`**（Terminal-Bench），从 `8/13` 砍到 **`3/13`**（SWE-bench）；
- **加上记录一致的 Harness 版本号要求**后，两个榜单 Top-20 的认证率双双归零——**`0 / 17`** 与 **`0 / 13`**（且没有任何一个快照记录了可横跨四格的完整预算元数据）。
- 若放宽至**任意长度的二部图环（on any cycle）**，Terminal-Bench 可覆盖 **`12 / 17`**，SWE-bench 仍为 **`8 / 13`**；全榜独立环数（cycle rank）分别为 **55** 和 **13 `[8, 16]`**。

### 2.2 时序回放：榜首刚出炉时有多缺对比数据？（Figure 2 & Table 2）

![Figure 2: Square coverage of the highest-scoring single-model entry](images/fig2-leader-coverage-over-time.png)

*Figure 2（原文 p.5）：按历史提交日期逐日回放，当时单模型最高分榜首是否拥有完整 2×2 方阵（蓝色=有，红色=无）。*

![Table 2: Square coverage over time](images/table2-coverage-over-time.png)

*Table 2（原文 p.4）：两大榜单历史新晋榜首（#1）与 Top-10 条目的方阵实时覆盖率与等待天数统计。*

逐日回放（Terminal-Bench 覆盖 `2025-10-31 – 2026-05-15`，SWE-bench 覆盖 `2023-10-10 – 2026-02-26`）表明“信息空窗期”并非偶然：
- **新晋 #1 榜首**：在 Terminal-Bench 历史上共出现 **16 次**单模型新 #1，登顶当天即已有方阵的仅 **4–6 次**（下界仅计此前日期已发布配对，上界含当日同步提交），截至快照也只有 **10 次**最终补齐；SWE-bench 共 **19 次**新 #1，登顶即有方阵的仅 **3–4 次**，最终补齐 **9 次**。
- **在位天数占比**：从具备 10 条单模型记录起算，在位榜首处于“有方阵可比”状态的天数仅占 **31–51%**（Terminal-Bench）与 **22–50%**（SWE-bench）。
- **Top-10 入围与补齐延迟**：新进 Top-10 单模型条目中，到达当天有方阵的比例仅为 **12–27 / 66**（Terminal-Bench）与 **12–19 / 69**（SWE-bench）；最终分别有 **49 / 66** 与 **35 / 69** 补齐；对于入榜时尚无方阵但后来补齐的条目，等待中位时间在 Terminal-Bench 为 **3 天**（得益于高频批量集中提交，如 5 月 14 日一天涌入 19 条），而在 SWE-bench 上长达 **71 天**！

---

## 3. 标签匹配敏感性与“补齐空白”最小实验设计（Sec 5 & Appendices A–B）

### 3.1 四档标签对齐规则与敏感性（Appendix A & Table 4）

由于榜单提交文本存在拼写不一致、版本后缀和推理强度（reasoning effort）标注差异，作者在 Appendix A 定义了 4 档映射策略：
1. **Raw**：完全按榜单原始字面字符串匹配；
2. **Conservative（正文主口径）**：折叠大小写、空格与标点，应用人工核对拼写表（如 `"Forge Code"` / `"ForgeCode"`），并在 SWE-bench Verified 上将同模型的显式不同 reasoning effort 行（如 `Claude Opus 4.5` high 与 medium）及两版 `Kimi K2` checkpoint 合并（但不合并仅以单一 effort 出现的模型）；
3. **Liberal**：在 Conservative 基础上进一步合并 Harness 版本号与模型日期后缀；
4. **Versioned**：把榜单展示的不同 Harness 版本号拆分为独立 Harness（对应 Figure 1 左侧的严格区分）。

![Table 4: Sensitivity to label matching](images/table4-label-sensitivity.png)

*Table 4（原文 p.9）：四种标签对齐规则下 Top-20 方阵覆盖数、复用历史最小补测数与全榜环秩。*

如 Table 4 所示，SWE-bench 对是否合并同模型 effort 变体高度敏感：按 Raw 原样匹配时 Top-20 只有 **4 / 13** 在方阵内（保留 effort 独立时为 **5 / 13**），合并后升至 **8 / 13**；而 Terminal-Bench 对版本号极其敏感：一旦启用 `Versioned` 规则将显示版本号视为不同 Harness，Top-20 覆盖率直接从 **9 / 17** 跌到 **5 / 17**，最小补测 runs 也从 5 增至 8。

### 3.2 MILP 最小补测规划与干净实验预算（Sec 5 & Table 3）

作者通过混合整数线性规划（`scipy.optimize.milp`）求解使目标条目均落入至少一个 2×2 方阵的最小新增组合数，并引入两档**厂商绑定约束（vendor locks）**：
- **强约束（Firm locks）**：`Codex CLI`、`Codex` 只能跑 OpenAI 模型；`Gemini CLI` 仅 Google；`Grok Build` 仅 xAI。
- **更严格/不确定约束（Uncertain locks）**：进一步锁定 `Claude Code`（尽管榜单上有通过 Crux 跑 MiniMax/GLM 的先例）、`WOZCODE`、`Simple Codex`、`Grok CLI`、`Tools` 与 `Amazon Nova Premier`。

![Table 3: Runs needed for square coverage or a clean evaluation](images/table3-runs-needed.png)

*Table 3（原文 p.5）：补齐历史方阵（Reuse）与同协议全重跑（All-fresh）所需最少 `(模型, Harness)` 评测轮数（括号外为 Firm locks 口径）。*

核心数字对比如下：
- **复用历史分数（仅补缺边）**：
  - Top-10：仅需 **3**（Terminal-Bench）/ **2**（SWE-bench）次新 run；
  - Top-20：在 Firm locks 下仅需 **5** 次 / **3** 次（SWE-bench 只需给 3 个仅跑过 `mini-SWE-agent` 的模型补第二款 Harness）；在更严格厂商锁定下 Terminal-Bench 升至 **6 次**，具体一组最优方案为：`Codelia + GPT-5-mini`、`Meta-Harness + Claude Opus 4.7`、`NexAU-AHE + Claude Opus 4.6`、`Simple Codex + GPT-5.5`、`Simple Codex + GPT-5-Codex`、`WOZCODE + Claude Opus 4.6`。
  - Top-30：**8** / **6** 次。
  - **单固定锚点对（One fixed reference pair, Top 20）**：遍历所有候选 `(参考 Harness, 参考模型)` 对并补齐缺口，需要 **8**（最优锚点为 `Terminus 2 + GPT-5.2`）/ **5**（最优锚点为 `OpenHands + Qwen3-Coder-480B`）次；若扩展到全榜所有条目，完整参考设计分别需要 **40** 与 **60** 次。
- **同协议全量干净重跑（All-fresh minimum, Top 20）**：
  - 由于无法信任历史异构提交，必须把 Top-20 目标自身的 **17** 个（Terminal-Bench）或 **12** 个（SWE-bench，两行折叠到同一规范单元）去重目标格子连同共享的 **11** 个 / **8** 个锚点对比格全部按同一协议重跑——总计最少 **28 次**（Terminal-Bench）与 **20 次**（SWE-bench）run（该下界在两档厂商锁定下相同，且恰好达到将非目标点收缩为单点后的松弛整数规划理论下界）。
  - **真实算力与美元锚点（Appendix B）**：若每题跑 5 次独立试次（不计重试），干净重跑 Top-20 分别对应 **12,460** 与 **50,000** 次任务尝试（task attempts）。参照存档的 `Meta-Harness / Claude Opus 4.6` 轨迹账单，89 题 × 5 试次 = 445 次尝试的模型 API 花费已达 **$915.73**（尚不含沙盒容器计算成本）。

作者据此建议榜单维护者在接收新提交时：**开放统一复现协议，鼓励提交者在榜单冻结前附带同一协议下的第二个模型对比运行（或提交固定版本容器）**，完整留存模型 checkpoint、Harness commit、推理预算、逐题得分与全部试次，对私有或已下线配置明确标注为“未评测交互性”。

---

## 4. 真实轨迹下的配对对比与统计检测极限（Sec 4–5 & Appendix C）

![Table 5: Observed task-paired contrasts](images/table5-observed-contrasts.png)

*Table 5（原文 p.10）：所有可获取逐题数据的 Terminal-Bench（88–89 题，至多 5 试次）与 SWE-bench Verified（500 题，单试次）实测 2×2 交互对比 $\hat{\Delta} = (A_1 - B_1) - (A_2 - B_2)$ 及任务配对标准误 SE（单位：百分点 pp）。*

![Table 6: Dates for the four cells in each contrast](images/table6-cell-dates.png)

*Table 6（原文 p.10）：Table 5 中每一组对比四个格子的运行/提交日期，揭示严重的跨月与跨年时间跨度。*

逐组核对 Table 5 与 Table 6 传递了两层关键事实：
1. **绝大多数实测交互对比并未显著偏离零，或混杂严重时间/协议污染**：
   - **Terminal-Bench 存档轨迹（4 组，其中后 3 组共享 89 题与同两款模型故仅 2 组线性独立）**：`CodeBrain-1, SageAgent`（`+5.34 ± 4.16`）、`Droid, Mux`（`+1.57 ± 4.06`）、`Droid, Terminus 2`（`−4.72 ± 4.03`）、`Mux, Terminus 2`（`−6.29 ± 3.82`）。不仅均未跨过两倍标准误，还存在显著日期错位（例如 `CodeBrain-1/SageAgent` 从 1 月 23 日跨到 3 月 8 日，`Terminus 2` 的 Codex 作业甚至缺乏日期标签且轨迹无稳定 Harness 版本号）。
   - **SWE-bench Verified 前沿 Top-20 对比**：三组前沿方阵交互差均落在零附近 1.6 pp 以内——`Sonar, mini-SWE-agent`（Opus 4.5 vs Sonnet 4.5: **`−1.0 ± 1.7`**）、`live-SWE-agent, mini-SWE-agent`（Opus 4.5 vs Gemini 3 Pro: **`−0.8 ± 1.7`**）、`Lingxi, OpenHands`（Sonnet 4 vs Kimi K2: **`−1.6 ± 2.1`**）。但其内部全面混杂协议：`live-SWE` 方阵中 `mini-SWE-agent` 在 Opus 上是 `v2.0.0`、在 Gemini 上是 `v1.15.0`，且 `live-SWE` 记录 `medium` effort 而 `mini-SWE` 记录 `high`；`Lingxi` 与 `OpenHands` 分别用了 9 月和 7 月版 `Kimi K2` 预览权重。
   - **EPAM AI/Run 极端负/正交互（−19.0 / −9.4 / +6.4 pp）**：虽然数值很大，但四个格子跨越 **2024 年 6 月至 2025 年 8 月长达 14 个月**（如 `EPAM/SWE-agent` 跑 `Sonnet 4 vs Sonnet 3.5` 从 `24-06-20` 跨到 `25-08-04`），本质上是跨代系统演进差而非同一时期可控交互。
2. **任务配对标准误（Paired SE）与不可消除的抽样下界（Sec 5 & Appendix C）**：
   - 对每道共享任务计算 $d_t = y_{mh,t} - y_{mh',t} - y_{m'h,t} + y_{m'h',t}$ 后再跨题求均值的标准误，可保留 4 个格子在同一道题上的正相关协方差：在 4 组 Terminal-Bench 数据块上，**独立单元计算 vs 任务配对计算的中位 SE** 分别为 **9.8 pp vs 6.0 pp**（单试次，未舍入配对中位数 **`6.017 pp`**）和 **8.4 pp vs 4.0 pp**（五试次，未舍入 **`4.044 pp`**；三试次实测 **`4.380 pp`**）。
   - **推论到“任务总体”的 MDE 下界**：将 1 试次与 5 试次的配对 SE 代入方差模型 $\text{SE}^2(k) = a + b/k$，解得任务抽样固有下界 $\sqrt{a} = 3.375\text{ pp}$（约 `3.4 pp`），对应双侧 $\alpha = 0.05$、80% 检验效能的配对最小可检测效应（MDE）为 $(1.96 + 0.84)\sqrt{a} = \mathbf{9.45\text{ pp}}$（约 **`9.5 pp`**）——即便每个单元重跑无穷多次试验也压不破这道墙（只有当结论严格限定在“就这 89 道题本身”而非同类任务总体时，$a$ 才不生效）。
   - 在 **500 题** 的 SWE-bench Verified 上，前沿方阵单次运行 SE 为 `1.7–2.1 pp`，对应 80% 效能阈值仍高达 **5–6 pp**——**大于快照中 Top-20 榜单相邻名次的全部得分间距**！这意味着即便补齐了方阵，只要真实交互差异小于 5–6 pp，在现有基准题量下也很难把榜首与第二、三名的微妙差异与偶然噪声区分开来。

---

## 5. 局限性（原文 Sec 7 摘要）

1. 标签与名称对齐存在主观边界（体现在 Table 1 与 Table 4 的敏感区间）。
2. 公开榜单记录可能遗漏曾被撤回的提交、隐藏协议细节（超参/重试/超时）及未披露的模型路由；Terminal-Bench 的提交日期存在明显的批量集中记录现象。
3. “最近 30 天”子样本绝对规模较小（分别仅 6 条与 4 条）。
4. 即便建立了“干净方阵”，其交互项依然会把“Harness 通用脚手架设计”与“它针对特定厂商模型调优的程度”耦合在一起。
5. 最小可检测效应阈值依赖于具体任务数量、任务难度分布与单题运行方差。

---

## 6. 读者批判与局限分析（分析，非原文主张）

1. **只审计了单模型线性尺度（Percentage-Point）交互，在天花板效应区间与 Logit 尺度上结论可能分化**：作者在 Sec 3 显式声明全文在百分点（pp）线性尺度下定义 $\Delta_{mh}$，并提醒“logit 尺度上的对比可能不同”。在当前 SWE-bench Verified（Top-20 已挤在 `74.4–79.2%`）和 Terminal-Bench 2.0（`71.9–84.7%`）高分段，存在明显的题库难度天花板压缩效应——若一个强模型在某 Harness 下原本就逼近 85%，换成另一个 Harness 的百分点增量自然受压，这种由于尺度非线性造成的“假交互”（removable interaction），如果同时用 logistic / Bradley-Terry 或 logit 尺度重算 Table 5，可能会给出更稳健或方向略有不同的诊断。
2. **“干净方阵归零”部分源于平台元数据字段缺失，而非证明实际运行全不干净（Missing Metadata $\ne$ Dirty Execution）**：Table 1 中协议筛选最后一步骤降到 `0/17` 与 `0/13`，主要卡在榜单快照根本没有强制采集 Harness 版本字符串、重试策略或 Token 预算字段，以及部分投稿采用 `stable` 浮动标签。虽然这恰恰印证了榜单设计缺陷（读者无法验证），但不能反向等同于“所有看似可比的组合实际上都跑错了协议”——比如 SWE-bench 上同一团队同日提交的配对（如 Table 6 中 `Sonar / mini` 的 `B1` 与 `B2` 同为 `26-02-17`）很可能本身是干净的，只是缺公开字段自证清白。
3. **MILP“最小 5/3 次补测”在“跨期复用历史格子”假设下与全文核心警示存在张力**：Table 3 将复用历史提交只需 `5` 和 `3` 次 run 作为主要亮点（摘要和结论反复强调“missing evidence is cheap to add”），但前文 Sec 3 与 Sec 4 刚刚用 `0/17` 和 EPAM `−19.0 pp` 论证过：历史提交普遍缺乏版本与预算记录且相隔数月，“用新跑的 5 次去拼半年前的旧分数”仍然只能得到**混合方阵（mixed square）**，依然过不了作者自己设定的 30 天与版本一致屏幕。因此真正具备方法学价值的应当是底部的 **`28 / 20` 次同协议全重跑设计**，把 `5 / 3` 仅视作“最低限度的图连通性补丁”更合适。
4. **未进一步探讨“非随机缺失（MNAR）”与厂商选择性披露偏倚对现有对比样本的扭曲**：榜单上的方阵之所以存在，往往是厂商主动愿意公开其模型在第三方框架或自家框架下的好成绩（“只提交好看的格子”）。Appendix C 与 Table 5 中在同一个规范单元格有重复提交时取“最高显示得分（highest displayed score）”，这本身就引入了选择性极大值偏倚；而在讨论 $\text{SE}^2(k) = a + b/k$ 时，4 个 Terminal-Bench 样本块中有 3 个共享同一批 89 题与模型（仅 2 个线性独立），由此拟合出的 $\sqrt{a} = 3.375\text{ pp}$ 作为通用 MDE 基准其代表性也仍受制于该局部子图的题目特征。
5. **将多模型系统完全排除出交互审计虽在单模型框架下合理，却遗漏了当前榜单最主流的“路由/多模型编排 Harness”**：SWE-bench Top-20 中已有 7/20（超三分之一）属于多模型系统，把它们视作整体黑盒系统虽合乎逻辑，但读者同样关心“在编排 Harness 中将子任务 A 从模型 X 替换为模型 Y 的边际/交互收益”，这已超出现行静态单标签 2×2 审计的表达能力，需要未来在子调用（sub-agent / router）层面重新定义节点。

---

## BibTeX

```bibtex
@article{tan2026coding,
  title={Can Coding-Agent Leaderboards Tell Whether a Harness Advantage Is Model-Specific? An Audit of Terminal-Bench and SWE-bench},
  author={Tan, Yuanyuan and Jia, Yingxin and Zhu, Youwen and Han, Weijia and Wang, Shijin and He, Jinming},
  journal={arXiv preprint arXiv:2612.00693},
  year={2026},
  url={https://arxiv.org/abs/2612.00693}
}
```
