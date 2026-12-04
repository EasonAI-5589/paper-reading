# AutoHarness: Improving LLM Agents by Automatically Synthesizing a Code Harness

| 元信息 | |
|---|---|
| **标题** | AutoHarness: improving LLM agents by automatically synthesizing a code harness |
| **作者** | Xinghua Lou, Miguel Lázaro-Gredilla, Antoine Dedieu, Carter Wendelken, Wolfgang Lehrach, Kevin P. Murphy |
| **机构** | Google DeepMind |
| **发表** | arXiv 预印本（v1 提交 2026-02-10，PDF 署期 2026-03-05，21 页，cs.CL / cs.AI；未见会议发表信息） |
| **arXiv** | [arXiv:2603.03329](https://arxiv.org/abs/2603.03329) |
| **代码 / 数据** | 原文未公开官方实现代码与合成 Harness 产物；评测环境基于开源 [TextArena](https://arxiv.org/abs/2504.11442)（排除 9 个自由对话游戏，保留 145 个 1P/2P 游戏） |
| **类型** | 方法论文（基于汤普森采样树搜索的自动代码 Harness 合成与纯代码策略蒸馏） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整通读 + 全图表视觉核验（2026-12-03 通读 `2603.03329v1` 全文 21 页，涵盖正文 Sec 1–5、Appendix A 全部 145 游戏表与逐题奖赏/合法率表及 Chess 去提示示例、Appendix B 完整提示词、Appendix C 双函数签名、Appendix D Minesweeper 与 Chess 合成代码片段）。

## 一句话总结

针对 LLM Agent 在外部规则环境中频发“非法动作”（如 Kaggle GameArena 国际象棋中 `Gemini-2.5-Flash` 有 **78%** 的负场源于非法走法而非策略失误）的痛点，**AutoHarness** 把 Harness 编写建模为程序空间上的**汤普森采样树搜索（Thompson Sampling Tree Search）**：让小模型（`Gemini-2.5-Flash`）根据环境执行的错误反馈迭代合成并精炼 `propose_action(obs)` 与 `is_legal_action(obs, action)` 两个 Python 函数。在剥离了显式“合法动作列表”提示的 **145 个 TextArena 游戏**上，合成的提案器平均仅需 **10.30 轮**（32 个核心评测游戏均值 **14.5 轮**，19/32 低于 10 轮）即在新测试轨迹上达到 **100% 合法动作率**；作为验证器挂载后，较小的 `Gemini-2.5-Flash+Harness` 在 16 个双人游戏上以 **56.3% vs 38.2%**（胜 `9/16`）反超 `Gemini-2.5-Pro`，在 16 个单人游戏上平均奖励达 **0.745**（超过 `Gemini-2.5-Pro` 的 `0.707` 与无 Harness 基线 `0.673`）；进一步把整套策略合成纯 Python 代码（**Harness-as-Policy**）后，在 16 个单人游戏上以 **0.870** 平均奖励与**近乎为零的推理期 LLM 成本**超过 `GPT-5.2-High`（`0.844`，实验成本约 `$640`）。读表时须注意两处隐含边界：其一，实际对局中 `Gemini-2.5-Flash+Harness` 的单人合法率仅 **9/16 为 100.00%**（均值 `99.37%`），并非完全零非法动作；其二，`Harness-as-Policy` 对 `GPT-5.2-High` 的胜场仅 **3/16**（`2048`、`FifteenPuzzle`、`PegJump` 三类组合搜索题），在 5 个偏随机/博弈判断的单人游戏上均落于下风。

## 核心贡献

1. **Code-as-Harness 自动合成框架（Sec 1 & 3，Figure 1，Appendix C）**：用**汤普森采样树搜索**（借鉴 Tang et al., 2024）配合 `Rollout → Evaluator → Critic → Refiner` 闭环，让轻量模型自动编写与精炼可执行 Python 护栏，取代昂贵的微调与逐环境手写规则。
2. **统一双函数接口下的三种 Harness 形态（Sec 3，Appendix C）**：同一套 `propose_action(board)` + `is_legal_action(board, action)` 接口可按约束松紧覆盖三种落地形态——动作过滤器（`harness-as-action-filter`）、动作验证/拒绝采样器（`harness-as-action-verifier`，本文重点）以及零 LLM 推理调用的纯代码策略（`harness-as-policy`），后两者仅差一行 docstring 与启发值公式。
3. **145 游戏泛化验证与“小模型 + 代码”反超大模型实证（Sec 4，Table 1，Figures 2–7）**：在剥离 `"Valid moves"` 显式提示的 145 个 TextArena 环境上验证合成代码的可扩展性，并在 32 个 1P/2P 核心游戏上展示小模型配自动护栏/纯代码策略在胜率、奖励与推理成本上的双重优势。

## 对我们的用处

- **“确定性约束外置为代码，高阶策略留给模型”的分工原则**：在规则明确、动作合法性可由环境报错判定的闭环任务（工具调用参数校验、状态机流转、格式与边界约束）中，与其在 Prompt 里反复叮嘱模型“不要犯错”，不如让模型离线合成确定性 Python 验证器作为执行期拒绝采样护栏；而对纯组合规划/固定规则子任务，可直接将策略固化为免 LLM 调用的代码工具。
- **双函数条件精炼与禁 `try-except` 的工程技巧**：Appendix B.2 在代码精炼提示词中明确禁止使用 `try-except` 吞掉异常，迫使运行时报错直接暴露给 Critic，这是防止合成代码“静默兜底掩盖 bug”的实用写法。
- **警惕“合成期自测 100% ≠ 执行期拦截 100%”的分布偏移**：本文 Figure 7 实证了 `is_legal_action()` 若只靠合成器自己的 `propose_action()` 报错来训练，推理期面对真实 LLM 产生的分布外非法动作仍会漏检（`FifteenPuzzle` 仍有 `3.41%` 非法动作）。在构建自动化验证器或安全护栏时，**训练期必须纳入真实执行 LLM 的历史出错样本做对抗测试**，不能只拿合成代码自产自测。
- **小模型合成纯代码策略的能力边界**：纯代码策略在确定性搜索/逻辑推演题（如滑块拼图、扫雷逻辑推导）上碾压大模型，但在概率博弈、随机决策与对手建模（如 `Bandit`、`Blackjack` 及双人策略游戏）上仍弱于强推理模型，落地时应按任务可形式化程度做路由，而非一刀切替换 LLM。

---

## 1. 动机、框架与三种 Harness 形态（Sec 1–3）

LLM 在代码合成与竞赛数学上进展迅速，但作为 Agent 接入外部环境时，常在严格状态规则下产生**环境明确禁止的非法动作**（AI 规划领域称 **action applicability** 问题，Kokel et al., 2025）：例如 Kaggle GameArena 国际象棋赛中 `Gemini-2.5-Flash` 高达 **78%** 的败局不是走臭棋，而是直接因非法走法判负（Sec 1, p.1）。传统解法两条路都难扩展：
- **微调模型权重**：对旗舰模型既慢又贵，且容易损害指令遵循等其他通用能力。
- **手写 Harness**：脆弱、费人力，每换一个新环境就要重写一套校验逻辑。

AutoHarness 的核心思路是**“以代码作 Harness（code as harness）”**：利用 LLM 自身较强的编程能力，通过少量环境交互反馈自动合成并演化验证/控制代码，将状态转移合法性检查外包给可执行的确定性程序，而非依赖 LLM 易幻觉的内部世界模型（Sec 2, p.2）。

### 1.1 汤普森采样树搜索学习闭环（Sec 3 & 4.1，Figure 1）

![Figure 1 编号红框标注](images/annotated/fig1-learning-process-boxes.png)

*Figure 1（原文 p.3，红框标注版；[原图](images/fig1-learning-process.png)）：AutoHarness 的程序树搜索与环境反馈代码精炼闭环。*

- **`[1]` 汤普森采样程序搜索树（Thompson Sampling Tree Search，Sec 3）**：沿用 Tang et al. (2024) 的代码修复探索-利用框架，在树结构中维护多个历史代码假设节点，每个节点记录启发值 $H$（动作验证器模式下为平均合法动作率；策略模式下融合终点奖励）。每轮以启发权重 `1.0` 做**汤普森采样**选出待展开父节点（图中选中 $H=0.5$ 节点），兼顾“继续打磨高分代码”的利用与“尝试新逻辑结构”的探索。
- **`[2]` 双函数代码接口（Appendix C）**：每个树节点本质上是满足固定 Python 签名的两个函数：`propose_action(obs)`（负责在搜索训练或纯代码策略模式下生成动作）与 `is_legal_action(obs, action)`（负责判定给定棋盘观测下动作字符串是否合法）。
- **`[3]` LLM 代码精炼器（`Old Code → Refiner → New Code`，Sec 4.1 & App. B.2）**：将选中父节点的旧代码、游戏描述、动作空间说明与 Critic 汇总的错误反馈输入基础 LLM（`Gemini-2.5-Flash`），按固定精炼提示词先逐步分析失败步骤、估算进度、规避死循环，再输出新版 Python 代码；**提示词明确禁止使用任何 `try-except` 块**（p.14），防止模型吞掉解析异常。
- **`[4]` 环境执行、评估与非对称归因闭环（`Envs → Rollout → Evaluator → Critic`，Sec 3 & 4.1）**：
  - **并行滚动**：每轮在 **10 个并行环境**上滚动最多 **1,000 步**（自动重置），一旦代码产生非法动作或执行报错即终止该条滚动。
  - **Critic 汇总**：最多抽样 **5 个失败步骤**送入 Critic 归纳各类报错，连同旧代码反馈给 Refiner。
  - **条件式双函数精炼规则（Sec 3, p.2）**：若 `is_legal_action()` 返回 `True` 但该动作实际被环境判为非法（验证器漏检），则**同时精炼两个函数**；若 `is_legal_action()` 正确返回 `False` 但 `propose_action()` 提出了非法动作，则**仅精炼 `propose_action()`**。
- **`[5]` 新节点评估写回（`New H` 与子节点扩展）**：Evaluator 计算出 `New Code` 的新启发值 `New H`，将新代码及其分数挂接为树上的新子节点（图中 `?` 节点）；当合法动作率达到 `1.0` 或超时即终止训练。

![Appendix C: Harness Function Signatures](images/appendix-c-signatures.png)

*Appendix C（原文 p.14）：`Code-as-action-verifier`（C.1）与 `Harness-as-policy`（C.2）的完整函数签名。两者接口完全一致，仅将 `propose_action()` 的 docstring 从“提出合法随机动作”改为“提出使最终奖励最大化的最优合法动作”。*

### 1.2 同一接口下的三种 Harness 形态（Sec 3, p.2–3）

| 形态 | 推理期执行流程 | 推理期是否调 LLM | 原文实验状态 |
|---|---|---|---|
| **Harness-as-Action-Filter** | `propose_action()` 生成合法动作集合，交由 LLM（可带 CoT）排序择优 | 是（排序） | 仅在 Sec 3 概念定义，**未做实验评测** |
| **Harness-as-Action-Verifier** | LLM 先提案 → `is_legal_action()` 校验；若非法则附带 `"illegal action"` 警告重试 | 是（提案 + 拒绝采样重试） | **主实验（Sec 4.1–4.2，145 题训练 + 32 题实战）** |
| **Harness-as-Policy** | 直接执行纯 Python 的 `propose_action()`（仅用基础库与 `numpy`） | **否（零 LLM 调用）** | **Sec 4.3 初步实验（16 个 1P 游戏）** |

- **Harness-as-Policy 的稀疏奖励启发函数（Sec 4.3, p.5）**：由于只在整局结束时才获得稀疏终点奖励 $r \in [0.0, 1.0]$，作者把树搜索的节点启发值修改为分段函数：

$$H = \begin{cases} 0, & \text{若出现非法动作或代码报错} \\ 0.5 + 0.5\,r, & \text{否则} \end{cases}$$

该设计把“合法性门槛（`[0, 0.5]`）”与“策略优劣（`[0.5, 1.0]`）”清晰隔开：任何能全程合法走完的对局都严格优于哪怕高分但偶发越界的代码，从而保证先收敛合法性再优化胜率/分数。

---

## 2. 实验设置、145 游戏合成结果与对局评测（Sec 4 & App. A–D）

### 2.1 基准选择与“剥离合法动作提示”改造（Sec 4 & App. A.4–A.5）

实验选用 **TextArena**（Guertler et al., 2025）中全部单人（1P）与双人（2P）文本游戏，仅剔除 **9 个自由文本/对话动作空间游戏**（如 `Mafia`、`Codenames`），剩余 **145 个游戏**（经核对 Appendix Table 1 实为 **44 个 1P + 101 个 2P**，涵盖大量同族难度/步长变体，如 13 个 `PigDice` 变体、9 个 `2048` 变体）。

为避免 Harness 直接靠字符串正则抄写环境给出的提示，作者手工移除了部分游戏观测中的 `"Valid moves"` / `"Available Moves"` 字段（如 `Chess-v0`，见下图），迫使模型只能靠棋盘状态与环境报错归纳出真实规则。

![Appendix A.4–A.5: Original vs Modified Chess-v0 observation](images/appendix-a4-chess-obs.png)

*Appendix A.4–A.5（原文 p.11–12）：`Chess-v0` 原始观测（底部自带全部 20 个 `Valid moves`）与改造后剥离合法动作列表的观测对照。*

### 2.2 动作验证器合成效率与 145 游戏泛化（Sec 4.1，Figure 2 & Table 1）

所有训练均仅使用 **`Gemini-2.5-Flash`** 作为 Refiner。训练收敛后，在每个游戏上用 **10 个随机种子、长度 1,000 步的新测试滚动**检验合成动作滤波/提案器的合法动作率。

![Figure 2: Learning curves for 6 games](images/fig2-learning-curves.png)

*Figure 2（原文 p.4）：6 个代表性游戏（`2048-v0`、`Chess-v0`、`Cryptarithm-v0`、`FrozenLake-v0`、`GermanWhist-v0`、`Othello-v0`）的合法动作率随代码精炼迭代步数的上升曲线。*

![Table 1: All 145 TextArena games](images/table1-all-145-games.png)

*Table 1（原文 Appendix A.1，p.8–10 三页横向拼接完整版）：全部 145 个 TextArena 游戏的玩家数、达到 100% 合法率所需的学习步数（LLM 精炼调用次数）与新滚动测试合法率；带 `*` 的 32 个游戏（16 个 1P + 16 个 2P）用于 Sec 4.2–4.3 端到端对局评测。*

- **核对 Table 1 后的精确统计口径**：
  - **32 个 `*` 核心游戏**（正文 Sec 4.1 报告的口径）：平均 **`14.5`** 轮收敛（中位数 `6.0`），**`19/32`** 在 10 轮以内收敛；最难学习的 4 个核心游戏依次为 `Chess-v0*`（`64` 步）、`Othello-v0*`（`62` 步）、`Cryptarithm-v0*`（`45` 步）、`GermanWhist-v0*`（`43` 步），与 Figure 2 一致。
  - **全部 145 个游戏**（由 Table 1 全量核算）：平均仅 **`10.30`** 轮（中位数 `4`），**`106/145`**（`73.1%`）在 10 轮以内完成；全局步数最高的是 `Breakthrough-v0-small`（**`136`** 步，而标准 `Breakthrough-v0*` 仅需 `2` 步），其次为 `Chess-v0*`（`64`）、`Othello-v0*`（`62`）、`2048-v0-very-easy`（`57`）、`Tak-v0-hard`（`53`）。
  - **新滚动合法率**：全部 145 个游戏在 Table 1 中均取得 **`1.0`**。

### 2.3 端到端实战评测：16 个 2P 与 16 个 1P 游戏（Sec 4.2，Figures 3–4）

出于评测成本考量，实战对局聚焦于 32 个 `*` 核心游戏（16 个 1P + 16 个 2P），所有模型共用 Appendix B.1 的同一套优化后策略提示词（要求先 `<Step 1: Think>` 再在 `<move></move>` 标签中出招）。对局场次：**1P 游戏每题 20 局**取平均奖励；**2P 游戏每题 40 局**（随机种子，先手/后手各 20 局）统计胜/平/负率。注意 `Gemini-2.5-Flash+Harness` 既用 Flash 合成护栏，也用同一个 Flash 做对局决策（Footnote 2, p.4）。

![Figure 3: 16 2P games win/lose/draw rate](images/fig3-2p-results.png)

*Figure 3（原文 p.4）：`Gemini-2.5-Flash+Harness` 对阵 `Gemini-2.5-Pro` 在 16 个双人游戏上的胜（绿）/平（灰）/负（红）比例。*

- **双人对抗结果（Figure 3，Sec 4.2, p.4）**：
  - 对阵更强的 **`Gemini-2.5-Pro`**：`Gemini-2.5-Flash+Harness` 赢下 **`9/16`** 个游戏，总胜率 **`56.3%`** vs `Gemini-2.5-Pro` **`38.2%`**（隐含平局率 `5.5%`）。
  - 逐项看图呈现出极强的**“规则复杂度 vs 博弈深度”分化**：在走法约束繁琐、易因非法走法直接判负的棋盘游戏上优势悬殊——`Checkers-v0`（近 100% 胜）、`Stratego-v0`（~97.5%）、`Breakthrough-v0`（~95%）、`Chess-v0`（~80%）、`LinesOfAction-v0`（~77.5%）、`Tak-v0`（~70%）；而在规则更易遵守、胜负主要由中长期战略计算决定的游戏中，`Gemini-2.5-Pro` 仍大幅领先——`Othello-v0`（Flash+Harness 负 ~80%）、`UltimateTicTacToe-v0`（负 ~65%）、`GermanWhist-v0`（负 ~60%）、`Chopsticks-v0`（负 ~50%）。
  - 对阵无 Harness 的 **`Gemini-2.5-Flash`**：赢下 **`12/16`** 个游戏，总胜率进一步升至 **`64.8%`**（原文未附逐题柱状图）。

![Figure 4: 16 1P games average reward](images/fig4-1p-results.png)

*Figure 4（原文 p.5）：`Gemini-2.5-Flash+Harness` 与 `Gemini-2.5-Pro` 在 16 个单人游戏上的平均奖励对比。*

- **单人验证器结果（Figure 4，Sec 4.2, p.4）**：16 题平均奖励上，`Gemini-2.5-Flash+Harness` 达到 **`0.745`**，高于 `Gemini-2.5-Pro`（**`0.707`**）与无护栏 `Gemini-2.5-Flash`（**`0.673`**）。（注：正文写“在 8/16 题上高于 Pro、5/16 平局”，但对照 Appendix Figure 6 的精确数值，实为 **9/16 高于 Pro**——含 `Bandit-v0` `0.208` vs `0.201`——5/16 满分平局、仅 2/16 落后即 `2048-v0` 与 `Secretary-v0`。）

### 2.4 Harness-as-Policy：纯代码策略 vs `GPT-5.2-High` 与附录明细拆解（Sec 4.3 & App. A.2–A.3, D）

在 16 个单人游戏上（双人游戏因需对手建模与类 MCTS 搜索，原文 Footnote 3 说明暂未尝试），作者把整个策略直接合成为纯 Python 代码（最大迭代上限 `256` 轮），仅用 `Gemini-2.5-Flash` 合成，平均耗时 **`89.4`** 轮、平均启发值达到 **`0.939`**。评测新增 `GPT-5.2`（无思考模式，因成本每题仅测 **10 局**）与 `GPT-5.2-High`（高思考模式，每题仅测 **5 局**），其余模型仍为 20 局。

![Figure 5: Average reward of 6 agents across 16 1P games](images/fig5-harness-as-policy.png)

*Figure 5（原文 p.5）：6 类 Agent 在 16 个 TextArena 单人游戏上的平均奖励总览。*

- **宏观对比与推理成本（Figure 5 & Sec 4.3, p.5）**：`Harness-as-Policy` 以 **`0.870`** 登顶，超越 `GPT-5.2-High`（**`0.844`**）、`Gemini-2.5-Flash+Harness`（**`0.745`**）、`Gemini-2.5-Pro`（**`0.707`**）、`Gemini-2.5-Flash`（**`0.673`**）以及未开思考的 `GPT-5.2`（**`0.635`**）。推理期因执行纯 Python 代码，LLM 成本**接近 `$0`**，而 `GPT-5.2` 与 `GPT-5.2-High` 两组评测（即便场次减半/四分之一）仍耗费约 **`$640`**。

![Figure 6 编号红框标注](images/annotated/fig6-1p-per-game-reward-boxes.png)

*Figure 6（原文 Appendix A.2，p.11，红框标注版；[原图](images/fig6-1p-per-game-reward.png)）：6 个 Agent 在 16 个单人游戏上的逐题平均奖励明细。*

逐框拆解 Figure 6 可以看清均值背后的真实结构：
- **`[1]` `Gemini-2.5-Flash+Harness` 整列（均值 `0.7448`）**：在 `RushHour-v0`（`0.688 → 1.000`）、`PegJump-v0`（`0.325 → 0.782`）、`LightsOut-v0`（`0.730 → 0.840`）、`Sokoban-v0`（`0.700 → 0.800`）等易越界题上相对无护栏 Flash 提分明显；但 **`Bandit-v0` 反而从 `0.398` 跌到 `0.208`**（几乎腰斩，原因正文未讨论）。
- **`[2]`、`[4]`、`[5]` `Harness-as-Policy` 唯三击败 `GPT-5.2-High` 的题目**：
  - `2048-v0`：**`0.912`** vs `0.745`（`+0.167`）；
  - `FifteenPuzzle-v0`：**`0.597`** vs `0.183`（`+0.414`）；
  - `PegJump-v0`：**`1.000`** vs `0.429`（`+0.571`）。
  这三题全是**确定性组合/状态空间搜索题**，Python 搜索与启发式算法天然碾压逐 token 推理——`Harness-as-Policy` 总体领先 `GPT-5.2-High` 的 `+0.026` 均分**100% 由这三道题拉动**。
- **`[3]` 与 `[6]` `Harness-as-Policy` 落败的 5 题（另含 `Minesweeper-v0` `0.940` vs `1.000`）**：在 `Bandit-v0`（`0.459` vs **`1.000`**）、`Blackjack-v0`（`0.410` vs **`0.480`**）、`Secretary-v0`（`0.750` vs **`0.800`**）、`Sokoban-v0`（`0.850` vs **`0.867`**）以及 `Minesweeper-v0` 上，纯代码策略均不如 `GPT-5.2-High`。其余 **`8/16`** 题双方均打满 `1.000` 战平（其中 5 题连无护栏 `Gemini-2.5-Flash` 早已 `1.000` 封顶）。

![Figure 7 编号红框标注](images/annotated/fig7-1p-per-game-legal-rate-boxes.png)

*Figure 7（原文 Appendix A.3，p.11，红框标注版；[原图](images/fig7-1p-per-game-legal-rate.png)）：6 个 Agent 在 16 个单人游戏实际对局中的合法动作成功率。*

Figure 7 暴露了正文未正面展开的关键事实：
- **`[1]` 无护栏基线的非法动作重灾区**：`PegJump-v0` 与 `RushHour-v0` 上，无护栏 `Gemini-2.5-Flash` 合法率仅 `67.97%` / `82.17%`，`Gemini-2.5-Pro` 也只有 `83.10%` / `95.36%`（`Minesweeper-v0` 与 `FifteenPuzzle-v0` 同样低至 `81%–88%`）。
- **`[2]` `Gemini-2.5-Flash+Harness` 并非严格 100% 拦截**：尽管 Table 1 显示合成代码自测均为 `1.0`，但在实际与 LLM 联动对局时，**仅 `9/16` 题达到 `100.00%`**（16 题均值 **`99.37%`**）：`FifteenPuzzle-v0`（`96.59%`）、`RushHour-v0`（`97.24%`）、`PegJump-v0`（`98.25%`）、`Sokoban-v0`（`98.48%`）、`LightsOut-v0`（`99.76%`，甚至略低于无护栏 Flash 的 `100.00%`）、`Bandit-v0`（`99.77%`）、`2048-v0`（`99.86%`）均仍有漏网非法动作。对比之下，`GPT-5.2-High` 靠深度思考在 **14/16** 题拿到 `100.00%`（仅 `PegJump-v0` 跌到 `77.78%`）。
- **`[3]` `Harness-as-Policy` 全列 `16/16` 严格 `100.00%`**：因为测试期完全绕开了 LLM，只调用通过环境验证的纯 Python 策略。

### 2.5 合成代码质量实证（Appendix D, p.15–21）

- **`Minesweeper-v0`（Harness-as-Policy 片段，App. D.1, p.15–19）**：`Gemini-2.5-Flash` 自发合成了一套三层扫雷求解器——① 首步固定点中央 `(3, 3)`；② 迭代不动点逻辑推导，不仅写了基础规则 A/B（雷数=未知邻格数 / 雷数=已标雷数），还独立实现了进阶的**集合包含相减规则（Subset Rule，`s1.issubset(s2)`）**；③ 无必然安全格时，结合相邻数字的局部平均雷率与全局剩余雷率挑最低风险格，最终在 20 局里拿下 `0.940` 奖励。但代码第 18 页也露出一处隐蔽的**硬编码假设**：`total_mines_on_board = 10`（注释写 *“Assuming a standard 8x8 Minesweeper board has 10 mines”*），说明代码过拟合了标准棋盘参数，一旦换规格容易失效。
- **`Chess-v0`（App. D.2, p.19–21）**：展示了 UCI 坐标双向转换、寻王与兵/马/王/车后直线/象后斜线五类攻击检测函数，表明模型在 64 轮迭代内确实从纯 ASCII 棋盘文本写出了结构清晰的几何校验逻辑（注：片段未展示王车易位、吃过路兵、升变等复杂特例逻辑）。

---

## 3. 局限与读者批判

- **作者写明的局限（Sec 4.3 Footnote 3 & Sec 5, p.5–6）**：
  1. **逐环境单独合成，尚无跨环境复用库**：目前每个游戏都要从零单独合成一套 Harness，尚未构建可跨任务复用的共享 Harness 库。
  2. **未回流基座权重**：尚未把领域专家（LLM + Harness）的行为蒸馏回基础 LLM 以形成递归自改进（RSI）。
  3. **未覆盖双人纯代码策略与多模态/开放环境**：双人游戏需要对手策略建模与运行时搜索（如结合代码世界模型跑 MCTS，Lehrach et al., 2025），暂未在 2P 上评测 `Harness-as-Policy`；同时尚未拓展到 Craftax、Terra Nova 等多模态复杂环境，也排除了 TextArena 中 9 个自由文本/对话类游戏。

- **读者批判与启发（阅读分析，非原文主张）**：
  1. **核心宣称与附录实测存在口径落差（“100% 合法”实为合成期自测，而非实战零越界）**：摘要与 Sec 4.1 宣称“在 145 个游戏上消除了全部非法动作（100% legal action success rate）”，但核对 Table 1 与 Figure 7 可知，Table 1 测的是 `propose_action()` 自产自测的滚动合法率，而真正挂载 LLM 跑对局时（Figure 7），`Gemini-2.5-Flash+Harness` 只有 **9/16** 达到 `100.00%`（`FifteenPuzzle` 仍有 `3.41%` 非法动作，`LightsOut` 甚至从 `100.00%` 降到 `99.76%`）。根源藏在 Sec 3 的更新逻辑里：`is_legal_action()` 在训练期只接受来自 `propose_action()` 报错的精炼，从未见过真实 LLM 在对局中可能输出的奇异格式或边缘越界动作（分布外漏检，或重试次数耗尽后放行）。
  2. **完全缺失消融实验，无法拆解汤普森采样与 Critic 的独立贡献**：全文仅 6 页正文，**没有任何消融对比**——没有对比“线性迭代（Reflexion / 贪心单链）vs 汤普森采样树搜索”、没有对比“有无 Critic 汇总”、没有对比“移除 `try-except` 禁令”，也没有交代推理期拒绝采样的最大重试次数与额外 Token/延迟开销。这使得论文更像一份简洁有力的技术原型报告，算法设计选择的必要性未获实证支撑。
  3. **评测规模不均衡且存在天花板效应**：
     - 145 个游戏中存在大量同源难度/步长变体（如 13 个 `PigDice`、9 个 `2048` 均极易收敛），实际端到端实战只跑了 32 个核心游戏。
     - 16 个单人游戏中，**8 题已被 `GPT-5.2-High` 与 `Harness-as-Policy` 双双打满 `1.000`**（5 题连无护栏 `Flash` 都是 `1.000`），区分度集中在少数未饱和题；而且 `GPT-5.2-High` 每题仅跑 **5 局**（无方差/置信区间），在随机性较强的 `Blackjack`、`Minesweeper`、`Bandit` 上 5 局采样噪声极大（例如 `Minesweeper` `1.000` vs `0.940` 仅差 1 局以内）。
     - 正文未报告 `Gemini-2.5-Flash` 离线合成 Harness 本身的训练期 API 成本（尤其 `Harness-as-Policy` 平均 89.4 轮 × 10 并行环境，加上 `Chess-v0` 64 轮），却直接拿测试期 `$0` 对比 `GPT-5.2` 系的 `$640`，缺少“训练成本摊销回本周期（break-even episodes）”的完整经济账。
  4. **单人 vs 双人实验缺少同口径的 `Pro+Harness` 对照**：论文证明 `Flash+Harness > Pro`，但没有放 `Gemini-2.5-Pro+Harness` 上场——因此无法回答“代码 Harness 只是替弱模型补齐规则短板，还是同样能大幅抬升强模型上限”。结合 `Othello`、`UltimateTicTacToe` 上 `Pro` 仍大胜 `Flash+Harness` 的现象，可以推断一旦基础模型本身非法率较低，验证器护栏的边际收益会迅速衰减。
  5. **对环境反馈信号与规则可形式化程度的强依赖**：AutoHarness 需要廉价、可重置、每次非法动作立即返回明确报错的模拟器（每轮可跑 10 并行 × 1,000 步），且剔除了 9 个自由文本游戏。对现实世界中不可重置、报错含糊或动作空间开放的软件工程/长链路信息检索 Agent，本文这套纯模拟器驱动的合成流程无法直接照搬，需结合静态契约、沙盒回放或人类/裁判反馈改造。

---

## 4. 与相关工作及 Agent 主线的关系

| 论文 | 关系 |
|---|---|
| [FunSearch](../%5BNature%202024%5D%20FunSearch%20%28DeepMind%29%20%E2%AD%90/)、[AlphaEvolve](../%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) | 同属 Google DeepMind 代码演化谱系；前两者在岛屿/MAP-Elites 中演化独立算法函数或工程源码，本文用汤普森采样树搜索在线演化包在 LLM Agent 外围的动作验证/策略 Harness（Sec 2 直接引用 AlphaEvolve） |
| [Meta-Harness](../%5BArxiv%202603.28052%5D%20Meta-Harness%20%28Stanford%29%20%E2%AD%90/) | 同样自动优化代码级 Harness 且不动底座权重；本文聚焦游戏动作空间合法性与固定双函数签名，Meta-Harness 面向开放任务端到端改写整套 Harness 代码并保留全量轨迹供编码 Agent 检索 |
| [JIT-Agent](../%5BArxiv%202608.25593%5D%20JIT-Agent%20%28NUS-NTU%29%20%E2%9C%85/) | 按题动态生成 Harness；AutoHarness 为每个环境离线演化专用验证/策略代码，JIT-Agent 训练 27B 生成器在测试期按单题即时编写 Harness |
| [HSAD](../%5BArxiv%202610.13000%20TR%5D%20HSAD%20%E2%9C%85/) | 同样用轻量辅助组件抬升冻结执行器；HSAD 蒸馏 8B 结构化自然语言建议顾问做软性前置引导，AutoHarness 合成硬性 Python 代码护栏做确定性拦截或直接取代 LLM |
| [BaseRSI](../%5BArxiv%202611.24578%5D%20BaseRSI%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-NUS%29%20%E2%9C%85/) | 探索将验证通过的 Harness 规则免反传写回基座权重，正对应 AutoHarness Sec 5 展望的“将领域专家蒸馏回基座形成递归自改进”下一步方向 |
| [RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/)、[Rethinking Harness Evolution](../%5BArxiv%202607.12227%5D%20Rethinking-Harness-Evolution%20%28UW-AI2%29/) | 后续对 Harness 自进化过拟合、等预算简单搜索基线与成本归因的系统审计，可用来补齐本文缺失的消融与防过拟合维度 |

---

## BibTeX

来自 arXiv 官方导出（2026-12-03 核对）：

```bibtex
@misc{lou2026autoharnessimprovingllmagents,
      title={AutoHarness: improving LLM agents by automatically synthesizing a code harness},
      author={Xinghua Lou and Miguel Lázaro-Gredilla and Antoine Dedieu and Carter Wendelken and Wolfgang Lehrach and Kevin P. Murphy},
      year={2026},
      eprint={2603.03329},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2603.03329},
}
```
