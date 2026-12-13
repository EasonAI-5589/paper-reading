# AOrchestra: Automating Sub-Agent Creation for Agentic Orchestration

| 元信息 | |
|---|---|
| **标题** | AOrchestra: Automating Sub-Agent Creation for Agentic Orchestration |
| **作者** | Jianhao Ruan\*, Zhihao Xu\*, Yiran Peng, Fashen Ren, Zhaoyang Yu, Xinbing Liang, Jinyu Xiang, Yongru Chen, Bang Liu, Chenglin Wu, Yuyu Luo, Jiayi Zhang（\* 共同一作；arXiv v1 作者表为 11 人，无 Yongru Chen，v2 起补入） |
| **机构** | DeepWisdom；HKUST(GZ)；中国人民大学；华东师范大学；Université de Montréal & Mila |
| **发表** | ICML 2026，PMLR 306:106017–106040（[PMLR 页面](https://proceedings.mlr.press/v306/ruan26e.html)；[ICML 2026 poster 页](https://icml.cc/virtual/2026/poster/65930)） |
| **arXiv** | [2602.03786](https://arxiv.org/abs/2602.03786)：v1 2026-02-03，v2 2026-02-07（26 页） |
| **代码** | [FoundationAgents/AOrchestra](https://github.com/FoundationAgents/AOrchestra)，Apache-2.0；本文核对 commit `14a1a2051d`（2026-03-18 UTC，2026-12-14 经 GitHub API 确认仍是 `main` 最新 commit） |
| **类型** | 系统 / 方法论文：按步动态创建子代理的编排框架，附 SFT 与 ICL 两种编排策略学习 |
| **本文深度** | 通读 arXiv v2 全 26 页与 PMLR 正式版全 24 页，逐词比对 v1/v2/PMLR 三个版本；核对 GAIA / Terminal-Bench / SWE-bench 三条调用链源码；21 张图表及附录截图，8 张编号标注副本 |
| **图表来源** | Ruan 等，[arXiv v2](https://arxiv.org/abs/2602.03786v2) 与 [PMLR 306](https://proceedings.mlr.press/v306/ruan26e.html)。按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 标注来源。图表和清单从 PDF 裁出，跨页内容按阅读顺序衔接，编号与留白由读者添加 |

> **证据层约定**：页码、图表号默认指 arXiv v2；PMLR 正式版有改动的地方单独标注 **[PMLR]**。PMLR 正式版把 v2 的 Figure 4（Pareto 图）改编为 Figure 5，并新增一张案例图作为 Figure 4。凡是只由公开代码推出、论文没有说明的结论，一律标注「代码层」，不当作已发表实验在运行时的事实。

---

## 一句话总结

AOrchestra 把任意（子）代理统一写成四元组 Φ = (Instruction, Context, Tools, Model)。编排器自己不碰环境，每一步只在 `Delegate(Φ)` 和 `Finish(y)` 之间选择，现场合成一个一次性子代理去执行；配 Gemini-3-Flash 时，GAIA / Terminal-Bench 2.0（70 题抽样）/ SWE-bench Verified（100 题抽样）上的 Pass@1 分别为 80.00 / 52.86 / 82.00。但要注意几点：摘要里的「16.28% relative improvement」实际是**绝对百分点**均值，而且计算时用了与 Table 1 不一致的 Figure 1 柱值；成本只报了 GAIA，账单口径漏了若干 LLM 调用；GAIA 评分路径在公开代码里也比仓内基线更宽松。这些都在下文逐项展开。

## 对我们的用处

同一段“继续修复”的指令，可以送到新容器，也可以交给保留了补丁的工作区。研究多轮协作时，应把会话、文件、判分与内部计费分别记录。优先读 §3.2 的四元组、§4.3.1 的上下文消融，再核对代码部分的第 1、3、6 节。

## 核心贡献（作者主张，括号为本文核验状态）

1. **四元组子代理抽象 + 只编排不执行的编排器**（§3.2, Fig 2/3）。这是机制主张，与代码基本一致；但「子代理只看 (I, C)」与实现不符，见 §代码-1。
2. **免训练主结果**：三基准全部领先（§4.2, Table 1, Fig 1）。在同一子代理模型下，Pass@1 有 8/9 格第一；DeepSeek-V3.2 的 SWE 那一格输给 Mini-SWE（76 vs 84）；Pass@3 只有 6/9 格第一（含 1 格并列）。
3. **编排策略可学习**：Qwen3-8B 经 SFT 从 56.97 提到 68.48；ICL 在混合模型池下从 72.12 / \$0.70 提到 75.15，成本降到 \$0.57（v2）或 **\$0.25**（PMLR），两个版本的数字互相矛盾，见 §版本。

---

## 版本差异：v1 → v2 → PMLR（逐词 diff 结果）

**v1 → v2**：只改了作者表（补 Yongru Chen、加共同一作星号）和 Fig 2/3 的排版与拼写（v1 的 "Staic"、"Debuger"、"Specialzation" 等）。**全部数字没有变化。**

**v2 → PMLR 正式版**（2026-05-28 生成的 PDF，24 页）里有实质改动的条目：

| # | 位置 | v2 | PMLR | 影响 |
|---|---|---|---|---|
| 1 | Table 3「Ours (ICL)」Avg. Cost 与 §4.3.2 | 平均 \$0.57 | 平均 \$0.25 | v2 的 Pareto 图把该点画在约 \$0.25。正式版 §1 仍称费用降低 18.5%，按表中 \$0.70 到 \$0.25 计算为 64.3% |
| 2 | §4.2 TB 文字 | "absolute improvement of **64.29** points" | "**18.57** points" | 订正笔误（52.86 − 34.29 = 18.57） |
| 3 | §4.1 Implementation | "a reviewer LLM reviews the execution trace and summarizes" | "Following prior works…, the orchestrator would receive the summary results returned by each sub-agent" | 正文不再点出另设的 reviewer LLM；附录 B.2.4 的摘要 prompt 仍保留；代码里摘要器固定为 Gemini-3-Flash（见 §代码-4） |
| 4 | Figure 4 | 无这个案例 | 首次尝试中展示 `delegate_parallel` 同时发出两个子任务 | 形式化的动作集合与附录 D.1 均未列出该动作，在公开代码 `14a1a20` 中也未找到。仅凭图例不能断言主实验使用了它 |
| 5 | §4.3.2 SFT 段 | "still surpasses Gemini-3-Flash with ReAct"、"+\$0.32 average cost"、"total attempts +56%" | 删去这三处，新增 **Behavior analysis of SFT**：作者自述 SFT 增益**主要来自最终答案的聚合方式**——(i) 子代理没给出明确 finish 时，直接从部分轨迹里抽答案，不再重试；(ii) 不再锚定第一次的答案 | 作者自己把 SFT 收益归因于答案聚合，而不是任务分解或四元组合成，这削弱了 §3.3 关于「SFT 主要蒸馏分解与 (I,C,T) 合成」的表述 |
| 6 | §4.3.2 ICL 段 | 无 | 新增 **Behavior analysis of ICL**：学到的策略 (i) 在提交答案前插入验证步，(ii) 升级到更强模型之前先改写指令、用同价或更便宜的模型重试 | 只有定性描述和两个例子，没有量化 |
| 7 | 附录 C | 含分层统计，列出 10 次尝试的案例 | 更换案例，删去分层统计 | 分层成功率只能在 v2 查到 |
| 8 | §5 Conclusion | "average gain of 16.28% points" | "outperforming… by an average of 16.28% pass@1"，并新增 Impact Statement | 措辞变了，口径问题依旧（见 §数字-1） |
| 9 | 引言中的贡献列表 | 列出 SFT 增益与 ICL 成本降幅 | 贡献列表删去这两处数字 | 18.5% 在正式版仍出现在 §1 的正文段落中 |
| 9 | Appendix E.2 | 框标题 "Cost Table" | 框标题变成 "Learned Agent Instruction"，框里内容仍是价格表 | 排版模板错误 |
| 10 | 参考文献 | 含 LEAD、Text-to-SQL survey、τ-bench、Xu et al. 2026 | 删去这些，新增 AutoWebWorld（Wu et al. 2026）、Scalable environments（Zhang et al. 2026） | 不影响结论 |

**PMLR 没有改的地方**：Table 1、Table 2、Table 4、Fig 1、Pareto 图的数据点，以及「16.28%」「22.13%」「+11.51%」「+3.03%」这几个数字，都与 v2 一致。PMLR 网页的摘要元数据把四元组写成 "(Model, Task, Tools, Context)"，PDF 正文仍是 ⟨Instruction, Context, Tools, Model⟩，以 PDF 为准。

---

## Abstract

- **背景**：长程任务推动了「子代理即工具」（sub-agent-as-tools）的范式。
- **问题**：现有子代理缺少动态抽象，要么是只隔离上下文的线程，要么是需要人工设计的静态角色。
- **做法**：把任意代理建模为 ⟨Instruction, Context, Tools, Model⟩；编排器每一步具体化这个四元组——策划上下文、选择工具和模型、现场创建代理并委派执行。
- **结果**：三基准上配 Gemini-3-Flash，"16.28% relative improvement against the strongest baseline"。这个数字的实际口径见 §数字-1：它是**绝对百分点**的均值，不是相对提升。
- **结论**：原文没有单独的结论句。

## 1 Introduction（pp.1–3）

- **背景**：复杂长程任务需要协作；固定工作流式的多智能体系统（MAS）协调开销大，上下文路由不受控。
- **已有不足**（Fig 2）：(a) 上下文隔离线程，如 THREAD、Context-Folding，能缓解 context rot，但缺少专门化；(b) 静态角色，如 Claude Code subagents、Chain-of-Agents，有专门化但不灵活、依赖人工。
- **本文思路**：按需专门化。工作记忆 (I, C) 与能力 (T, M) 两个轴可组合；编排器只做分解和委派，不直接执行。
- **贡献**：见上文「核心贡献」。

![Figure 1](images/fig1-overall-performance.png)

Figure 1（原文 p.1）：三个分面柱状图（SWE-bench Verified、GAIA、Terminal Bench），每个分面五根柱：Ours、ReAct、OpenHands、Claude Code、Mini-SWE，模型均为 Gemini-3-Flash。关键信息：Ours 的 82.00 / 80.00 / 52.86 与 Table 1 一致。**问题 1**：Terminal Bench 分面里 OpenHands 柱标 **35.96**，Table 1 同一格是 **31.43**（22/70）；35.96 恰好等于 32/89，即 89 题全集的比例（这是推断，论文没有说明）。**问题 2**：GAIA 纵轴从 45 起、TB 纵轴从 25 起，截断的纵轴会在视觉上放大差距。

![Figure 2](images/fig2-subagent-paradigms.png)

Figure 2（原文 p.2）：三栏对比子代理范式，每栏上方有优劣标记，下方是交互示意。关键信息：(c) 把 (a) 的「复制子代理」和 (b) 的「预定义角色」替换成「按 instruction + context + tools + model 现场创建」。

![Figure 2 红框](images/annotated/fig2-subagent-paradigms-boxes.png)

- [1] (a) 上下文隔离线程：Main 把自身复制成子代理，子代理只换上下文。对应 §1 的 Schroeder et al.（THREAD）和 Sun et al.（Context-Folding）。
- [2] (b) 静态角色：Coder / Searcher / Writer / Reviewer 是预先定义的，Main 只负责 Call / Return。
- [3] (c) 本文：Create → 四元组 → Return。注意图中 (c) 只画了单个子代理，**并行派发（PMLR Fig 4 中的 `delegate_parallel`）在机制图里从未出现**。

## 2 Related Work（p.3）

- **多智能体系统**：MetaGPT（固定 SOP 角色）、OWL（planner-worker）、AutoAgents（逐任务生成 MAS，但流程仍固定）。本文的区别：以编排为中心、不依赖人工工作流。
- **子代理即工具**：THREAD（递归派生）、Context-Folding（分支后折叠摘要）、Claude Code（隔离上下文 + 自定义 prompt / 工具权限）、ToolOrchestra。本文的区别：每个子代理都是可参数化的动态单元。
- **原文未讨论的直接近邻**：同期同名近邻 MAS-Orchestra，以及其他按步路由模型的工作（如 ToolOrchestra 的训练式路由），原文都没有与之实验对比。ToolOrchestra 只在引用中出现，没有实验。

## 3 Method（Methodology, pp.3–5）

### 3.1 形式化

- 轨迹为 τ = (s0, a0, o0, …, sT)，状态转移 st+1 = δ(st, at, ot)。
- 一般的编排动作空间：A_orch ⊇ A_env ∪ {Delegate(·), Finish(y)}。
- 目标：max_π E[1{Success(G)} − λ·Cost(τ)]。**论文没有给出 λ 的取值，主实验也没有优化这个带成本项的目标**；成本只在 Table 3 / Pareto 图（GAIA）中出现。

### 3.2 AOrchestra

- Φ = (I, C, T, M)：I 是当前目标与成功判据；C 是策划后的工作上下文；T 是工具子集；M 是模型。主代理也是一个四元组，但它的 T_main 只包含系统工具。
- **动作空间**：A_AOrchestra = {Delegate(Φ), Finish(y)}。编排器"never directly takes environment actions"。
- **Delegate 的实现**：执行器用 Mt、限定在 Tt、"conditions only on (It, Ct)"，返回结构化观察（结果摘要、产物、错误日志）。
- **与代码的偏差**（详见 §代码）：(1) GAIA 和 TB 的子代理 prompt 都含有完整原题 `{original_question}`（附录 B.2.1/B.2.2 自己也写了），所以并非只看 (I, C)；(2) GAIA 里的 Tt 主要裁剪提示词中的工具说明，执行端仍按已注册工具解析。SWE 路径未传入指定子集；(3) TB/SWE 的主代理动作是 `submit`，不在附录 D.1 列出的 {delegate_task, complete} 中。

![Figure 3](images/fig3-aorchestra-architecture.png)

Figure 3（原文 p.4）：(a) 编排过程：状态链 S0 → Orchestrator → Dynamic SubAgent → St+1 → Finish；(b) 子代理抽象，以及可插拔后端 Claude Code / ReAct / OpenHands / Mini-SWE；(c) 自监督训练；(d) ICL 优化环。关键信息：四个 Configuring 子框对应四元组的四个字段。图注记法 Φ = (M, T, I, C) 与正文 (I, C, T, M) 顺序不一致；面板 (c) 标作 "Self-Supervised Training"，但 §4.1 的实际做法是用 Gemini-3-Flash 收集轨迹后对 Qwen3-8B 做 SFT，属于蒸馏；"Tractory" 是拼写错误；(b) 画出了 Claude Code 和 OpenHands 两个后端，但 Table 4 只测了 ReAct-style 和 Mini-SWE-style。

![Figure 3 红框](images/annotated/fig3-aorchestra-architecture-boxes.png)

- [1] 编排主链：每次 Delegate 产生 at 和 ot，最后 Finish。对应 §3.2 的动作空间。代码里实际是固定上限 `max_attempts=10` 的循环（`aorchestra/runners/gaia_runner.py:204`）。
- [2] 四元组配置：C 从「完整历史」过滤到「策划后的上下文」；I 是自足的成功判据；T 取最小工具集；M 按难度和价格匹配。代码里 C 和 I 都是编排器生成的自由文本字符串，没有结构化约束（`aorchestra/tools/delegate.py:106-157`）。
- [3] 子代理单元与可插拔后端。代码中 GAIA 和 TB 用 `ReActAgent`，SWE 用 `SWEBenchSubAgent`；仓库里没有 Claude Code 或 OpenHands 后端的接入代码。
- [4] SFT 路径：Agent Rollout → Paired Data → Orchestrator。仓库不含 SFT 数据与训练代码。
- [5] ICL 环：Strategy → Rollout → LLM Optimizer（Success ↔ Efficiency）→ LLM Judger（Pt vs Pt+1）。仓库不含 ICL 优化代码。

### 3.3 可学习编排器

- **SFT**：对专家轨迹做行为克隆，max Σ log pθ(a*t | st)。作者称主要蒸馏子任务分解和 (I, C, T) 合成；但 **[PMLR]** 版的行为分析把增益归因于答案聚合（见 §版本 #5）。
- **ICL**：把 I_main 当作可学对象，I_{k+1} = OPTIMIZE(I_k, τk, Perf, Cost)。5 轮，每轮 6 条轨迹，每轮选出「最佳性价比」的 prompt 进入下一轮（§4.1）。**论文没有说明这 30 条轨迹来自哪些 GAIA 题，也没说是否与 165 题评测集重叠**；如果重叠，就存在在评测集上调 prompt 的风险。

![附录 D.1 主代理动作 schema](images/app-d1-main-action-schema.png)

附录 D.1（原文 p.23）：`delegate_task` 的 JSON schema（task_instruction、context、model 枚举、可选 tools）和 `complete`。关键信息：只有 `task_instruction` 和 `model` 是必填；`context` 和 `tools` 都可省。TB/SWE 实际使用的 `submit` 没有列在这里。

## 4 Experiments（pp.5–9）

### 4.1 设置

- **基准**（附录 A.1）：GAIA validation 全集 165 题；Terminal-Bench 2.0 共 89 题，"randomly sample 70 tasks due to cost reasons"；SWE-bench Verified 共 500 题，随机抽 100 题。**论文没有公开 TB 的 70 题 ID 和随机种子**。仓库有一份 100 题的 SWE ID 表（`benchmark/swebench/swebench_selected_ids.json`），逐项统计含 53 个 Django 问题。示例配置中的题单选项被注释，无法确认就是论文那 100 题。
- **基线**：ReAct；OpenHands；mini-SWE-agent；Claude Code（附录 A.3：TB/SWE 上的三个外部框架经 Harbor 统一运行）。GAIA 上没有跑 Claude Code；Claude Code 也没有搭配 DeepSeek-V3.2。
- **预算**：编排器 `max_attempt=10`，子代理 `max_step=50`，基线 `max_step=500`。公开示例配置与此不一致：GAIA 编排版没有设 `max_steps`，回落到默认的 30（`aorchestra/config.py:26`）；仓内基线配置为 30 或 50；示例模型是 `gemini-2.5-flash`，`max_tasks: 10`。**示例配置不能当作发表运行的配置。**
- **Pass@k**：论文没有说明 Pass@3 怎么得到（3 次独立运行？），公开代码里也没有聚合脚本；温度默认为 1（`base/engine/async_llm.py:19`）。
- **Table 1 中 AOrchestra 的 "Model Setup" 列只指子代理模型**：§4.2 写明 "we use Gemini-3-Flash as the orchestrator and use only one model as sub-agent choices"。也就是说，DeepSeek-V3.2 和 Claude-4.5-haiku 两行的编排器都是 Gemini-3-Flash；代码中轨迹摘要器也固定为 Gemini-3-Flash（`aorchestra/tools/delegate.py:264-266`）。这两行**不是单一模型运行**，与同行基线（全程用该模型）不等价。

### 4.2 主结果

![Table 1](images/table1-main-results.png)

Table 1（原文 p.6）：5 个框架 × 3 种模型，列出 GAIA / TB2 / SWE 的 Pass@1 和 Pass@3，以及 Avg. Pass@1。关键信息：AOrchestra 配 Gemini-3-Flash 时 Avg. Pass@1 为 71.62；SWE 的最高分（加粗）是 Mini-SWE + DeepSeek-V3.2 的 84.00 / 89.00。

![Table 1 红框](images/annotated/table1-main-results-boxes.png)

- [1] AOrchestra 三行。Gemini 一行在 GAIA 与 TB 的 Pass@1 / Pass@3 均为全表最高；SWE 一行 82.00 / 86.00，不是全表最高。
- [2] Mini-SWE。DeepSeek 一行在 SWE 上取得全表最高 84.00 / 89.00；Gemini 一行的 TB Pass@1 34.29，是 §4.2 所称的「TB 最强基线」。
- [3] OpenHands。Gemini 一行的 GAIA 66.06 是 GAIA 上最强的基线；TB 31.43，与 Fig 1 的 35.96 不一致；Haiku 一行的 TB 12.85 是笔误级的舍入问题（9/70 = 12.857，应为 12.86）。
- [4] Claude Code。GAIA 缺项；配 Gemini 时 SWE 只有 22.00。这是非 Anthropic 模型跑 Claude Code 的结果，不能代表该产品的常规表现。

**名次核对（同一子代理模型下，Pass@1）**

| 子代理模型 | GAIA | TB2 | SWE |
|---|---|---|---|
| Gemini-3-Flash | 第 1（80.00 vs OH 66.06） | 第 1（52.86 vs MS 34.29） | 第 1（82 vs ReAct 64） |
| DeepSeek-V3.2 | 第 1（67.87 vs OH 63.64） | 第 1（31.43 vs MS 30.00，**差 1 题**） | **第 2**（76 vs MS 84，**低 8 题**） |
| Claude-4.5-haiku | 第 1（60.61 vs OH 54.55） | 第 1（35.71 vs CC 34.29，**差 1 题**） | 第 1（70 vs OH 68，差 2 题） |

**Pass@3 的 9 格同执行模型对照**。Gemini 三格均第一。DeepSeek 在 TB 排第二（42.86 < MS 48.57），SWE 排第三（82 < ReAct 87 < MS 89）。Haiku 在 TB 与 CC 并列第一（45.71），SWE 排第二（84 < ReAct 87）。合计 6/9 第一，含 1 格并列。Pass@1 则有 8/9 第一。不同执行模型的行仍共用 Gemini 编排器，公开仓摘要器也使用 Gemini，不能理解为全程只用行名中的模型。

**按单次二值结果估算的 Wilson 95% 区间**。GAIA 为 80.00 [73.2, 85.4] 对 OH 66.06 [58.5, 72.8]，TB 为 52.86 [41.3, 64.1] 对 MS 34.29 [24.2, 46.0]。前一组区间不重叠，后一组重叠。SWE 跨模型参照为 82 [73.3, 88.3] 对 MS-DS 84 [75.6, 89.9]。这些只是以题量换算的边际区间，不能代替同题配对检验或多种子方差。

### 4.3.1 上下文消融（Table 2）

![Table 2](images/table2-context-ablation.png)

Table 2（原文 p.7）：从 GAIA validation 中抽 50 题，只改变传给子代理的 Context 字段（No-Context / Full-Context / Ours），按 Level 1/2/3 分列，外加 Avg。关键信息：Ours 的 Avg 为 96.00，最高；三种设置在 Level 3 上都是 75.00。

![Table 2 红框](images/annotated/table2-context-ablation-boxes.png)

- [1] 两个对照：No-Context（只传指令）和 Full-Context（继承主代理全部上下文）。按表中数字，Full-Context 在 L2 低于 No-Context（77.78 vs 81.48）。作者解释为无关信息加剧了上下文退化。
- [2] Ours：L1 100.00，L2 88.89，L3 75.00。

**算术审计（有前提，不是真实分数）**：如果假设三行跑的是同一批 50 题、每题一次二值计分，且 Avg 是按题数加权的平均，那么各列百分数能唯一解出每层的题数：L1 = 19（89.47 = 17/19，94.74 = 18/19，100 = 19/19）；L2 = 27（81.48 = 22/27，77.78 = 21/27，88.89 = 24/27）；L3 = 50 − 46 = 4（75.00 = 3/4）。在这个前提下，三行的 Avg 应为 No-Context **84.00**（42/50）、Full-Context 84.00（42/50）、Ours **92.00**（46/50）；表中印的是 86.00 / 84.00 / 96.00。如果改用三层简单平均，则为 81.98 / 82.51 / 87.96，同样对不上。**结论只能写成：表中 Avg 列无法用同表的分层数复算。** 不能把 92.00 说成 Ours 的「真分数」，因为三行可能不是同一批题，也可能 Avg 另有定义，作者都没有说明。在任何一种前提下，Ours 仍排第一，但领先幅度会从印出来的 10–12 个百分点缩小到 8 个百分点（50 题中差 4 题）；No-Context 与 Full-Context 打平。

**消融边界**。按上述假设，L3 仅 4 题。三行都为 75%，不代表三个设置恰好答对同样的题。按完整验证集的分层比例，50 题中 L3 的期望数量约为 8。论文并未给出子集的 ID。附录 B.2.1 和公开 GAIA 子代理模板含 `original_question`，不能把 No-Context 直接解释成看不到原题，仍须核实消融运行时的模板。

### 4.3.2 可学习编排器（Table 3、Pareto 图）

![Table 3 (v2)](images/table3-cost-routing-sft.png)

Table 3（原文 v2 p.8）：GAIA 上 ReAct 单模型（5 种模型）、Ours 单子代理模型（4 种）、Ours 混合池 vs ICL、Ours（Qwen3-8B）vs SFT 的准确率和单题平均成本。关键信息：v2 中 Ours (ICL) 的成本为 0.57。

![Table 3 红框 (v2)](images/annotated/table3-cost-routing-sft-boxes.png)

- [1] ReAct 单模型：成本 \$0.027–\$0.190，准确率 46.70–54.55。
- [2] Ours 单子代理模型：成本 \$0.14–\$0.91。同一模型下相对 ReAct 的成本倍数为 Gemini 11.3×、Sonnet 4.8×、GPT-5-mini 5.4×、DeepSeek 5.2×；准确率提升 +13.0 到 +30.9 个百分点。
- [3] 混合池 72.12 / \$0.70 → ICL 75.15 / \$0.57（v2）。混合池比单用 Gemini 低 7.88 个百分点，而且**论文没有说明混合池里有哪些模型**。
- [4] Qwen3-8B 编排器 56.97 / \$0.36 → SFT 68.48 / \$0.68。

**注意版本**。上图来自 v2。正式版已把 [3] 的 0.57 改为 0.25。

![Table 3 (PMLR)](images/pmlr-table3-cost-routing-sft.png)

Table 3（PMLR p.7）：列结构与 v2 相同。关键信息：Ours (ICL) 一行为 75.15 / **0.25**，其余单元格与 v2 一致。

![正式版表 3 的四组比较](images/annotated/pmlr-table3-cost-routing-sft-boxes.png)

- **[1] 与 [2]**。Gemini-3-Flash 的 GAIA 准确率从 49.09 到 80.00，平均成本从 0.070 到 0.79 美元，每题开销约为 11.29 倍。
- **[3]**。混合模型 72.12 → 75.15，成本 0.70 → 0.25 美元，按表计算降幅约 64.3%。引言中的 18.5% 与新版数字不符。
- **[4]**。Qwen3-8B 监督微调前后是 56.97 → 68.48，成本 0.36 → 0.68 美元。它与混合池的上下文学习是两组实验。

![Figure 4 (v2) Pareto](images/fig4-gaia-pareto.png)

Figure 4（原文 v2 p.8；PMLR 中编号为 Figure 5）：横轴为对数尺度的平均成本，纵轴为 GAIA 准确率；图例分 ReAct / OpenHands / MiniSwe / Ours；红色虚线为 Pareto front。关键信息：Mixed(Learned) 点位于约 \$0.25、75%，**与 v2 表中的 0.57 不符**，与 PMLR 表一致。

![Figure 4 红框 (v2)](images/annotated/fig4-gaia-pareto-boxes.png)

- [1] 低成本区（\$0.03–\$0.07）：ReAct-DS、MiniSwe-DS、ReAct/MiniSwe-Haiku。
- [2] 高成本区：Ours-DeepSeek、OpenHands-Gemini、Ours 的各个点。
- [3] 只框出 Mixed(Learned)（约 0.25 美元、75%）。原始 Mixed 在 [2] 内的右侧（约 0.70 美元、72%）。

![Figure 5 (PMLR) Pareto](images/pmlr-fig5-gaia-pareto.png)

Figure 5（PMLR p.8）：数据点与 v2 Figure 4 相同，只是编号变了。

![正式版图 5 的两段成本区间](images/annotated/pmlr-fig5-gaia-pareto-boxes.png)

**[1]** 是学习后的混合池，**[2]** 包括原始混合池和 Gemini-3-Flash 配置。横轴为对数尺度。成本差异应从表 3 读取，不能按横向距离直接相减。

**图本身的问题（v2 与 PMLR 共有）**：
1. 虚线 Pareto front 在 \$0.14 以下连接的全是基线点（ReAct-DS → MiniSwe-DS → ReAct-gpt-5-mini → OH-DS → OH-Gemini）。AOrchestra 只在成本 ≥ \$0.14 的区段构成前沿。图注写 "Pareto frontier formed by AOrchestra"，与图不符；正文 "our configurations form the Pareto frontier" 只在高成本区段成立。
2. 标签位置容易误读：位于（\$0.28, 67.3）的红菱形按 Table 3 应是 GPT-5-mini，但紧挨着它的标签写 "Claude-4-5-sonnet"；"gpt-5-mini" 标签则贴在蓝色 Mixed(ori.) 点左侧。
3. Ours-Haiku（约 \$0.29, 60.6）、OpenHands 和 MiniSwe 的成本只出现在图上，没有任何表格给出。
4. 公开实现的任务账单未覆盖部分摘要、工具模型与第三方调用（见代码-6）。图中使用的运行日志没有公开，无法判断作图时是否另行补记。

**SFT / ICL 结论的边界**：56.97 → 68.48 是 +19 题（94 → 113，n = 165），单次运行；ICL 72.12 → 75.15 只多 5 题，Wilson 区间 [64.8, 78.4] 与 [68.0, 81.1] 大幅重叠，边际区间不能替代配对分析，而且 ICL 优化用的轨迹是否与评测题重叠未说明。仓库里没有 SFT 或 ICL 代码（全仓搜索 `STRATEGY_OPTIMIZE` 和 `TaskCraft` 都只命中一行注释），Table 3 的后四行无法用公开代码复现。

[正式版 Figure 4（PDF 第 8 页）](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ruan26e/ruan26e.pdf#page=8)展示一次并行尝试。为遵守 [GAIA 的数据使用要求](https://huggingface.co/datasets/gaia-benchmark/GAIA)，这里只讨论流程。

两个分支给出了相反结论。到第三次尝试时，主代理改写子任务后才收敛。这个例子展示了处理分歧的一种方式，未给出并行相对串行的效果估计。

### 4.3.3 可插拔子代理（Table 4，TB2）

![Table 4](images/table4-plug-and-play.png)

Table 4（原文 p.8）：编排器固定为 Gemini-3-Flash，对比 ReAct / Mini-SWE / Claude Code 三个独立基线和两种插件子代理，按 Easy / Medium / Hard 分列，外加 Acc。关键信息：ReAct-style 子代理 48.57，Mini-SWE-style 子代理 44.29，两者都高于对应的独立基线（28.57 / 34.29）。

**算术审计（有前提）**：如果所有行跑的是同一批 70 题，那么能解出 Easy = 2、Medium = 44、Hard = 24（34.09 = 15/44，16.67 = 4/24，Easy 50.00 = 1/2）。按这组题数，各行 Acc 都能复算成功，**唯独 Claude Code 的 Medium 41.86 对不上**：要与该行 Acc 32.86（23/70）一致，Medium 应为 18/44 = 40.91；41.86 等于 18/43。Mini-SWE-style 的 Easy 100.00 实际上只是 2/2。

**与 Table 1 的关系**：Table 1 中 AOrchestra 配 Gemini 在 TB 上是 52.86（37/70），与 Table 4 两种插件配置（34/70、31/70）都不相等。论文没有说明 Table 1 的 TB 结果用的是哪种子代理后端，也没有说明是不是另一次运行。

## 5 Conclusion

- **结论**：四元组接口让子代理可以动态创建，带来按需专门化、可插拔和可学习的编排器；三基准一致提升；"average of 16.28% pass@1"（PMLR 措辞）。
- **局限**：原文没有局限性章节；PMLR 只新增了 Impact Statement（滥用风险与可审计接口）。
- **未来工作**：原文没写；§3.3 提到可以换 GRPO 等训练方法。

---

## 数字口径核对

| # | 论文表述 | 复算 | 判定 |
|---|---|---|---|
| 1 | 摘要和 §1 的 "16.28% relative improvement"；v2 §5 的 "16.28% points"；PMLR §5 的 "16.28% pass@1" | 取 Figure 1 中每个基准的最强基线，算 AOrchestra 的**绝对**增益：SWE 82 − 64 = 18.00，GAIA 80 − 66.06 = 13.94，TB 52.86 − **35.96** = 16.90，均值 = **16.28** | 这是**绝对百分点均值**，不是相对提升。TB 那一项用的是 Fig 1 的 35.96；如果换成 Table 1 自己的 TB 最强基线 34.29（§4.2 也这么称呼），结果是 16.84。按相对提升算，均值约为 32%（vs Fig 1）。建议引用时写成「Fig 1 口径下平均 +16.28 个百分点」。 |
| 2 | §4.2 "outperforms the best baselines by an average of 22.13% pass@1" | Avg. Pass@1：71.62 − 49.49（Mini-SWE-Gemini）= 22.13 | 绝对百分点，基于 Avg 列，成立 |
| 3 | v2 §4.2 TB 的 "64.29 points" | 52.86 − 34.29 = 18.57 | v2 笔误，PMLR 已改 |
| 4 | "+11.51%"（SFT） | 68.48 − 56.97 = 11.51 | 绝对百分点 |
| 5 | "+3.03%"、"reducing average cost by 18.5%"（ICL） | 75.15 − 72.12 = 3.03；(0.70 − 0.57)/0.70 = 18.6% | 与 v2 的表值近似；PMLR 把表改成 0.25 后，18.5% 与表矛盾（应为 −64.3%） |
| 6 | 附录 C（v2）总体 80.0%，L1 88.7 / L2 80.2 / L3 61.5 | 47/53、69/86、16/26，合计 132/165 = 80.0 | 自洽 |
| 7 | 精度和舍入 | 按整题换算，77/165 ≈ 46.67，122/165 ≈ 73.94，9/70 ≈ 12.86。论文相应位置为 46.70、73.90、12.85 | 仅凭舍入前的假设分母无法唯一判断来源，保留原值 |

---

## 代码调用链核对（commit `14a1a20`；全部属于代码层，不等于发表运行时的配置）

### 代码-1 四元组 I / C / T / M 在三条链上怎么落地

| 字段 | GAIA | Terminal-Bench | SWE-bench |
|---|---|---|---|
| **I** | 编排器写 `task_instruction`，进入子代理 prompt 的 "Your Task" 段 | 同左；运行期间 `env.instruction` 被临时替换成 I（`aorchestra/tools/delegate.py:159-162`） | 同左；SWE env 没有 `instruction` 属性，所以不会被替换 |
| **C** | 编排器写 `context`（自由文本，可省） | 同左 | 同左 |
| **原题** | 子代理始终能看到完整原题和附件路径（`aorchestra/subagents/react_agent.py:152-153`、`benchmark/aorchestra_bench_gaia.py:89-100`） | 子代理 prompt 含 `{original_question}` | 子代理 prompt 没有原题段；问题描述（含 `hints_text`）只经编排器转述 |
| **T** | 可选的 `tools` 列表，**只过滤 prompt 中的工具描述**（`aorchestra/subagents/react_agent.py:157-165,186-203`）；环境的 `_handle_tool` 对所有已注册工具都照常执行（`benchmark/aorchestra_bench_gaia.py:174-180`）。指定 tools 后，`### finish` 说明块也会被过滤掉，但子代理 prompt 的准则里仍写着 "use 'finish'" | TB 的编排 prompt 不让主代理选工具，子代理固定只有 execute / finish | 固定的 ACI 命令集 |
| **M** | 从 `sub_models` 中选，GAIA 中模型名被遮蔽为 `model_k` 别名（`aorchestra/runners/gaia_runner.py:159-185`），但 prompt 里给出各别名对应的真实单价，并附了一句论文附录 B.1.1 没有的 "Higher-priced models are generally more capable"（`aorchestra/prompts/gaia.py:69`） | 不遮蔽模型名 | 不遮蔽模型名 |

子代理记忆窗口：GAIA 和 TB 的 `max_memory=10`，SWE 为 20；超出后用子代理自己的 LLM 压缩成摘要，这部分费用计入子代理（`base/agent/memory.py:73-145`）。

### 代码-2 有没有不派发就直接作答或终止的路径

- **GAIA：有。** 编排器的工具是 [delegate_task, complete]（`aorchestra/runners/gaia_runner.py:179`），第 1 步就能调 `complete`，代码里没有「至少派发一次」的检查；prompt 写着 "Results sufficient → complete"，而第 1 步的历史为 "No subtasks completed yet."。这样主模型可以只凭自身参数知识作答，子代理调用次数为零。**论文没有公开逐题轨迹，所以无法知道发表运行中有多少题是这样直接作答的**。另外，**[PMLR]** 的 SFT 行为分析说 SFT 后编排器会「直接从部分轨迹中抽取答案」，这也属于编排器本身作答。
- **TB：没有实际意义上的绕过路径。** 第 1 步直接 `submit` 时，容器还没启动，`SubmitTool` 返回 "No container running" 并记 0 分（`aorchestra/tools/submit.py:39-41`）。
- **SWE：** 外层先 `env.reset()` 起了一个基础容器（`aorchestra/runners/swebench_runner.py:518`），第 1 步就 `submit` 等于对未修改的仓库跑测试，正常情况下为 0 分。
- **尝试次数耗尽**：GAIA 没有答案即判失败；TB 会对最后一个容器强制跑一次测试（`aorchestra/runners/terminalbench_runner.py:230-243`）；SWE 也有同样的强制测试分支，但 `executor.run_tests()` 返回的是 `(reward, results)` 元组，代码用 `isinstance(reward, (int, float))` 判断后**一律记 0**（`aorchestra/runners/swebench_runner.py:239-242` 配合 `benchmark/swebench/swebench_executor.py:575`）。这是一个对 AOrchestra 偏保守的 bug。

### 代码-3 重置、提交与跨轮状态

- **TB**：每次 delegate 都会经 `SubAgentRunner` 调 `env.reset()`，先清理旧容器再起新容器（`aorchestra/runners/terminalbench_runner.py:35`、`benchmark/bench_terminalbench.py:221-240`）。编排 prompt 也明确写了 "Each SubAgent runs in a FRESH container"（`aorchestra/prompts/terminalbench.py:53`）。所以「多次尝试」实际是：每次在全新容器里重做，仅靠文本形式的 WORKED / FAILED 传递经验；最终只测试最后一个容器。
- **SWE**：每次 delegate 同样调 `env.reset()` → `start_container()`，先 `docker rm -f` 删掉同名容器再从基础 commit 起新容器（`aorchestra/runners/swebench_runner.py:39`、`benchmark/swebench/swebench_executor.py:300-345`）。**但 SWE 的编排 prompt 没有说明容器会重置**，反而给出 "Continue: …" 和 "WORKED: [keep these]" 的模板（`aorchestra/prompts/swebench.py:131-132`）。前一次子代理改过的代码在下一次派发时不会保留。**没有补丁回填**：`apply_patch` 已经定义（`benchmark/swebench/swebench_executor.py:451`），但全仓没有任何调用；也没有保存 `git diff` 后在下一轮重放的逻辑。
- **提交**：TB 和 SWE 的 `submit` 只能由主代理发出。SWE 子代理如果输出 `submit`，会被转换成 `finish`（`aorchestra/subagents/swebench_agent.py:193-199`）。当 `submit` 返回结束状态时循环退出（`if step_done and is_submit: break`），不会根据官方测试的失败信息再改。**这是符合评测规范的做法**（不利用隐藏测试反馈），不应算作缺陷。
- **SWE 子代理步数耗尽时**，环境会跑一次官方 FAIL_TO_PASS / PASS_TO_PASS 测试，并把结果写进下一步观察（`benchmark/bench_swebench.py:369-376`）。不过这是循环结束后的那一步观察，**不会进入格式化后的轨迹**，所以既不进入摘要，也不进入主代理上下文。这条官方测试结果因此没有流到编排器，只出现在日志里。
- **GAIA 编排环境有一个提示词未列出的 `SubmitAnswer` 动作**：它会用 `question_scorer` 打分，并在观察中返回 `expected_answer`（`benchmark/aorchestra_bench_gaia.py:134-135,156-172`）。子代理 prompt 里没有列出这个动作；即使被触发，它也是终止步，返回的观察同样不会进入格式化轨迹。按代码路径判断，它**不会把答案泄露给主代理**，评分字段仍应与策略观察分离。
- **重跑与复用**：GAIA 的 `--skip_completed` 会跳过 CSV 中出现过的所有题，失败的题也跳过。TB 同样跳过所有已出现的题。**SWE 的 `--skip-completed` 只跳过 success=True 的行**（`bench_aorchestra_swebench.py:76-84`），而 CSV 是追加写入的；这在代码上允许「只重跑失败题」，而且多次运行后同一题会有多行记录。论文没有说明是否这样用过；只有从重复记录中择优汇总才会导致选择偏差。公开代码没有网页内容缓存（全仓搜索 cache 无结果），与附录 E.1 "we cache retrieved web content" 的说法不一致。

### 代码-4 摘要链

每次 delegate 结束后，用**固定的 `gemini-3-flash-preview`** 把子代理轨迹总结成 5–10 条要点（`aorchestra/tools/delegate.py:206-271`），与子代理用什么模型无关。主代理每次看到的 subtask history 由 status、result / message、completed / issues 和 trace_summary 拼成（`aorchestra/main_agent.py:95-160`）。另有几处实现细节：

- **轨迹错位一步**：`StepRecord.observation` 存的是动作**之前**的观察（`benchmark/common/runner.py:101-110`），而 `format_trace` 把它写在该动作后面当作输出（`aorchestra/tools/trace_formatter.py:259-290`）。结果是摘要器看到的每个动作都配着上一步的输出，最后一个动作的结果永远看不到。
- **截断**：每步输出截到 300 字符，动作参数截到 60–100 字符；GAIA 摘要的任务描述只取前 200 字符。
- **TB 摘要的 "ORIGINAL TASK" 段实际是子任务指令**：调用摘要时 `env.instruction` 还处于被替换的状态。SWE 摘要用的也是子任务指令，因为 SWE env 没有 `instruction` 属性，回落到 `task_instruction`。

### 代码-5 隐性通道

1. **编排器和摘要器固定为 Gemini-3-Flash**，Table 1 中 DeepSeek 和 Haiku 两行也一样。编排器这一点论文 §4.2 写明了；摘要器这一点只在代码中可见。
2. **GAIA 工具内置 LLM**：`ExtractUrlContentAction` 用 `deepseek-reasoner` 读网页（`benchmark/gaia/tools/extract_url_jina.py:31,90`），`ImageAnalysisAction` 用 `claude-4-5-sonnet`（`benchmark/gaia/tools/multimodal_toolkit.py:36,90`），`ParseAudioAction` 用 `gpt-4o`（`benchmark/gaia/tools/multimodal_toolkit.py:142,180`）。所以「Claude-4.5-haiku 子代理」实际可以调用更强模型完成读网页和看图。附录 Table 6 只写了 "Vision LLM backend"，没有写模型名。仓内 ReAct 基线用的是同一套工具，外部框架用什么不得而知。
3. **GAIA 评分口径不对称**：AOrchestra 的 GAIA runner 先用 `question_scorer` 做精确匹配，失败后**回退到 `llm_semantic_score`**（默认 `deepseek-chat`，`aorchestra/runners/gaia_runner.py:229-247`、`benchmark/gaia/llm_scorer.py:21-39`）。这个判分 prompt 明确放宽了标准："nearly 90%" 与 "90%" 算等价，"contains the expected answer as a substring" 也算等价。仓内基线的 GAIA env 只用 `question_scorer`（`benchmark/bench_gaia.py:237-239`）。论文**没有披露**这个 LLM 判分回退。发表运行是否启用了它、影响了多少题，都无法从论文得知。
4. **SWE 指令无条件附带 `hints_text`**（`benchmark/bench_swebench.py:271-272`）。SWE-bench 常规设置一般不给 hints；Harbor 外部基线是否给 hints 未知，这可能造成输入信息不对等（未核实）。
5. **Gemini-3-Flash 一律以 `reasoning_effort="high"` 调用**（`base/engine/async_llm.py:306-329`）。论文没有说明推理强度设置。

### 代码-6 计费采集

- 主代理成本 = 主 LLM 用量的差值；子代理成本 = 每次 delegate 返回的 `result.cost`，取自子代理 LLM 的 `usage_tracker`；总成本 = 两者之和（`aorchestra/runners/gaia_runner.py:223-254`，TB/SWE 同理）。单价表按每千 token 计，**匹配不上的模型名单价记为 0**（`base/engine/async_llm.py:194-206`）。
- **没有计入的部分**：(a) 每次 delegate 都要调用的 Gemini 摘要器（新建了 LLM 实例，其用量没有汇总到任何成本字段）；(b) GAIA 中三个工具的内置 LLM（直接用 `AsyncOpenAI` 客户端调用，绕过了 `AsyncLLM` 的计量）；(c) Serper / Jina / E2B 等第三方 API 费用；(d) 判分用的 LLM（属于评测成本）；(e) delegate 抛异常时成本记 0（`aorchestra/tools/delegate.py:197-199`），GAIA 整题异常时总成本也记 0（`aorchestra/runners/gaia_runner.py:313-360`）。
- `base/engine/cost_monitor.py` 提供了全局成本监视器，但没有任何入口启用它；`LevelResult` 中的 input / output token 数在 delegate 返回时被丢弃，**论文所有表格都只报美元**，既没有分列的 Input / Output token 数，也没有延迟（均值或 P90）。
- **价格口径**。仓内 `claude-4-5-haiku` 单价记录为每百万 token 输入 0.88、输出 4.4 美元。表中价格来源、取价日期与网关对推理 token 的处理尚不完全明确。
- 只有 GAIA 报了成本，**TB 和 SWE 的成本完全没有报告**。

---

## 附录要点

| 附录 | 内容 | 关注点 |
|---|---|---|
| A.1 | 数据集与抽样（165 / 70 of 89 / 100 of 500） | TB 的样本 ID 和种子都没公开 |
| A.2 / Table 5 | SFT 超参：lr 1e-5，2 epoch，batch 64，max len 16K，DeepSpeed ZeRO-3，Hermes 模板 | 2K 条轨迹，来自 TaskCraft 种子 + Gemini 采集 |
| A.3 | Claude Code 不跑 GAIA；DeepSeek 与 Claude Code 不兼容；TB/SWE 基线经 Harbor 运行 | 外部基线的预算、版本和 prompt 都没有给出 |
| B.1 | 三个基准的主代理 prompt | GAIA 允许直接 complete；TB 写明容器全新；SWE 没提容器重置 |
| B.2 | 子代理 prompt 与摘要 prompt | 子代理 prompt 含原题；"If you run out of steps…your work is lost" |
| B.3 | ICL 的优化与选择 prompt | 只优化 "strategy block"；选择依据 pass_rate、avg_reward、total_cost |
| C | v2 有 10 次尝试的案例，正式版换例 | 主代理会把自己的推测写进传给子代理的上下文，读案例时需区分假设和已核实的观察 |
| D | 动作空间、工具清单、沙盒约束 | 缺 `submit` 和 `delegate_parallel` |
| E | 第三方 API 与价格表 | 价格表与代码基本一致，代码额外有 deepseek-v3.2 等条目；PMLR 的框标题写错 |

![附录 B.1.1 GAIA 主代理 prompt（p.11）](images/app-b1-1-gaia-main-prompt-p11.png)
![附录 B.1.1 GAIA 主代理 prompt（p.12）](images/app-b1-1-gaia-main-prompt-p12.png)

附录 B.1.1（原文 pp.11–12，两段拼读）：GAIA 主代理的决策流程、预算提示、价格表占位符、JSON 输出格式。关键信息："Results sufficient → Use 'complete'"，并且没有「必须先派发」的约束（见 §代码-2）。

![附录 B.1.2 TB 主代理 prompt](images/app-b1-2-terminalbench-main-prompt.png)

附录 B.1.2（原文 pp.12–13）：TB 主代理 prompt。关键信息：开头写明 "Each SubAgent runs in a FRESH container"，状态为 done 就 submit。

![附录 B.1.3 SWE 主代理 prompt](images/app-b1-3-swebench-main-prompt.png)

附录 B.1.3（原文 pp.13–14）：SWE 主代理 prompt。关键信息：提到 `submit` 会运行官方 FAIL_TO_PASS 与 PASS_TO_PASS 测试；**没有说明容器会重置**，partial 时让主代理 "Continue"。

![附录 B.2.1 GAIA 子代理 prompt（p.14）](images/app-b2-1-gaia-subagent-prompt-p14.png)
![附录 B.2.1 GAIA 子代理 prompt（p.15）](images/app-b2-1-gaia-subagent-prompt-p15.png)

附录 B.2.1（原文 pp.14–15，两段拼读）：GAIA 子代理 prompt。关键信息：同时包含 `{task_instruction}`、`{context}` 和 `{original_question}`，所以子代理并非只依据 (I, C) 工作。

![附录 B.2.4 / B.3 摘要与学习 prompt](images/app-b2-4-b3-summary-and-learning-prompts.png)

附录 B.2.4 与 B.3（原文 pp.17–18）：轨迹摘要 prompt（COMPLETED / REMAINING，5–10 条要点），以及 ICL 的 STRATEGY OPTIMIZE / SELECT prompt。关键信息：ICL 只改写主代理 prompt 中的 "strategy block"，按 pass_rate 和 total_cost 二选一。

[预印本附录 C.1.2（v2 第 19 页）](https://arxiv.org/pdf/2602.03786v2#page=19)记录了前两次派发的主代理决策。

第一次尝试时，主代理将未经核实的猜测放入上下文。收到子代理反馈后，下一次派发才更正。因此 C 字段也携带主代理引入的先验。

![Table 5 SFT 超参](images/table5-sft-hyperparams.png)

Table 5（原文 p.11）：SFT 超参。关键信息：全参数微调，2 个 epoch。

![Table 6 工具清单](images/table6-tool-inventory.png)

Table 6（原文 p.24）：三个基准的工具与约束。关键信息：GAIA 的 Image 和 Audio 工具只写了 "LLM backend"，代码中分别是 `claude-4-5-sonnet` 和 `gpt-4o`。

![附录 E API 与价格](images/app-e-apis-and-pricing.png)

附录 E（原文 pp.25–26）：Table 7 第三方 API 与价格表。关键信息：价格按每千 token 计；这张表**没有** `deepseek-v3.2` 条目，代码里有。

---

## 读者批判（分析，非原文主张）

1. **贡献的强弱**：四元组抽象让 Delegate 的参数空间变得显式、可学习，这是一个清楚的接口贡献。主结果在 Gemini-3-Flash 配置下领先明显。但「换模型依然领先」的证据较弱：编排器和摘要器都固定为 Gemini，DeepSeek 和 Haiku 行有 4 格不是第一，TB 上有两格只领先 1 题。
2. **对照是否等价**：AOrchestra 与基线在以下几方面不对等：步数预算（10 × 50 对 500，相近）、模型调用构成（多出编排器和摘要器）、单次尝试与多次重启（TB/SWE 的多次 delegate 相当于带文本反馈的顺序重试）、GAIA 评分路径（公开代码有 LLM 判分回退），以及推理强度。论文缺少几项关键对照：同调用预算或同成本的强单代理、编排器与子代理用同一模型（如 DS-DS）的配置、只保留摘要或重试而不做四元组合成的消融、T 和 M 选择各自的消融。
3. **成本与效率**。GAIA 的若干高成本配置处在图示前沿。按同名执行模型计算，表 3 的成本约为对应 ReAct 的 4.8–11.3 倍。公开实现的摘要与工具调用存在漏计风险，论文没有给出可逐题核对的运行日志，不能认定正式结果采用了完全相同的统计路径。TB 与 SWE 也缺少同等成本证据。
4. **可复现性**：TB 样本 ID、外部基线配置、SFT/ICL 代码、混合池组成、Pass@3 的聚合方式都没有公开；PMLR 案例中的 `delegate_parallel` 在公开代码中不存在；示例配置（gemini-2.5-flash、max_steps 30、max_tasks 10）与论文设置不一致。
5. **对多智能体编排受控实证的启示**：
   - 主表要在「同一模型快照覆盖编排器、子代理、摘要器和工具内置 LLM」的条件下另做一组；
   - 账单要拦截全部 LLM 调用和第三方 API，并分别报告 Input / Output token 数、美元成本、平均延迟和 P90 延迟；
   - 要报告零派发直接作答的比例和派发次数的分布；
   - 多次尝试时要说明工作区是重置还是保留；
   - 判分器必须对所有方法一致，并公开；
   - 小子集（50 / 70 / 100 题）要给置信区间或多种子结果，并公开样本 ID。

---

## BibTeX

正式版（取自 PMLR 页面，已核对卷号、页码和作者表）：

```bibtex
@InProceedings{pmlr-v306-ruan26e,
  title     = {{AO}rchestra: Automating Sub-Agent Creation for Agentic Orchestration},
  author    = {Ruan, Jianhao and Xu, Zhihao and Peng, Yiran and Ren, Fashen and Yu, Zhaoyang and Liang, Xinbing and Xiang, Jinyu and Chen, Yongru and Liu, Bang and Wu, Chenglin and Luo, Yuyu and Zhang, Jiayi},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {106017--106040},
  year      = {2026},
  editor    = {Zhang, Tong and Dudik, Miroslav and Jaggi, Martin and Agarwal, Alekh and Li, Sharon and Schuurmans, Dale and Zhu, Jerry and Berkenkamp, Felix and Dong, Hanze and Bietti, Alberto},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  month     = {06--11 Jul},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/ruan26e.html}
}
```

注意：GitHub README 中的 `@misc{ruan2026aorchestraautomatingsubagentcreation, …}` 用的是 v1 的 11 人作者表（缺 Yongru Chen），已经过时。引用时优先用上面的 PMLR 条目。

## 来源

- [PMLR 306 正式版页面](https://proceedings.mlr.press/v306/ruan26e.html)，以及页面给出的 PDF 链接
- [arXiv:2602.03786](https://arxiv.org/abs/2602.03786)（v1 与 v2 的 PDF 都已下载，逐词比对）
- [ICML 2026 poster 页](https://icml.cc/virtual/2026/poster/65930)
- [FoundationAgents/AOrchestra](https://github.com/FoundationAgents/AOrchestra) commit `14a1a2051d`
