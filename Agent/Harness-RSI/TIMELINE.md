# Agent RSI 与自进化文献时间线（247 篇）

整理日期：2026-11-25 基础版 + 2026-12-02 补录至 2026-11-30 + 2026-12-03 补录 4 篇核心 RSI + AlphaEvolve 二代谱系 3 篇 + 2026-12-04 标定大厂掌门人机构归属并补录字节 Seed / 腾讯混元 / 微软 Freehand / NexAU-AHE 等 12 篇 + 2026-12-09 补录 SkillGen + 2026-12-11 补录 ASSAY 与 Trace Evolution Bench 交叉条目 + 2026-12-28 补录 NovaHarness 与 AgentCR（脱敏归档，共 247 篇，其中 `⭐` 标注顶级机构、大厂掌门人与代表大佬工作 54 篇）。

- 路线图与 63 篇重点论文卡片见 [README.md](./README.md)；大厂掌门人与实验室追踪见 [../../WATCHLIST.md](../../WATCHLIST.md)。


## ⭐ 顶级机构与代表大佬精选索引（共 54 篇）

按阵营快速定位 **Google / DeepMind、MIT、Stanford、UC Berkeley、Sakana AI / Meta、Microsoft / NVIDIA / CMU / UW / Princeton / Anthropic / Lilian Weng、字节跳动 Seed / 腾讯混元** 的核心工作（下方全量时间线对应行均以 `⭐` 标出）：

### 1. Google DeepMind & Google Cloud AI Research（12 篇）
- **2024-01** [FunSearch](https://doi.org/10.1038/s41586-023-06924-6)（Google DeepMind，Nature 2024）— 奠基作：LLM + 自动评估器 + 岛屿演化在函数空间发现新算法
- **2025-06** [AlphaEvolve](https://arxiv.org/abs/2506.13131)（Google DeepMind）— 完整源码 diff 变异 + 大小模型混编 + 级联评估，破 56 年矩阵乘纪录并落地 TPU/集群
- **2025-09** [Google-ERA](https://doi.org/10.1038/s41586-026-10658-6)（Google DeepMind & Research，*Nature* 2026 / `arXiv:2509.06503`）— Flat UCB 树搜索 + 文献脱名摘要与概念空间两两重组，跨六大科学领域超越 SOTA
- **2025-09** [ReasoningBank](https://arxiv.org/abs/2509.25140)（Google Cloud AI Research，ICLR 2026）— 测试题流自评成败提炼通用策略记忆
- **2025-11** [Evo-Memory](https://arxiv.org/abs/2511.20857)（UIUC & Google DeepMind）— 测试时持续演化记忆基准与评测
- **2026-02** [AutoHarness](https://arxiv.org/abs/2603.03329)（Google DeepMind）— 自动生成并演化约束 Agent 动作空间的代码 Harness
- **2026-08** [ArchAgent v2](https://arxiv.org/abs/2608.09874)（Google、UC Berkeley、Google DeepMind）— 编译前存储门禁 + 级联分治演化三级硬件数据预取器，DPC4 超越人工冠军
- **2026-09** [RRSI](https://arxiv.org/abs/2609.24972)（Google Cloud AI Research、UNC、Stanford 等）— 六项正则化治 Harness 自进化过拟合与 Token 膨胀
- **2026-10** [Harness²](https://arxiv.org/abs/2610.14224)（Northwestern & Google Cloud AI Research）— 无判分器开放世界逐题双轨 Harness 自进化
- **2026-10** [Harmony Harness](https://arxiv.org/abs/2610.15150)（Google Cloud AI Research & Google DeepMind）— 统一多组件协同的 Harness 演化框架
- **2026-11** [SIM](https://arxiv.org/abs/2611.18856)（Google Cloud AI & Google DeepMind）— 结构化自改进记忆账本，解决换模型/换基准后的负迁移
- **2026-11** [GUARD](https://arxiv.org/abs/2611.23476)（Google Cloud AI Research）— 无外部评分下的 Regret 引导门控，抑制持续进化中的回归与记忆膨胀

### 2. MIT（3 篇）
- **2026-09** [Asclepius](https://arxiv.org/abs/2609.13543)（MIT & Harvard Medical School）— 医疗专科长程推理与自进化领域应用
- **2026-10** [VERSE](https://arxiv.org/abs/2610.02616)（MIT & Amazon）— 验证驱动的 Harness 演化机制
- **2026-10** [从生产轨迹挖技能](https://arxiv.org/abs/2610.05777)（MIT & Microsoft）— 从真实生产运行轨迹中自动挖掘并验证可复用 Agent Skill

### 3. Stanford & UC Berkeley（8 篇）
- **2023-05** [Voyager](https://arxiv.org/abs/2305.16291)（NVIDIA、Caltech、Stanford，Jim Fan / Anima Anandkumar 等）— 开放世界自动累积可执行技能库的早期经典
- **2025-04** [Dynamic Cheatsheet](https://arxiv.org/abs/2504.07952)（Stanford，James Zou 等）— 测试时持续更新可复用“小抄”记忆库
- **2025-07** [Agent KB](https://arxiv.org/abs/2507.06229)（Yale、Stanford 等）— 跨任务共享的分层经验知识库
- **2025-07** [GEPA](https://arxiv.org/abs/2507.19457)（UC Berkeley & Stanford，Omar Khattab / Matei Zaharia / Ion Stoica 等，ICLR 2026 Oral）— 轨迹反思 + 帕累托采样演化，样本效率远超 GRPO
- **2026-01** [TTT-Discover](https://arxiv.org/abs/2601.16175)（Stanford、NVIDIA、UCSD、Together AI，Yu Sun / Carlos Guestrin / James Zou 等）— 测试时在线 `LoRA` RL + 自适应熵效用 $J_\beta$ + `max`-`PUCT` 复用冲单题极值，开源模型反超 AlphaEvolve
- **2026-03** [Meta-Harness](https://arxiv.org/abs/2603.28052)（Stanford，Omar Khattab / Chelsea Finn 等）— 保留全量源码与原始轨迹，让编码 Agent 端到端改写 Harness
- **2026-10** [Harness 进化到顶之后](https://arxiv.org/abs/2610.11655)（UC Berkeley 等）— 剖析 Harness 演化触顶后何时必须协同改权重
- **2026-10** [MASS](https://arxiv.org/abs/2610.12176)（UC Berkeley & Sakana AI）— 多智能体工作流演化与 27B LoRA SFT 交替自举内化

### 4. Sakana AI / Jeff Clune 谱系 & Meta FAIR（5 篇）
- **2024-08** [ADAS](https://arxiv.org/abs/2408.08435)（UBC / Vector，Jeff Clune 等）— 自动化设计智能体系统（在代码空间元搜索 Agent 架构）
- **2025-05** [DGM](https://arxiv.org/abs/2505.22954)（Sakana AI & UBC，Jeff Clune / Robert Lange 等）— 开放式踏脚石归档 + 编码 Agent 改写自身源码
- **2025-09** [ShinkaEvolve](https://arxiv.org/abs/2509.19349)（Sakana AI，ICLR 2026）— 高样本效率开源程序演化框架（拒绝采样 + Bandit 选模型）
- **2026-03** [Hyperagents (DGM-H)](https://arxiv.org/abs/2603.19461)（Meta & UBC，Jeff Clune 等）— 自指元程序跨领域迁移（编码、审稿、机器人奖励、奥数）
- **2026-07** [RHI](https://arxiv.org/abs/2607.15524)（Sakana AI & UC Berkeley）— 递归 Harness 自改进，用更低推理预算反超满推理基线并省 60% 成本

### 5. Microsoft / NVIDIA / CMU / UW / Princeton / Anthropic / Lilian Weng（14 篇）
- **2024-09** [Agent Workflow Memory (AWM)](https://arxiv.org/abs/2409.07429)（CMU，Graham Neubig 等）— 从成功轨迹归纳可复用工作流记忆
- **2025-10** [Agent Skills format](https://agentskills.io/)（Anthropic）— 开放 Agent Skills 文件与加载规范
- **2026-07** [Lilian Weng：Harness Engineering 综述](https://lilianweng.github.io/posts/2026-07-04-harness/)（前 OpenAI 安全研究 VP）— Harness 工程核心综述
- **2026-07** [Rethinking Harness Evolution](https://arxiv.org/abs/2607.12227)（UW，Hannaneh Hajishirzi / Noah A. Smith 等）— 等预算基线与三切分审计，检验新题真实收益
- **2026-08** [Prime Agent](https://arxiv.org/abs/2608.23552)（Princeton & Prime Intellect 等）— 开放式 Harness 演化框架
- **2026-09** [ScholarEvolve](https://arxiv.org/abs/2609.40169)（UCSB & Microsoft）— 科研工作流自进化
- **2026-10** [HarnessSQL](https://arxiv.org/abs/2610.12274)（HKUST & Microsoft Research）— 数据库 Agent 的 Harness 与权重协同演化
- **2026-10** [Self-HPO](https://arxiv.org/abs/2610.22791)（Microsoft Research & UVA）— 结合自进化的超参数与策略协同优化
- **2026-11** [Demystifying the Autoresearch Harness](https://arxiv.org/abs/2611.28244)（HKUST、U. Tokyo、NTU、NVIDIA）— 量化上下文与 Skill 对科研自进化 Agent 的独立作用
- **2026-11** [HyperHarness](https://arxiv.org/abs/2611.29062)（Notre Dame、UCSB、Microsoft）— 从用户历史按人生成个性化 Agent Harness
- **2026-11** [AGL-SKILL](https://arxiv.org/abs/2611.31794)（[本地卡片](../Skills/%5BArxiv%202611.31794%5D%20AGL-SKILL%20%28Microsoft%29%20%E2%AD%90/)，Microsoft Research Asia）— 把编码 Harness 作为 Agentic 优化器自动迭代 Skill
- **2026-11** [Failure Broadens, Success Sharpens](https://arxiv.org/abs/2611.33612)（UW & Microsoft）— 双极性程序记忆用于工具 Agent 持续适应
- **2026-11** [Multi-Agent Harness Optimization](https://arxiv.org/abs/2611.38998)（NUS、USTC、CMU、PolyU）— 节点/边/图三层联合优化多智能体 Harness
- **2026-12** [Freehand](https://arxiv.org/abs/2612.02442)（[本地卡片](./%5BArxiv%202612.02442%5D%20Freehand%20%28Microsoft%29%20%E2%AD%90/)，Microsoft Research × XJTU / ZJU / Fudan，交叉归属 [Agent/Harness](./)）— 把 Bitter Lesson 搬到 Agent Harness：200 词 + 单 Bash + 自编辑记忆 + Meter 在 11 个测试全胜三大原生 CLI（+5.1 分、省 49% 成本）

### 6. 字节跳动 Seed & 腾讯混元（Tencent Hunyuan / HY Frontier）（11 篇）
- **2025-10** [Context-Folding (FoldAgent)](https://arxiv.org/abs/2510.11967)（[本地卡片](./%5BArxiv%202510.11967%5D%20Context-Folding%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)，ByteDance Seed）— 主动子分支折叠上下文 + 端到端 RL 控制长程上下文预算
- **2026-07** [EdgeBench](https://arxiv.org/abs/2607.05155)（[本地卡片](../Evaluation-Benchmark/%5BArxiv%202607.05155%5D%20EdgeBench%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)，ByteDance Seed）— 134 题 $\ge 12$ 小时（~38,000 小时交互）测出环境学习 log-sigmoid 扩展律（$R^2=0.998$）
- **2026-09** [HarnessDev](https://arxiv.org/abs/2609.01437)（[本地卡片](../Evaluation-Benchmark/%5BArxiv%202609.01437%5D%20HarnessDev%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)，ByteDance Seed × SUTD × Georgia Tech）— 反向评测模型从零创建（Creation）与迭代演化（Evolution）自身可运行 Harness 的能力
- **2026-09** [Environment Evolution for Terminal Agents](https://arxiv.org/abs/2609.04128)（[本地卡片](./%5BArxiv%202609.04128%5D%20Environment-Evolution%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)，Tencent Hunyuan Team）— 沿三维难度用 loop-engineered 多智能体 Harness 离线进化更难环境喂给长程 GRPO
- **2026-10** [Scaling Trajectories through Recursive Self-Rewrite](https://arxiv.org/abs/2610.02826)（[本地卡片](./%5BArxiv%202610.02826%5D%20Recursive-Self-Rewrite%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)，Tencent HY LLM Frontier）— 特化 Harness 搜出难题轨迹，Planner–Critic 提炼 Runbook 改写为通用 Harness 可部署轨迹
- **2026-10** [Terminal-RSI](https://arxiv.org/abs/2610.22192)（[本地卡片](./%5BArxiv%202610.22192%5D%20Terminal-RSI%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-NUS%29%20%E2%9C%85%E2%AD%90/)，Tencent HY LLM Frontier × NUS）— 27B 终端模型交替做 Recursive Self-Rewrite 蒸馏与 PPO 策略精炼
- **2026-10** [Hy-Memory-30B-A3B](https://arxiv.org/abs/2610.22196)（[本地卡片](../Memory/%5BArxiv%202610.22196%5D%20Hy-Memory-30B-A3B%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)，Tencent Hunyuan）— Memory OPD + Attributed RL 专训 30B-A3B MoE 执行外部记忆写入决策
- **2026-10** [Cortex](https://arxiv.org/abs/2610.20399)（[本地卡片](../Memory/%5BArxiv%202610.20399%20TR%5D%20Cortex%20%28%E5%AD%97%E8%8A%82Seed-%E6%B5%99%E5%A4%A7%29%20%E2%AD%90/)，ByteDance Seed）— 生物记忆巩固启发：把上下文推理增益内化进参数记忆
- **2026-10** [More Memory, Worse Agents](https://arxiv.org/abs/2610.27406)（[本地卡片](./%5BArxiv%202610.27406%5D%20More-Memory-Worse-Agents%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)，Indiana U. & Tencent HY）— 揭示抽象记忆错误复现环，提只存原始轨迹按需生成的 Anti-Persistence
- **2026-10** [RiseHarness](https://arxiv.org/abs/2610.27435)（[本地卡片](./%5BArxiv%202610.27435%5D%20RiseHarness%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)，Tencent HY LLM Frontier）— 专抓时成时败临界题对照，跨开源 Harness 框架借实现演化
- **2026-12** [SKILLTIDE](https://arxiv.org/abs/2612.04441)（[本地卡片](../Skills/%5BArxiv%202612.04441%5D%20SKILLTIDE%20%28%E6%AD%A6%E5%A4%A7-%E8%85%BE%E8%AE%AF%29%20%E2%AD%90/)，Wuhan U. × Tencent TEG × CUHK）— 面向百万卡级平台 Agent 的无标注生产反馈技能持续演化

### 7. 其他核心开源 Harness 基线（1 篇）
- **2026-04** [AHE / NexAU-AHE](https://arxiv.org/abs/2604.25850)（[本地卡片](./%5BArxiv%202604.25850%5D%20AHE%20%28%E5%A4%8D%E6%97%A6-%E5%8C%97%E5%A4%A7%29/)，Fudan / PKU / 奇绩智峰）— 7 组件文件级解耦 + 三层可观测性演化，Terminal-Bench 2.0 公开榜首（`84.7%`）与 `RRSI` / `Harness²` 头号基线

## 分类统计（原 186 篇基线分布；11/19–12/04 补录见下方各小节）

| 类别 | 篇数 | 说明 |
|---|---|---|
| 谱系起点 | 8 | 2024 到 2026 年初让 Agent 改自己代码的早期工作 |
| 改 Harness | 32 | 自动改 Harness，模型权重不动 |
| 记忆与技能 | 41 | 把经验存成记忆、案例或技能库，供以后的任务用 |
| 同时改权重 | 36 | Harness 和模型权重一起改，或把 Harness 的作用训进权重 |
| 评分与验证 | 6 | 让评分细则、验证器跟着一起进化 |
| 检验 | 21 | 检验这些方法是不是真有效，包括负面结果和安全问题 |
| 领域应用 | 17 | 金融、法律、医疗等具体领域里的自进化系统 |
| 评测基准 | 15 | 评自进化的基准，主列在 [Bench 时间线](../Evaluation-Benchmark/README.md) |
| 综述 | 9 | 综述文章 |
| 其他 | 1 | 不属于以上几类 |

## 全部文献时间线（共 244 篇）


### 2023 年及以前（5 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 1994 | [Aamodt & Plaza CBR](https://dblp.dagstuhl.de/rec/journals/aicom/AamodtP94.html) | Aamodt、Plaza | 记忆与技能 | 案例推理的经典论文，讲案例检索、复用、方案检验和学习，后人把它概括为检索、复用、修订、保留四步循环。 |
| 2023-05-25 | ⭐ [Voyager](https://arxiv.org/abs/2305.16291) | NVIDIA、Caltech、Stanford（Jim Fan / Anima Anandkumar 等） | 记忆与技能 | 在 Minecraft 里积累可执行代码技能库的 Agent；获得的独特物品多 3.3 倍，科技树里程碑最多快 15.3 倍。 |
| 2023-08-20 | [ExpeL](https://arxiv.org/abs/2308.10144) | Andrew Zhao 等 | 记忆与技能 | 从训练任务中提炼自然语言洞见，并回忆过往经验，供 Agent 在新任务上使用。 |
| 2023-10-03 | [Analogical prompting](https://arxiv.org/abs/2310.01714) | Michihiro Yasunaga 等 | 记忆与技能 | 让模型先自己生成相关样例再解题，而不是去检索现成的样例。 |
| 2023-12-28 | [Experiential Co-Learning](https://arxiv.org/abs/2312.17025) | Chen Qian 等 | 记忆与技能 | 指导者和助手两个 Agent 从历史轨迹里收集「捷径式」经验，用于以后的任务，在没见过的软件开发任务上更有效。 |

### 2024 年（9 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2024-01-18 | ⭐ [FunSearch](https://doi.org/10.1038/s41586-023-06924-6) | Google DeepMind（Pushmeet Kohli / Alhussein Fawzi 等） | 谱系起点 | LLM 变异 + 沙盒自动评估器 + 岛屿种群，在函数空间发现超越人类的数学与装箱算法（Nature 2024） |
| 2024-02-27 | [DS-Agent](https://arxiv.org/abs/2402.17453) | Siyuan Guo 等 | 记忆与技能 | 在 Kaggle 专家方案上做案例推理的数据科学 Agent；开发阶段 GPT-4 成功率 100%，部署阶段一次通过率平均高 36%。 |
| 2024-04-04 | [CBR-RAG](https://arxiv.org/abs/2404.04302) | Nirmalie Wiratunga 等 | 记忆与技能 | 把案例推理的索引词汇和相似度知识用于法律问答检索，比较通用和领域嵌入及多种相似度，报告答案质量显著提升。 |
| 2024-06-06 | [Buffer of Thoughts](https://arxiv.org/abs/2406.04271) | Ling Yang 等 | 记忆与技能 | 从解题过程中提炼思维模板供检索复用；Game of 24 提高 11%，Checkmate-in-One 提高 51%。 |
| 2024-06-13 | [StreamBench](https://arxiv.org/abs/2406.08747) | Cheng-Kuang Wu 等 | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 用输入加反馈的序列，评测 LLM Agent 能否在使用中持续改进。 |
| 2024-07-17 | [AgentPoison](https://arxiv.org/abs/2407.12784) | Zhaorun Chen 等 | 检验 | 通过投毒 Agent 的记忆或 RAG 知识库来植入后门的攻击方法。 |
| 2024-08-15 | ⭐ [ADAS](https://arxiv.org/abs/2408.08435) | UBC、Vector Institute（Jeff Clune 等） | 谱系起点 | 把 Agent 写成代码，由元 Agent（Meta Agent Search）根据不断增长的历史档案编写新 Agent。 |
| 2024-09-11 | ⭐ [Agent Workflow Memory](https://arxiv.org/abs/2409.07429) | CMU（Graham Neubig 等） | 记忆与技能 | 从过往任务中归纳可复用的工作流存成记忆；在 Mind2Web 和 WebArena 上成功率相对提高 24.6% 和 51.1%。 |
| 2024-10-06 | [Gödel Agent](https://arxiv.org/abs/2410.04444) | Xunjian Yin 等 | 谱系起点 | 受 Gödel machine 启发，Agent 用 LLM 在运行时改写自己的逻辑和行为，不依赖预设的优化流程，只靠提示给出的高层目标。 |

### 2025 年上半年（13 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2025-02-17 | [A-MEM](https://arxiv.org/abs/2502.12110) | Wujiang Xu 等 | 记忆与技能 | 对话记忆系统，每条笔记带上下文描述、关键词和标签，并按 Zettelkasten 方式互相链接，在 LoCoMo 上评测。 |
| 2025-03-05 | [MINJA](https://arxiv.org/abs/2503.03704) | Shen Dong 等 | 检验 | 只靠普通查询就能向 Agent 记忆注入恶意记录的攻击方法。 |
| 2025-04-07 | [EvoTune](https://arxiv.org/abs/2504.05108) | Anja Surina 等 | 同时改权重 | 指出已有的演化搜索把 LLM 当成固定的生成器，于是在演化搜索和强化学习微调之间交替，用搜索找到的更好算法去更新驱动搜索的 LLM。 |
| 2025-04-09 | [Review of CBR for LLM agents](https://arxiv.org/abs/2504.06943) | Kostas Hatalis 等 | 综述 | 综述案例推理用于 LLM Agent 的理论，形式化案例的检索、改编和学习，并和 CoT、普通 RAG 做对比。 |
| 2025-04-09 | [SkillWeaver](https://arxiv.org/abs/2504.07079) | Boyuan Zheng 等 | 记忆与技能 | 把网页技能合成为 API；WebArena 相对提升 31.8%，强 Agent 合成的 API 让弱 Agent 最多提升 54.3%。 |
| 2025-04-10 | ⭐ [Dynamic Cheatsheet](https://arxiv.org/abs/2504.07952) | Stanford（James Zou 等） | 记忆与技能 | 测试时由模型自己维护策略和代码记忆；GPT-4o 的 Game of 24 从 10% 升到 99%，Claude 的 AIME 翻倍以上。 |
| 2025-04-21 | [SICA](https://arxiv.org/abs/2504.15228) | Maxime Robeyns 等 | 谱系起点 | 带基础编程工具的 Agent 直接改自己的代码。 |
| 2025-04-28 | [Mem0](https://arxiv.org/abs/2504.19413) | Prateek Chhikara 等 | 记忆与技能 | 面向对话和个人信息的记忆系统，在 LoCoMo 上评测；LLM 裁判得分比 OpenAI 记忆相对高 26%，p95 延迟低 91%。 |
| 2025-05-15 | [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) | Asankhaya Sharma 等 | 谱系起点 | AlphaEvolve 的开源实现，仓库 2025-05-15 建立，引用格式取自仓库 README。 |
| 2025-05-17 | [LifelongAgentBench](https://arxiv.org/abs/2505.11942) | Junhao Zheng 等 | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 在数据库、操作系统、知识图谱环境里评终身学习 Agent；发现常规经验回放受无关信息和上下文长度所限，效果有限。 |
| 2025-05-21 | [Experience-following and error propagation (Xiong et al.)](https://arxiv.org/abs/2505.16067) | Zidi Xiong 等 | 检验 | 研究记忆对 Agent 的影响：检索到的记录与当前输入越相似，输出越雷同，还分析了错误传播和错配回放。 |
| 2025-05-29 | ⭐ [DGM](https://arxiv.org/abs/2505.22954) | Sakana AI、UBC（Jeff Clune / Robert Lange 等） | 谱系起点 | 维护一个编程 Agent 档案，每次从中抽一个，让基础模型改它的代码得到新版本，在编程基准上实测后放回档案，形成一棵开放式的树。 |
| 2025-06-16 | ⭐ [AlphaEvolve](https://arxiv.org/abs/2506.13131) | Google DeepMind | 谱系起点 | 多个 LLM 组成流水线直接改算法代码，按一个或多个评测器的反馈做演化。 |

### 2025 年下半年（16 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2025-09-08 | ⭐ [Google-ERA](https://doi.org/10.1038/s41586-026-10658-6) | Google DeepMind & Research（Eser Aygün / Michael P. Brenner 等） | 改 Harness | Flat UCB（PUCT）全局树 + 脱名论文摘要与概念空间两两重组，在单细胞、疫情、时序等 6 大科学领域超越 SOTA（Nature 2026，`arXiv:2509.06503`）。 |
| 2025-09-17 | ⭐ [ShinkaEvolve](https://arxiv.org/abs/2509.19349) | Sakana AI（Robert Tjarko Lange 等） | 谱系起点 | 新颖度拒绝采样 + 归档池选择 + Bandit 选模型，大幅提升代码演化样本效率（ICLR 2026） |
| 2025-07-07 | [MemoryAgentBench](https://arxiv.org/abs/2507.05257) | Yuanzhe Hu 等 | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 从准确检索、测试时学习、长程理解、选择性遗忘四种能力评测 Agent 的记忆。 |
| 2025-07-08 | ⭐ [Agent KB](https://arxiv.org/abs/2507.06229) | Yale、Stanford、Nanjing U. 等 | 记忆与技能 | 跨框架的经验知识库，经验由少量人工样例引导自动抽象；GAIA 从 55.2% 升到 73.9%，自动经验和手写经验得分接近。 |
| 2025-07-25 | ⭐ [GEPA](https://arxiv.org/abs/2507.19457) | UC Berkeley、Stanford（Omar Khattab / Matei Zaharia / Ion Stoica 等） | 改 Harness | 根据轨迹做反思来进化提示词；平均比 GRPO 高 6%，rollout 最多少 35 倍，比 MIPROv2 高 10% 以上。 |
| 2025-07-28 | [Self-evolving agents survey (Gao et al.)](https://arxiv.org/abs/2507.21046) | Huan-ang Gao 等 | 综述 | 关于自进化 Agent 和记忆的综述。 |
| 2025-08-08 | [Memp](https://arxiv.org/abs/2508.06433) | Runnan Fang 等 | 记忆与技能 | 把程序性记忆做成步骤级指令加脚本级抽象，研究构建、检索、更新三环节；强模型建的记忆能迁移给弱模型。 |
| 2025-08-10 | [Self-evolving agents survey (Fang et al.)](https://arxiv.org/abs/2508.07407) | Jinyuan Fang 等 | 综述 | 自进化 Agent 综述，涵盖金融、生物医学等领域的专门策略。 |
| 2025-08-22 | [Memento](https://arxiv.org/abs/2508.16153) | UCL AI Centre、Huawei Noah's Ark Lab UK、Jilin U.、CASIA 等 | 记忆与技能 | 把状态、动作、奖励存成案例库并学习检索策略；GAIA 验证集 Pass@3 为 87.88%，分布外任务加 4.7 到 9.6 分。 |
| 2025-09-29 | ⭐ [ReasoningBank](https://arxiv.org/abs/2509.25140) | Google Cloud AI Research（Tomas Pfister / Chen-Yu Lee 等） | 记忆与技能 | 从自己评出的成功和失败经验里提炼推理策略，存成记忆供以后的任务检索；不改 Harness。 |
| 2025-10-06 | [ACE（Agentic Context Engineering）](https://arxiv.org/abs/2510.04618) | SambaNova Systems 等 | 记忆与技能 | 把上下文拆成带有益和有害计数的条目，由三个角色增量更新；AppWorld 提高 10.6%，金融 XBRL 任务提高 8.6%。 |
| 2025-10-20 | [MemoryBench](https://arxiv.org/abs/2510.17281) | THUIR | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 用模拟用户反馈跨领域、跨语言评测模型从反馈中持续学习的能力，基线表现离满意还很远。 |
| 2025-10-24 | [HGM](https://arxiv.org/abs/2510.21614) | Wenyi Wang 等 | 谱系起点 | 指出 Agent 当前的基准分数和它继续自我改进的潜力并不一致（Metaproductivity-Performance Mismatch），提出按后代的总体表现估计潜力（CMP），用它指导自修改树的扩展。 |
| 2025-10 | ⭐ [Agent Skills format](https://agentskills.io/) | Anthropic | 记忆与技能 | Anthropic 推出的技能格式，一个技能就是含 SKILL.md 的文件夹；2025 年 12 月 18 日作为开放标准发布。 |
| 2025-11-25 | ⭐ [Evo-Memory](https://arxiv.org/abs/2511.20857) | UIUC、Google DeepMind | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 把 10 个数据集改成任务流，复现 10 多种记忆模块；简单的 ExpRAG 胜过多个复杂设计，收益随任务间相似度升高，小模型受益最多。 |
| 2025-11-28 | [ThetaEvolve](https://arxiv.org/abs/2511.23473) | Yiping Wang 等 | 同时改权重 | 简化并扩展 AlphaEvolve，在测试时同时做上下文学习和强化学习，用单个 LLM、大程序库、批量采样和停滞惩罚。 |

### 2026 年 1–3 月（13 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2026-01-14 | [Agent Memory in the Second Half](https://arxiv.org/abs/2602.06052) | Wei-Chieh Huang 等 | 综述 | Agent 记忆方向的综述。 |
| 2026-01-22 | ⭐ [TTT-Discover](https://arxiv.org/abs/2601.16175) | Stanford、NVIDIA、UCSD、Together AI（Yu Sun / Carlos Guestrin / James Zou 等） | 同时改权重 | 面向单题极值发现的测试时强化学习：自适应熵效用 $J_\beta$ + `max`-`PUCT` 谱系屏蔽复用 + `LoRA` 在线更新，开源模型反超 AlphaEvolve。 |
| 2026-01-20 | [TextBFGS](https://arxiv.org/abs/2602.00059) | Zizheng Zhang 等 | 记忆与技能 | 建一个从错误到修正操作的轨迹案例库，按检索、复用、修订、保留的循环运行，在 HumanEval 和 MBPP 上测试。 |
| 2026-02-02 | [Skill-Pro](https://arxiv.org/abs/2602.01869) | Qirui Mi 等 | 记忆与技能 | 用激活、执行、终止三类条件定义技能，并用非参数 PPO 把关技能更新，在同域、跨任务、跨 Agent 设置下测试。 |
| 2026-02-10 | ⭐ [AutoHarness](https://arxiv.org/abs/2603.03329) | Google DeepMind | 改 Harness | 让模型根据游戏环境的合法性反馈反复改写动作校验代码，145 个 TextArena 游戏的合法动作率都到 100%。 |
| 2026-02-25 | [Structurally Aligned Subtask-Level Memory](https://arxiv.org/abs/2602.21611) | Kuaishou Technology | 记忆与技能 | 按子任务存经验，先按阶段类别过滤再按相似度检索；SWE-bench Verified 上平均高 4.7 个点，胜过整题级记忆。 |
| 2026-03-08 | [Agent memory survey (Du Pengfei)](https://arxiv.org/abs/2603.07670) | Pengfei Du 等 | 综述 | Agent 记忆综述，按写入、管理、读取的循环来组织。 |
| 2026-03-16 | [SWE-Skills-Bench](https://arxiv.org/abs/2603.15401) | Tingxu Han 等 | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 把 98 个公开技能配到固定代码仓，跑 3,920 组配对实验；92 个技能没有显著效果，平均通过率只从 76.6% 变到 76.9%。 |
| 2026-03-19 | ⭐ [Hyperagents](https://arxiv.org/abs/2603.19461) | Meta、UBC（Jeff Clune 等） | 谱系起点 | DGM 的前提是「解题和改自己都是写代码」，编程以外不成立。 |
| 2026-03-22 | [DomAgent](https://arxiv.org/abs/2603.21430) | Shuai Wang 等 | 记忆与技能 | 结合知识图谱和案例推理检索来写领域代码，在 DS-1000 和卡车软件上测试。 |
| 2026-03-24 | [MemCollab](https://arxiv.org/abs/2603.23234) | Yurui Chang 等 | 记忆与技能 | 发现直接把一个模型的记忆搬给另一个模型会降低表现，提出多模型对比蒸馏来解决。 |
| 2026-03-26 | [Trace2Skill](https://arxiv.org/abs/2603.25158) | Jingwei Ni 等 | 记忆与技能 | 把多条轨迹整合成技能目录；35B 模型轨迹得来的技能让 122B 模型在 WikiTableQuestions 上最多高 57.65 个点。 |
| 2026-03-30 | ⭐ [Meta-Harness](https://arxiv.org/abs/2603.28052) | Stanford、KRAFTON（Omar Khattab / Chelsea Finn 等） | 改 Harness | 让 Claude Code + Opus 4.6 翻阅以往所有候选 Harness 的源码、分数和原始轨迹，直接改写整份 Harness。 |

### 2026 年 4–6 月（23 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2026-04-14 | [Transferable Expertise via Real-World Case-Based Learning](https://arxiv.org/abs/2604.12717) | Zhenyu Ma 等 | 记忆与技能 | 从真实历史案例中抽取任务知识、分析提示和操作技能作为知识资产；六类复杂任务上不输最佳基线，任务越复杂优势越大。 |
| 2026-04-15 | [Memory Transfer Learning](https://arxiv.org/abs/2604.14004) | KAIST（通讯作者） | 记忆与技能 | 在 6 个代码基准上共用一个记忆池，平均提升 3.7%；高层洞见迁移得好，低层轨迹常导致负迁移，评测用了 Harbor。 |
| 2026-04-29 | [When Continual Learning Moves to Memory](https://arxiv.org/abs/2604.27003) | Nanyang Technological University | 检验 | 在 ALFWorld 和 BabyAI 上，原始轨迹记忆带来负向前迁移，洞见式记忆带来正迁移；负迁移主要伤在基线做不出的难题上。 |
| 2026-05-05 | [CASCADE](https://arxiv.org/abs/2605.06702) | Jilin U.、KCL、UCL、Alan Turing Inst. | 记忆与技能 | 部署时在线学习的案例推理方法，只保留成功的案例，用上下文 bandit 重排检索结果；16 个任务上宏平均成功率比零样本高 20.9%。 |
| 2026-05-07 | [From Storage to Experience](https://arxiv.org/abs/2605.06716) | Jinghao Luo 等 | 综述 | Agent 记忆综述，把发展分为存储、反思、经验三个阶段。 |
| 2026-05-07 | [SkillOS](https://arxiv.org/abs/2605.06614) | Siru Ouyang 等 | 记忆与技能 | 用强化学习训练一个技能管理员，从任务流的经验里维护外部技能库，执行任务的模型不动。 |
| 2026-05-09 | [SkillGen](https://arxiv.org/abs/2605.10999)（NeurIPS 2026，[通读笔记](../Skills/%5BNeurIPS%202026%5D%20SkillGen%20%28LMU-Notre%20Dame-Microsoft%29%20%E2%9C%85/)） | Yuchen Ma 等（LMU、Notre Dame、Microsoft Research） | 记忆与技能 | 对比成功与失败轨迹归纳出一份 Skill，逐题配对比较带与不带 Skill 的结果，按修复数减回归数挑选并决定是否上线；8 个模型留出集平均高 3.27 到 10.08 个点。 |
| 2026-05-11 | [Remember the Decision, Not the Description（DeMem）](https://arxiv.org/abs/2605.10870) | Mingxi Zou 等 | 记忆与技能 | 主张记忆应该保存对决策有影响的区分，而不是描述本身，并从率失真角度提出 DeMem。 |
| 2026-05-11 | [RubricEM](https://arxiv.org/abs/2605.10899) | Gaotang Li 等 | 同时改权重 | 在没有标准答案的深度研究任务上，用评分细则当分阶段的强化学习信号，并把轨迹蒸馏成可复用的指导。 |
| 2026-05-14 | [CAST](https://arxiv.org/abs/2605.15041) | Renning Pang 等 | 记忆与技能 | 把历史工具调用轨迹当结构化案例，用于强化学习奖励设计；BFCLv2 和 ToolBench 上执行准确率最多高 5.85 个点。 |
| 2026-05-18 | [EvoMemBench](https://arxiv.org/abs/2605.18421) | Yuyao Wang 等 | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 拿 15 种记忆方法和长上下文基线对比；长上下文基线仍很有竞争力，程序性记忆只在经验和任务结构吻合时有帮助。 |
| 2026-05-18 | [EXG](https://arxiv.org/abs/2605.17721) | Yuxin Jin 等 | 记忆与技能 | 把成功和失败经验组织成经验图。 |
| 2026-05-20 | [Mem-π](https://arxiv.org/abs/2605.21463) | Xiaoqiang Wang 等 | 记忆与技能 | 不检索经验，而是用单独强化学习训练的模型按需生成指导；在网页导航上相对提升超过 30%。 |
| 2026-05-26 | [SIA](https://arxiv.org/abs/2605.27276) | Prannay Hebbar 等 | 同时改权重 | 由一个 Feedback-Agent 同时改任务 Agent 的 Harness 和权重。 |
| 2026-05-28 | [Harness Updating Is Not Harness Benefit](https://arxiv.org/abs/2605.30621) | The Pennsylvania State University、UC Santa Cruz 等 | 检验 | 把 Harness 自进化拆成“产出有用改动的能力”和“从改动中受益的能力”两项。 |
| 2026-06-01 | [AgentCL](https://arxiv.org/abs/2606.02461) | Yiheng Shu 等 | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 把任务流分成可复用经验的依赖流、常规流和独立留出任务，指出常规任务流难以区分不同的记忆设计。 |
| 2026-06-03 | [CBR-augmented R&D-Agent](https://arxiv.org/abs/2606.05250) | Felix Stocker 等 | 记忆与技能 | 给 R&D-Agent 加带代码和质量元数据的结构化案例库；108 次检索中嵌入相似度平均 0.882，代码指纹相似度只有 0.305。 |
| 2026-06-03 | [Parthenon Law](https://arxiv.org/abs/2606.04602) | Hejia Geng 等 | 领域应用 | 六层法律 Harness 加自进化循环，在 Harvey LAB 上跑了 12,510 条轨迹。 |
| 2026-06-08 | [Self-Harness](https://arxiv.org/abs/2606.09498) | Shanghai Artificial Intelligence Laboratory | 改 Harness | 被评测的模型自己提修改：按失败轨迹的聚类结果对 Harness 配置提小改动，两个题目划分都不退步才保留。 |
| 2026-06-16 | [FinAcumen](https://arxiv.org/abs/2606.17642) | Pianran Guo 等 | 领域应用 | 带相关度阈值的选择性经验记忆，并从失败中提炼警示规则，在四个金融多模态基准上提升冻结的 8B 视觉语言模型。 |
| 2026-06-18 | [Multi-Agent Transactive Memory](https://arxiv.org/abs/2606.19911) | To Eun Kim 等 | 记忆与技能 | 建一个多个 Agent 共享的群体轨迹库，在 ALFWorld 和 WebArena 上带来提升。 |
| 2026-06-18 | [Readability does not imply transfer](https://arxiv.org/abs/2606.20363) | Yuexing Hao 等 | 检验 | 挖出的 GUI 技能可读性好，但用 GRPO 训练后技能步骤准确率只从 18.5% 升到 20.5%，关键指标还不如简单的频率先验。 |
| 2026-06-23 | [Metis](https://arxiv.org/abs/2606.24151) | Zijie Dai 等 | 记忆与技能 | 对比文本和代码经验，把反复出现的计划固化成工具；AppWorld 上准确率比 ReAct 最多高 20.6%，成本低 22.8%。 |
| 2026-06-29 | [HippoSpark](https://arxiv.org/abs/2606.29929) | Jingyao Liu 等 | 记忆与技能 | 认为整题级经验解决不了局部推理卡点，改为按状态按需检索经验；在数学、科学和代码上胜过整题级基线。 |

### 2026 年 7 月（8 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2026-07-01 | [Meta-Harness 用到 Harvey LAB](https://huggingface.co/spaces/joelniklaus/harness-optimization) | Hugging Face | 领域应用 | 把 Meta-Harness 用到 Harvey LAB 法律交付任务：DeepSeek-V4-Pro 的逐条通过率在 100 题留出测试集上从 63.4% 到 80.1%。 |
| 2026-07-04 | [HASE](https://arxiv.org/abs/2607.03935) | Haochen Luo 等 | 同时改权重 | 用 agentic RL 训练同一个模型，在多轮动作空间里既能出解答，也能改选定的 Harness 部件。 |
| 2026-07-04 | ⭐ [Lilian Weng：Harness Engineering 综述](https://lilianweng.github.io/posts/2026-07-04-harness/) | Lilian Weng（前 OpenAI 安全研究 VP） | 综述 | 目前最完整的综述性博客：Harness 的设计模式、优化对象的五个层级、覆盖的方法，以及弱评测器和 reward hacking 等七个未解问题。 |
| 2026-07-11 | [Dynamic Agent Skills survey](https://arxiv.org/abs/2607.10113) | Yubo Li 等 | 综述 | 综述 124 篇动态技能论文，提出 7 字段技能记录；指出准入和修复、验证器质量都很关键，技能多到几十上百个时平铺检索会变差。 |
| 2026-07-14 | ⭐ [Rethinking Harness Evolution](https://arxiv.org/abs/2607.12227) | UW 等（Hannaneh Hajishirzi / Noah A. Smith 等） | 检验 | 指出 Harness 进化研究没和同等预算的 test-time scaling 比，又在同一基准上既搜索又报分；Terminal-Bench 2.1 上自动进化打不过它。 |
| 2026-07-17 | ⭐ [RHI](https://arxiv.org/abs/2607.15524) | Sakana AI、UC Berkeley | 改 Harness | 在提示层面用成对反馈迭代 Harness 说明，在 30 个合成的机器学习研究任务上试验。 |
| 2026-07-28 | [SigLeak](https://arxiv.org/abs/2607.25560) | Jianing Geng 等 | 检验 | 表明能从正常轨迹重建出专有技能，重建的技能让成功率比不用技能高 6.88 个点。 |
| 2026-07-30 | [MemHarness](https://arxiv.org/abs/2607.28272) | Rong Wu 等 | 检验 | 原样回放检索到的经验常造成负迁移，改用 GRPO 训练的策略按状态重构记忆，在 ALFWorld 和 WebShop 上测试。 |

### 2026 年 8 月（13 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2026-08-03 | [HarnessCompass](https://arxiv.org/abs/2608.01918) | Beijing Institute of Technology、City University of Hong Kong 等 | 改 Harness | 带全局约束、主动反馈和逐部件优化的 Harness 进化框架。 |
| 2026-08-10 | ⭐ [ArchAgent v2](https://arxiv.org/abs/2608.09874) | Google、UC Berkeley、Google DeepMind（AlphaEvolve 原班作者） | 领域应用 | 编译前存储硬门禁 + 级联分治演化 L1D/L2/LLC 三级硬件数据预取器，DPC4 整体提速 `3.8%` 胜过人工冠军 BertiGO。 |
| 2026-08-04 | [GDPevo](https://arxiv.org/abs/2608.03764) | PrismShadow、New York University | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 评测自进化的企业任务基准，240 题、6 个领域，用规则混合保证测试增益来自训练经验。 |
| 2026-08-06 | [FinEvo-Bench](https://arxiv.org/abs/2608.06144)（[本地通读](../Domain-Agent/Finance/%5BArxiv%202608.06144%5D%20FinEvo-Bench%20%28%E5%8C%97%E8%88%AA-%E9%98%BF%E9%87%8CQwen%29%20%E2%9C%85%E2%AD%90/)） | Beihang University、Qwen DianJin Team, Alibaba Cloud Computing | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | DianJin 团队参与的金融纵向自进化基准（120 题、20 场景、配对 state-reset 对照，仅用 Qwen3.7-Max 单底座），实测 Skill-only 胜无约束 Memory+Skills、诊断反馈胜参考答案、隔离提分但混排促合规迁移。 |
| 2026-08-13 | [Beyond Final Scores](https://arxiv.org/abs/2608.13417) | Yiwei Li 等 | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 7 个前沿模型做 36 个长程研发任务，受控比较任务内和跨任务的经验复用，发现经验既可能帮忙也可能误导。 |
| 2026-08-13 | [训练 AI 科学家复现论文](https://arxiv.org/abs/2608.13331) | Damon Falck 等 | 同时改权重 | 训练模型权重去复现机器学习论文。 |
| 2026-08-14 | [HELIX](https://arxiv.org/abs/2608.13951) | The University of Hong Kong | 同时改权重 | 一个可追溯的 Harness 进化底座，设想模型和 Harness 共同进化；实际只在代码修复上跑了一轮。 |
| 2026-08-17 | [ClawGym II](https://arxiv.org/abs/2608.16798) | IQuest Research、Renmin University of China | 同时改权重 | 把 Harness 当黑盒做强化学习，ClawGym-Bench 的 Pass@1 提高 9.98 和 14.81 分。 |
| 2026-08-20 | [EnvHarness](https://arxiv.org/abs/2608.19880) | Chengsong Huang 等 | 其他 | 给静态环境套一层可编程组件，针对被测策略的弱点改造环境、保留原判分器；改的是环境，不是 Harness。 |
| 2026-08-24 | ⭐ [Prime Agent](https://arxiv.org/abs/2608.23552) | Princeton University、Prime Intellect 等 | 改 Harness | 单次运行内自改进的开源 Harness，ARC-AGI-3 RHAE Best@1 从 30% 到 95.5%。 |
| 2026-08-26 | [JIT-Agent](https://arxiv.org/abs/2608.25593) | NUS、EverMind AI、NTU（Guibin Zhang 等） | 改 Harness | 训练 27B 生成器按题现写四模块 Harness 给别的模型执行，含修复和在线演化训练（2026-12-02 补录）。 |
| 2026-08-27 | [BCIT（Knowing When Not to Reuse）](https://arxiv.org/abs/2608.26730) | Tingyun Li 等 | 领域应用 | 后训练中的条件式经验迁移，判断何时不该复用，在金融推理、text-to-SQL 和函数调用上减少有害的权重更新。 |
| 2026-08-31 | [AutoSciRub](https://arxiv.org/abs/2608.31076) | Xuehai Wang 等 | 评分与验证 | 研究任务开始前先归纳可执行评分细则，再用它指导执行和修订。 |

### 2026 年 9 月（18 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2026-09-22 | [AIDE²](https://arxiv.org/abs/2609.26457) | Weco AI 等 | 改 Harness | 双层公私信号分离演化科研 Agent 源码，把 reward hacking 从 55% 压至 32% |
| 2026-09-02 | [PROCTOR](https://arxiv.org/abs/2609.02246) | Vansh Wahi 等 | 检验 | 记录提示自动优化中评测信号失效的 11 种方式，主张所有改动另过确定性的门。 |
| 2026-09-03 | [BizSage](https://arxiv.org/abs/2609.22235) | The Hong Kong University of Science and Technology | 领域应用 | 面向经济和商科研究的多 Agent 框架，把评审反馈里的失败模式提炼成可复用策略。 |
| 2026-09-04 | [Memory portability study](https://arxiv.org/abs/2609.05339) | Ankit Goyal 等 | 检验 | 检验换写入模型后记忆是否还能用：固定模式的知识图谱几乎不变，自由文本笔记则变化 +9.91 或 −13.28 个点。 |
| 2026-09-08 | [On-Policy Correction](https://arxiv.org/abs/2609.09134) | Salesforce AI | 同时改权重 | 在进化后的 Harness 下模仿专家轨迹，七个企业任务全部退步 4 到 30 分；改成只重写出错的那一轮。 |
| 2026-09-11 | ⭐ [Asclepius](https://arxiv.org/abs/2609.13543) | MIT、Harvard Medical School | 领域应用 | 急诊模拟里，Harness 在两班之间改写操作手册；没见过的批次上关键动作正确率提高 22%。 |
| 2026-09-12 | [HarnessBandit](https://arxiv.org/abs/2609.13739) | Harbin Institute of Technology、Alibaba Cloud | 同时改权重 | 多 Harness 训练时每步选哪个 Harness 的调度器。 |
| 2026-09-14 | [ModularRSI](https://arxiv.org/abs/2609.14857) | Beihang University、University of Manchester 等 | 改 Harness | 把 Terminus-2 拆成五个模块分别进化，用同题成败轨迹对比定位改动，只在自建的 120 道与基准不相交的题上进化。 |
| 2026-09-16 | [CHASE](https://arxiv.org/abs/2609.18366) | University of Chinese Academy of Sciences、National University of Singapore 等 | 改 Harness | 加一个 Challenger 找"不改题意但让增益消失"的协议改动，用来约束更新。 |
| 2026-09-17 | [FINSKILLOPS](https://arxiv.org/abs/2609.19680) | SimpleWay.AI、McGill 等 | 领域应用 | SEC 财报问答上线后的技能维护。 |
| 2026-09-21 | ⭐ [RRSI](https://arxiv.org/abs/2609.24972) | Google Cloud AI Research、UNC、Stanford 等（Tomas Pfister 等） | 改 Harness | 离线进化的 Harness 在进化集上涨分、换基准不涨；RRSI 限制每轮改多少、凭什么留下，换到三个别的基准平均从 39.7 到 43.6。 |
| 2026-09-26 | [MUFASA](https://arxiv.org/abs/2609.32746) | Kelvin J. L. Koa 等 | 领域应用 | 金融估值公式的多 Agent 符号发现，带经验记忆。 |
| 2026-09-27 | [LiteEvo](https://arxiv.org/abs/2609.33146) | Seoul National University | 改 Harness | 低成本的 Harness 进化，从轨迹挖可复用组件并存入带版本的库。 |
| 2026-09-29 | [Multi-Task Self-Evolving Harnesses](https://arxiv.org/abs/2609.38372) | Qiankai Xu 等 | 改 Harness | 同一个冻结的模型既解题又改 Harness，每批任务来自五个领域；49 行的起始 Harness 进化后域内提高约 5 分。 |
| 2026-09-29 | [VACE](https://arxiv.org/abs/2609.37105) | Huawei ICT AI Competence Center | 同时改权重 | 交替做 agentic RL 和 Harness 修订，候选 Harness 要在新检查点上通过验证集比较才保留。 |
| 2026-09-30 | [Better Deck or Different Judge?](https://arxiv.org/abs/2609.39958) | AIData2Action、TW3 Partners | 检验 | 回顾性检验用 LLM 裁判指导投行演示文稿 Harness 迭代是否可靠。 |
| 2026-09-30 | ⭐ [ScholarEvolve](https://arxiv.org/abs/2609.40169) | UC Santa Barbara、Microsoft | 改 Harness | 让 Harness 进化方向来自研究文献。 |
| 2026-09-30 | [STITCH](https://arxiv.org/abs/2609.38912) | University of Illinois Urbana-Champaign、University of Michigan | 改 Harness | 测试时按题目挑选并拼装可复用的 Harness primitive。 |

### 2026 年 10 月（52 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2026-10-05 | [MESH-Harness](https://arxiv.org/abs/2610.05300) | — | 改 Harness | 接口化模块槽位 + LinUCB Bandit 组合搜索，40 次预算下击败整块代码改写且成本降 44.2% |
| 2026-10-08 | ⭐ [MASS](https://arxiv.org/abs/2610.12176) | UC Berkeley、Sakana AI | 同时改权重 | 交替演化多智能体工作流与 LoRA SFT 内化协作轨迹（27B 模型 119 条轨迹内化委派） |
| 2026-10-26 | [Skill∞](https://arxiv.org/abs/2610.35434) | — | 记忆与技能 | meta-skill 递归改写任务 Skill 与自身，提出裸模型已高分题挂 Skill 反而倒退的 Category A 铁律 |
| 2026-10-01 | [Harness Annealing](https://arxiv.org/abs/2610.01235) | Yingxuan Yang 等 | 同时改权重 | 用逐步变弱的 Harness 训练，让模型自己承担原来由 Harness 做的控制决定。 |
| 2026-10-02 | [HAD](https://arxiv.org/abs/2610.02858) | KAIST AI | 同时改权重 | 蒸馏时只学教师在 Harness 之外多出来的部分。 |
| 2026-10-02 | ⭐ [VERSE](https://arxiv.org/abs/2610.02616) | MIT、Amazon | 改 Harness | 优化器连自己的工具和提示也改；结论是没有基于执行的验证时，这种自进化无效。 |
| 2026-10-04 | [CIG](https://arxiv.org/abs/2610.05039) | Nanyang Technological University、Tongyi Lab, Alibaba Group | 改 Harness | 把进化状态存成 Evidence、Hypothesis、Intervention、Outcome 四类节点的图。 |
| 2026-10-05 | ⭐ [从生产轨迹挖技能](https://arxiv.org/abs/2610.05777) | MIT、Microsoft | 记忆与技能 | 比较挖掘技能时的证据类型和技能形式，哪种好取决于领域。 |
| 2026-10-07 | [CoTrace](https://arxiv.org/abs/2610.10426) | UC San Diego、Salesforce AI Research 等 | 同时改权重 | 按 Harness 匹配训练轨迹的数据配方。 |
| 2026-10-07 | [Harness 是唯一可改的面](https://arxiv.org/abs/2610.10629) | Digital Economy Lab | 领域应用 | 主张信贷流水线的自进化只能改 Harness；仿真里带准入门的循环从 7,449 个候选里放行 144 个，没有一个有害。 |
| 2026-10-08 | [Double Ratchet](https://arxiv.org/abs/2610.11464) | AWS Forward Deployed Engineering、HSBC Technology Center China | 评分与验证 | 验证器由可检查的确定性缺陷检测器组成；发现永远判通过的验证器也能训出同样高分的技能，所以下游分数证明不了验证器是对的。 |
| 2026-10-08 | ⭐ [Harness 进化到顶之后](https://arxiv.org/abs/2610.11655) | UC Berkeley 等 | 同时改权重 | 按失败构成决定改 Harness 还是训权重：过程失败交给 Harness，内容失败交给权重。 |
| 2026-10-08 | ⭐ [HarnessSQL](https://arxiv.org/abs/2610.12274) | HKUST、Microsoft Research 等 | 同时改权重 | 在目标 SQL Harness 内做 SFT 加 RL，Spider 2.0-SQLite 上 Qwen3-8B 从 15.5% 到 45.2%。 |
| 2026-10-09 | [ClawLoop](https://arxiv.org/abs/2610.14118) | Hansi Yang 等 | 同时改权重 | 不依赖教师模型的任务合成、训练、诊断闭环；训练的是权重，Harness 不变。 |
| 2026-10-09 | [Evo²](https://arxiv.org/abs/2610.13025) | University of Illinois Urbana-Champaign 等 | 同时改权重 | 同时训练两个模型：一个写 Harness 改动，一个诊断改动的效果；Polyglot 上 82.1%。 |
| 2026-10-09 | ⭐ [Harness²](https://arxiv.org/abs/2610.14224) | Northwestern University、Google Cloud AI Research（Tomas Pfister 等） | 改 Harness | 在没有标准答案和判分器的任务流里边做边改 Harness：每题先跑参照，再提通用和领域两份修改并试跑，做完把经过写进经验库。 |
| 2026-10-10 | [EvoCowork](https://arxiv.org/abs/2610.14828) | Peking University、Sun Yat-sen University 等 | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 240 题办公任务基准，专门测 Harness 级自进化。 |
| 2026-10-10 | ⭐ [Harmony Harness](https://arxiv.org/abs/2610.15150) | Google Cloud AI Research、Google DeepMind 等 | 改 Harness | 多目标进化，通用机制和基准专用适配分开进化。 |
| 2026-10-10 | [RSI 综述：两个视角](https://arxiv.org/abs/2610.14625) | PrismShadow、Peking University 等 | 综述 | 递归自我改进方法的综述，按九个维度分类。 |
| 2026-10-10 | [按模型能力改写技能](https://arxiv.org/abs/2610.33024) | University of Chinese Academy of Sciences、UC Santa Cruz 等 | 记忆与技能 | 技能对强模型有用、对弱模型有害（+31.1 分对 −8.8 分）；按模型改写技能后各模型提高 2.0 到 5.1 分。 |
| 2026-10-12 | [EvoQuantLab](https://arxiv.org/abs/2610.17130) | HKUST、Microsoft 等 | 领域应用 | 因子发现的双层自进化，评分是样本外回测收益。 |
| 2026-10-12 | [T2A](https://arxiv.org/abs/2610.16725) | University of Pennsylvania、Harbin Institute of Technology, Shenzhen 等 | 改 Harness | 从轨迹诊断该改哪个组件，并检查目标题变好、成功题不退步、改动被触发。 |
| 2026-10-13 | [UCoE](https://arxiv.org/abs/2610.17609) | Oregon State University、Pennsylvania State University 等 | 评分与验证 | 不训练模型，让可执行的验证器程序和程序性记忆一起进化。 |
| 2026-10-14 | [CODA](https://arxiv.org/abs/2610.20845) | Alibaba Token Hub, Alibaba Group | 同时改权重 | 策略只会用和它一起训出来的技能库；技能库漂移后，最坏情况下成功率低 5 到 13 分。 |
| 2026-10-14 | [HPD](https://arxiv.org/abs/2610.20261) | Nanjing University | 同时改权重 | 把 Harness 的运行时语义写成控制文档当训练目标。 |
| 2026-10-14 | [Interlock](https://arxiv.org/abs/2610.19686) | Linji Hao 等 | 同时改权重 | 合成任务再微调模型，JobBench 和 Harvey LAB 上有提升；训练的是权重，不改 Harness。 |
| 2026-10-15 | [HDA](https://arxiv.org/abs/2610.22466) | Amazon、New York University | 检验 | 把 Harness 进化的增益拆成过拟合、多花算力、剩余三块。 |
| 2026-10-15 | ⭐ [Terminal-RSI](https://arxiv.org/abs/2610.22192)（[本地卡片](./%5BArxiv%202610.22192%5D%20Terminal-RSI%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-NUS%29%20%E2%9C%85%E2%AD%90/)） | Tencent HY LLM Frontier（Haitao Mi / Leowei Liang × NUS 颜水成等） | 同时改权重 | 27B 终端模型交替做 Recursive Self-Rewrite 轨迹自重写蒸馏与 PPO 策略精炼（Recursive Policy-Refine）。 |
| 2026-10-16 | [Reward Engine](https://arxiv.org/abs/2610.22915) | Huawei openJiuwen Team | 评分与验证 | 从任务和轨迹构造一套冻结的测试加评分细则，WorkBuddy Bench Office 的 Pass³ 从 45.0% 到 54.0%。 |
| 2026-10-16 | ⭐ [Self-HPO](https://arxiv.org/abs/2610.22791) | Microsoft Research、University of Virginia | 同时改权重 | 策略自己提 Harness 改动，和强化学习交替进行；联合起来的增益大于两者之和。 |
| 2026-10-17 | [DataPraxis](https://arxiv.org/abs/2610.26924) | Nan Jia 等 | 同时改权重 | 合成分析任务再训练模型，JobBench 得 51.9；训练的是权重，不改 Harness。 |
| 2026-10-18 | [CoEvo-RSI](https://arxiv.org/abs/2610.25078) | National University of Singapore、A*STAR 等 | 同时改权重 | 处理 Harness 与模型能力不匹配，协调 Harness 开发和检查点选择。 |
| 2026-10-19 | [AllPath](https://arxiv.org/abs/2610.26662) | Independent Researcher | 领域应用 | 给会自我修订的交易 Agent 加三层验证；最有教训的一次事故通过了所有门，靠人发现。 |
| 2026-10-19 | [HarnessPro](https://arxiv.org/abs/2610.26770) | Tsinghua University、Z.AI 等 | 改 Harness | 不用真值标签，同时给出轻、中、重三档 Harness；比 RHO 通过率高 2.0 个百分点、成本低 26.1%。 |
| 2026-10-19 | [HarnessRL](https://arxiv.org/abs/2610.26426) | Alibaba Token Hub, Alibaba Group 等 | 同时改权重 | 训练用的 Harness（任务采样、指引、评分标准）随策略一起进化；指出评分细则当奖励会随训练失效。 |
| 2026-10-19 | ⭐ [More Memory, Worse Agents](https://arxiv.org/abs/2610.27406)（[本地卡片](./%5BArxiv%202610.27406%5D%20More-Memory-Worse-Agents%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)） | Indiana University、Tencent HY（Ruhan Wang 等） | 检验 | 发现错误会经抽象、执行、再抽象的循环重现，提出只存原始轨迹和结果、按需生成指导的 Anti-Persistence，留出集成功率更高。 |
| 2026-10-20 | [Elicitation or Expansion?](https://arxiv.org/abs/2610.27889) | FuriosaAI、Yonsei University 等 | 检验 | 把 Harness 优化的增益分成更稳和更广两种；pass@1 上的优势在尝试次数增多后会反转。 |
| 2026-10-20 | [MaD-RSI](https://arxiv.org/abs/2610.28201) | Beijing Institute of Technology、Tsinghua University 等 | 改 Harness | 用多个模型的失败轨迹共同优化一个共享 Harness。 |
| 2026-10-20 | [Object-Oriented Harness](https://arxiv.org/abs/2610.28380) | Gaotang Li 等 | 改 Harness | 训练时用继承的方式进化出一族专用 Harness，测试时由路由器给每道题选一个；三个长程基准上最多高 15 个百分点。 |
| 2026-10-20 | ⭐ [RiseHarness](https://arxiv.org/abs/2610.27435)（[本地卡片](./%5BArxiv%202610.27435%5D%20RiseHarness%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)） | Tencent HY LLM Frontier（Haitao Mi / Leowei Liang 等 × IU / UMD / NUS） | 改 Harness | 只看同配置下时成时败的临界题，用成功运行做参照，并从别的开源 Harness 框架借实现。 |
| 2026-10-20 | [SSR](https://arxiv.org/abs/2610.28815) | Michigan State University、Snap Inc. | 改 Harness | 进化任务池变大时现有方法变差，改进证据选择后通过率随任务池从 64.3% 升到 68.3%。 |
| 2026-10-20 | [审计 RSI 的评测证据](https://arxiv.org/abs/2610.27610) | Stevens Institute of Technology、University of Massachusetts Boston | 检验 | 对 114 篇 RSI 研究做全文编码：只有 22% 对整个循环重跑两次以上，60% 在未用于选择的任务上评测。 |
| 2026-10-21 | [ARC-AGI-3 上的自改 Harness 对照](https://arxiv.org/abs/2610.30499) | Amazon、TU Dresden 等 | 检验 | ARC-AGI-3 上 27 条谱系的对照研究：两次自我修订在留出游戏上平均只提高 2.80 分，区间包含 0。 |
| 2026-10-21 | [Harness Scaling](https://arxiv.org/abs/2610.29458) | Fei Bai 等 | 同时改权重 | 把 Harness 多样性当作 agentic RL 的扩展维度。 |
| 2026-10-22 | [HERD](https://arxiv.org/abs/2610.31401) | Xun Sun 等 | 同时改权重 | Harness 侧提炼技能，参数侧做带漂移约束的蒸馏。 |
| 2026-10-25 | [Continual Learning Exam](https://arxiv.org/abs/2610.33956) | Haoyu Zhao 等 | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 120 道专业工作题，每题五级逐级通关，覆盖 89 个岗位。 |
| 2026-10-26 | [HaMo](https://arxiv.org/abs/2610.34724) | Zhen Bi 等 | 同时改权重 | 经验卡片检索加参数训练，用于 Web Agent 持续学习。 |
| 2026-10-26 | [编程 Agent 的 Harness 怎么自进化](https://arxiv.org/abs/2610.34938) | Singapore Management University、Heidelberg University | 检验 | Claude Code 回顾会话后提出的 Harness 改动里，评测的 7 次中只有 2 条消除了目标问题。 |
| 2026-10-27 | [CoHARL](https://arxiv.org/abs/2610.36469) | University of North Carolina at Chapel Hill 等 | 同时改权重 | 一个共享策略配一群 Harness，强化学习训练中持续改 Harness 代码；SWE-rebench 27.6%。 |
| 2026-10-27 | [RuHarness](https://arxiv.org/abs/2610.36826) | Harbin Institute of Technology、Tsinghua University | 评分与验证 | 评分细则和 Harness 一起进化，每轮用最能区分成败的 10 条细则指导修改。 |
| 2026-10-28 | [Masked Erosion](https://arxiv.org/abs/2610.38392) | University of Macau、Tsinghua University | 检验 | 只看任务成功率的接受门会悄悄删掉重叠的安全防护。 |
| 2026-10-29 | [KARMA](https://arxiv.org/abs/2610.39884) | Alibaba International Digital Commerce Group | 领域应用 | 只进化知识模块、不训练模型；留出分数从 30.19 到 39.15，跨领域直接使用平均高 8.54 分。 |

### 2026 年 11 月（26 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2026-11-01 | [Latent Harness](https://arxiv.org/abs/2611.01415) | HKUST、Southeast University 等 | 同时改权重 | 把 Harness 行为蒸馏成秩 8 的激活偏移，推理时不带 Harness 文本。 |
| 2026-11-01 | [ParetoSaddler](https://arxiv.org/abs/2611.02079) | University College London、POSTECH 等 | 改 Harness | 质量和成本联合优化，用 Bayesian bootstrap 筛候选。 |
| 2026-11-01 | [Zep Agent Skills（Learning by Doing）](https://arxiv.org/abs/2611.01386) | Zep AI | 记忆与技能 | 从强验证过的成功轨迹自动编译带证据引用的技能，导出为 SKILL.md；让 3 个较弱执行者提升 4.5 到 18.8 分。 |
| 2026-11-02 | [CARE](https://arxiv.org/abs/2611.02839) | Yanbei Jiang 等 | 领域应用 | 生产客服 Agent，先把失败归因到模型还是 Harness 组件，再分别修复或自蒸馏。 |
| 2026-11-02 | [Recursa](https://arxiv.org/abs/2611.04035) | Alibaba Research | 领域应用 | 靠知识库自我改进来适应新领域；Harvey LAB 一个子集的留出题全过率从 30.0% 到 55.0%。 |
| 2026-11-03 | [EvoML](https://arxiv.org/abs/2611.04180) | University of Auckland 等 | 领域应用 | 以专家流程为底的技能库在运行间进化，每阶段过验证门。 |
| 2026-11-03 | [Harness-S](https://arxiv.org/abs/2611.04277) | Shanghai Jiao Tong University、Xiaohongshu Inc. 等 | 同时改权重 | 用一池兄弟 Harness 救回失败题，把引出的行为训进一个策略。 |
| 2026-11-03 | [Meta²](https://arxiv.org/abs/2611.05139) | Lingzhi Yuan 等 | 改 Harness | 离线学一份何时该改 Harness 的指引，在线时每题内决定 KEEP 或 EVOLVE，改动只对当前题生效。 |
| 2026-11-03 | [ReScopeBench](https://arxiv.org/abs/2611.05450) | Shijue Huang 等 | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 18 个交互环境、20 个模型，环境会悄悄变化；保留的经验能提高表现，但 Agent 很难让经验保持最新。 |
| 2026-11-04 | [HarnessFlow](https://arxiv.org/abs/2611.06254) | South China University of Technology、Fudan University 等 | 改 Harness | 用 MCTS 在细化树上搜索完整 Harness，六个基准平均 69.48%，比 Meta-Harness 高 3.95 个百分点。 |
| 2026-11-04 | [LegalEvolver](https://arxiv.org/abs/2611.06381) | Renmin University of China | 领域应用 | 法律判决预测：交替优化评分细则和细则引导的强化学习，训练的是权重。 |
| 2026-11-05 | [DeCAF](https://arxiv.org/abs/2611.08723) | Arizona State University、Adobe | 改 Harness | 把提示、拓扑、选模型、工具策略分维度优化再合成，用按角色生成评分细则的轨迹评估器定位薄弱组件。 |
| 2026-11-05 | [FinEvolveKG](https://arxiv.org/abs/2611.08643) | Domyn | 领域应用 | SEC 10-K 知识图谱构建，只允许 GEPA 改角色策略块，通用块不变。 |
| 2026-11-06 | [Flex-RSI](https://arxiv.org/abs/2611.08946) | Flex-RSI Team | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 视觉和机器人任务上的 RSI 基准。 |
| 2026-11-08 | [JoMoHa](https://arxiv.org/abs/2611.11499) | The University of Hong Kong、Salesforce AI Research | 同时改权重 | 用 RL 同时训练生成 Harness 的 Engineer 和执行任务的 Solver。 |
| 2026-11-08 | [冻结权重下的 Agent 自改进](https://arxiv.org/abs/2611.11342) | Hopit AI、Overlayy | 检验 | 检验"看失败轨迹"比同预算搜索多带来多少：客服决策题上多 4.0 个百分点，完整对话上没有显示出提升。 |
| 2026-11-10 | [Coding Agent Memory Post-Training II](https://arxiv.org/abs/2611.14009) | Lirui Luo 等 | 记忆与技能 | 把什么时候写笔记、什么时候读回当作策略的一部分来训练。 |
| 2026-11-10 | [The RSI Tax](https://arxiv.org/abs/2611.13524) | Peking University | 检验 | 把自改进过程的 token 成本算进总账。 |
| 2026-11-11 | [VbD](https://arxiv.org/abs/2611.15276) | Ant International、Zhejiang University | 评分与验证 | 单题内同时进化执行者和评估者的 Harness，不用外部反馈。 |
| 2026-11-11 | [规则进 Harness，可靠性进权重](https://arxiv.org/abs/2611.15268) | Brightendata | 同时改权重 | 把规则写进技能、把可靠性训进权重；τ²-bench 零售域 pass¹ 提高 12.5 分。 |
| 2026-11-13 | [ModHarness-RL](https://arxiv.org/abs/2611.18533) | Zelin He 等 | 同时改权重 | 把 Harness 的压缩和引导做成随 RL 训练进化的程序。 |
| 2026-11-13 | ⭐ [SIM](https://arxiv.org/abs/2611.18856) | Google Cloud AI、Google DeepMind 等 | 改 Harness | 把每次改动的经过记成自改进记忆；模型或基准换了以后，靠这份记忆接着进化 Harness。 |
| 2026-11-17 | ⭐ [GUARD](https://arxiv.org/abs/2611.23476) | Google Cloud AI Research（Chen-Yu Lee / Yanfei Chen 等） | 改 Harness | 不用外部评分的持续 Harness 进化：把任务拆成执行前自检项，收益大于退化才保留改动。 |
| 2026-11-18 | [AHE-Beta](https://arxiv.org/abs/2611.24924) | Fudan University、Peking University 等 | 改 Harness | 用模拟用户提 issue、多角色 Agent 团队把需求实现成 Harness 改动，合并不看基准分。 |
| 2026-11-18 | [BaseRSI](https://arxiv.org/abs/2611.24578) | CUHK-Shenzhen、National University of Singapore 等 | 同时改权重 | 视觉语言模型用免训练的权重编辑把 Harness 的作用写进权重。 |
| 2026-11-19 | [Beyond Weight Updates](https://arxiv.org/abs/2611.25380) | Independent Researcher | 改 Harness | 冻结权重，用 GEPA 为每个领域进化一个可加载的 Harness adapter，再与 RL 权重组合。 |
### 2026 年 11 月 19 日–12 月 2 日（补录，30 篇）

> 检索范围：arXiv API 截至 `2026-12-02`（去重后精选通用 Agent 自进化、Harness 演化、Skill 演化、有效性检验与安全验证核心论文，不含过窄垂域工程应用）。

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2026-11-19 | [Evolve Where It Matters](https://arxiv.org/abs/2611.25429) | MBZUAI、U. Liverpool 等 | 记忆与技能 | 覆盖率引导的 Agent Skill 自进化，定位真正影响执行的薄弱指令再定向改写 |
| 2026-11-20 | ⭐ [Demystifying the Autoresearch Harness](https://arxiv.org/abs/2611.28244) | HKUST、U. Tokyo、NTU、NVIDIA AI Technology Center（Yangqiu Song / Simon See 等） | 检验 | 拆解科研自进化 Agent 的 Harness 机制，量化上下文与 Skill 各自对自进化的贡献 |
| 2026-11-21 | [STRIDE](https://arxiv.org/abs/2611.28907) | Shixin Hong 等 | 同时改权重 | 战略到战术的分层检索引导 Skill 披露与演化，替代扁平技能池提升 Agentic RL |
| 2026-11-21 | ⭐ [HyperHarness](https://arxiv.org/abs/2611.29062) | Notre Dame、UCSB、Microsoft（Meng Jiang 等） | 改 Harness | 从用户历史学习按人生成个性化 Agent Harness（记忆与控制代码），替代全员共用固定工作流 |
| 2026-11-22 | [Which Failure Does an Intervention Repair?](https://arxiv.org/abs/2611.29290) | Zihan Jin 等 | 检验 | 系统分析 Skill、Harness 与推理预算干预分别修复哪类失败，以及自进化 Skill 在何处停滞 |
| 2026-11-22 | [DoppelVet](https://arxiv.org/abs/2611.29306) | UNSW Sydney 等 | 评分与验证 | 面向自进化 Agent 的对比式安全校验，防止误批的记忆/技能更新污染后续所有行为 |
| 2026-11-22 | [Fin-RSI](https://arxiv.org/abs/2611.29716) | Wanghao Ye 等 | 领域应用 | 面向金融 LLM Agent 的统一技能库、核验检查与递归自改进闭环 |
| 2026-11-23 | [Beyond Self-Consistency: RSI at Test Time](https://arxiv.org/abs/2611.30965) | Shanghai Jiao Tong University、Shanghai AI Lab | 改 Harness | 在无标签测试题上用测试时递归自改进替代独立多路采样（Self-Consistency） |
| 2026-11-24 | ⭐ [AGL-SKILL: Coding Harnesses as Agentic Optimizers](https://arxiv.org/abs/2611.31794)（[本地卡片](../Skills/%5BArxiv%202611.31794%5D%20AGL-SKILL%20%28Microsoft%29%20%E2%AD%90/)） | Microsoft Research Asia（Ryan Tsui / Yuge Zhang / Yuqing Yang） | 改 Harness | 把编码 Harness 本身当作 Agentic 优化器来自动迭代可复用 Skill（工作流、代码与提示词） |
| 2026-11-24 | [Evolve to Learn](https://arxiv.org/abs/2611.32390) | USTC、Alibaba、NUS | 同时改权重 | 梯度对齐的经验演化，通过 On-Policy 自蒸馏把测试时演化经验稳定写回模型权重 |
| 2026-11-24 | [VISE](https://arxiv.org/abs/2611.32480) | HKUST、HIT 等 | 记忆与技能 | 无任务判分器下的 Skill 自进化，直接利用工具实现本身返回的反馈修正技能工作流 |
| 2026-11-24 | [RecurSciBench](https://arxiv.org/abs/2611.32508) | Wenxi Xu 等 | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 面向数据驱动科研自动化的递归自改进（RSI）评测基准 |
| 2026-11-25 | ⭐ [Failure Broadens, Success Sharpens](https://arxiv.org/abs/2611.33612) | University of Washington、Microsoft | 记忆与技能 | 双极性程序记忆用于工具 Agent 持续适应：失败轨迹拓宽探索边界，成功轨迹收敛执行精度 |
| 2026-11-25 | [RegHarness](https://arxiv.org/abs/2611.33739) | Xiamen University Malaysia 等 | 改 Harness | 为 Code-as-Policy Agent 规范「步级动作 → 跨轮技能」的持久化留存门控 |
| 2026-11-25 | [TransHarness](https://arxiv.org/abs/2611.33757) | HUST、China Unicom 等 | 改 Harness | 直面基准过拟合问题，探索可跨任务迁移的 Harness 演化机制 |
| 2026-11-25 | [When Skills Fail to Compose](https://arxiv.org/abs/2611.34398)（[本地卡片](../Skills/%5BArxiv%202611.34398%5D%20When-Skills-Fail-to-Compose/)） | Yan Lin 等 | 检验 | 研究独立学到的多个技能在组合时的兼容性冲突与遗忘问题 |
| 2026-11-25 | [EvoLink-Bench](https://arxiv.org/abs/2611.34400) | Wei Chen 等 | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 评估自进化 Agent 在长程相互依赖任务流中持续学习能力的评测基准 |
| 2026-11-26 | [EvoMoSkill](https://arxiv.org/abs/2611.35621) | Zhejiang University（Huajun Chen 等） | 记忆与技能 | 把 Agent Skill 视为可训练外部参数，演化混合技能库（Mixture-of-Skills） |
| 2026-11-26 | [MemRSI](https://arxiv.org/abs/2611.36706) | Litong Liu 等 | 同时改权重 | 通过策略—Harness 递归协同演化训练自改进记忆 Agent |
| 2026-11-27 | [Self-Regression-Test](https://arxiv.org/abs/2611.36802) | Xinjian Yi 等 | 评分与验证 | 为 Skill 自进化 Agent 引入持久行为契约与自回归测试，防单次改写悄悄破坏其他任务 |
| 2026-11-27 | [G-Skill](https://arxiv.org/abs/2611.36935) | Xiamen University 等 | 同时改权重 | 图结构承载的技能演化框架，替代孤立轨迹蒸馏以提升 Agentic RL 泛化 |
| 2026-11-27 | [What Improves, Who Drives It: RSI Roadmap](https://arxiv.org/abs/2611.37168) | Jilin University 等 | 综述 | 面向可靠递归自改进（RSI）的系统路线图，梳理「改进什么」与「谁来驱动」两维谱系 |
| 2026-11-27 | [SkillACE](https://arxiv.org/abs/2611.37670) | Peking University（Yansong Feng 等） | 记忆与技能 | 基于自适应错误分类体系的细粒度 Agent 技能自进化 |
| 2026-11-28 | ⭐ [Multi-Agent Harness Optimization](https://arxiv.org/abs/2611.38998) | NUS、USTC、CMU、PolyU | 改 Harness | 在节点、边与图三个层级联合优化多智能体系统的执行与协作 Harness |
| 2026-11-28 | [Causality-Driven RSI Agents](https://arxiv.org/abs/2611.39123) | UIC 等（Philip S. Yu 等） | 改 Harness | 针对奖励查询本身有代价/副作用的场景，用因果驱动探索做递归自改进 |
| 2026-11-29 | [Agent Skills Under Change](https://arxiv.org/abs/2611.39662) | Alibaba Group、SUSTech 等 | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/README.md)） | 针对事实/工具/策略动态变化场景的 Skill 生命周期基准与坐标引导更新 |
| 2026-11-29 | [Where Self-Evolving Memory Systems Lose Their Gains](https://arxiv.org/abs/2611.39847) | Bowen Fang 等 | 检验 | 剖析自进化记忆循环为何前期涨分、随后平台化停滞甚至掉分的失败模式 |
| 2026-11-30 | [Pushing the Error Frontier (RSI Self-Distillation)](https://arxiv.org/abs/2611.40408) | Renmin University of China | 同时改权重 | 面向长程 Agent 的前沿对齐自蒸馏，攻克前期顺利、后期卡死的误差前沿 |
| 2026-11-30 | [Local-First RSI](https://arxiv.org/abs/2611.40944) | Huawei | 改 Harness | 完全跑在消费级 Apple Silicon 上的确定性验证器本地自改进闭环（LDV-RSI） |
| 2026-11-30 | [EnvOpt](https://arxiv.org/abs/2611.41901) | Zisu Huang 等（Chong Luo / Dongdong Chen 等） | 同时改权重 | 闭环环境优化的数据驱动 RSI：把工具 Agent 演化出的可执行环境持续反哺后训练 |

### 2026 年 12 月初补录（4 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2026-09-14 | [RSIAgent](https://arxiv.org/abs/2609.15364) | Sibo Zhu / Biwei Huang 等 | 改 Harness | 免训练 Curriculum-Actor-Verifier + broad-then-deep 自主探索因果记忆，Kimi-K3/GLM-5.3 在 OSWorld-v2 反超 GPT-6 |
| 2026-10-23 | [RSI-Opt](https://arxiv.org/abs/2610.32026) | Binghang Lu / Guang Lin 等 | 改 Harness | 面向神经网络训练的 RSI 优化器 Agent，演化 Prompt/手册/代码库/决策节拍，PDE 误差降 `2.7×–8.8×` |
| 2026-10-26 | [Trustworthy RSI Survey](https://arxiv.org/abs/2610.35193) | Jiayue Pu / Jun Xu 等 | 综述 | 可信 RSI 综述：四主题 × 三视角 × S1–S4+RI 分阶段风险、约束保持与可控性框架 |
| 2026-12-01 | [MESH](https://arxiv.org/abs/2612.00733) | Sizhe Tang / Tian Lan | 改 Harness | 显式全局假设信念（Beliefs）与候选解双层共演化，MLGym & MLE-bench 19 题拿 17 项第一 |

### 2026 年 12 月 4 日大厂掌门人与核心基线补录（12 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2025-10-13 | ⭐ [Context-Folding (FoldAgent)](https://arxiv.org/abs/2510.11967)（[本地卡片](./%5BArxiv%202510.11967%5D%20Context-Folding%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)） | ByteDance Seed（Weiwei Sun 等） | 同时改权重 | 主动在工作流中切出子分支并在返回时折叠过程轨迹为摘要，端到端 RL 学何时折叠以扩展长程预算。 |
| 2026-04-28 | ⭐ [AHE / NexAU-AHE](https://arxiv.org/abs/2604.25850)（[本地卡片](./%5BArxiv%202604.25850%5D%20AHE%20%28%E5%A4%8D%E6%97%A6-%E5%8C%97%E5%A4%A7%29/)） | Fudan University、Peking University、Shanghai Qiji Zhifeng | 改 Harness | 7 组件文件级解耦 + 组件/经验/决策三层可观测性闭环演化，`Terminal-Bench 2.0` 公开榜首（`84.7%`）。 |
| 2026-06-12 | [HarnessX](https://arxiv.org/abs/2606.14249)（[本地卡片](./%5BArxiv%202606.14249%5D%20HarnessX/)） | Darwin Agent Team | 改 Harness | 9 维类型化原语代数合成 + AEGIS 轨迹演化工坊，并把轨迹反哺底座模型微调（`RRSI` 四先驱基线之一）。 |
| 2026-07-06 | ⭐ [EdgeBench](https://arxiv.org/abs/2607.05155)（[本地卡片](../Evaluation-Benchmark/%5BArxiv%202607.05155%5D%20EdgeBench%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)） | ByteDance Seed（Deyao Zhu / Guang Shi 等 47 人） | 评测基准 （交叉：[Bench 时间线](../Evaluation-Benchmark/TIMELINE.md)） | 134 题连续运行 $\ge 12$ 小时（~38,000 小时交互），测出 Agent 环境学习 log-sigmoid 扩展律（$R^2=0.998$）。 |
| 2026-07-09 | [TTHE](https://arxiv.org/abs/2607.08124)（[本地卡片](./%5BArxiv%202607.08124%5D%20TTHE%20%28%E4%B8%AD%E7%A7%91%E5%A4%A7%29/)） | HKBU、USTC、HKGAI | 改 Harness | 测试时多候选 Harness 演化与代理裁判筛选（`RRSI` 验证中在 OOD 跌破 $H_0$ 的对照基线之一）。 |
| 2026-09-01 | ⭐ [HarnessDev](https://arxiv.org/abs/2609.01437)（[本地卡片](../Evaluation-Benchmark/%5BArxiv%202609.01437%5D%20HarnessDev%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)） | ByteDance Seed、SUTD、Georgia Tech | 评测基准 （交叉：[Bench 时间线](../Evaluation-Benchmark/TIMELINE.md)） | 测模型能否从极简种子自主创建（Creation）并迭代演化（Evolution）自身可运行 Harness（2,207 题）。 |
| 2026-09-03 | ⭐ [Environment Evolution for Terminal Agents](https://arxiv.org/abs/2609.04128)（[本地卡片](./%5BArxiv%202609.04128%5D%20Environment-Evolution%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)） | Tencent Hunyuan Team（Zhiyuan Fan / Lilin Wang 等） | 同时改权重 | 从多轮目标推导三维难度，用 loop-engineered 多智能体 Harness 离线进化高难环境供给长程 GRPO。 |
| 2026-10-02 | ⭐ [Scaling Trajectories through Recursive Self-Rewrite](https://arxiv.org/abs/2610.02826)（[本地卡片](./%5BArxiv%202610.02826%5D%20Recursive-Self-Rewrite%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)） | Tencent HY LLM Frontier × UMD / NUS / NTU | 同时改权重 | 多样特化 Harness 搜出难题解后，经 Planner–Critic 提炼 Runbook 引导通用 Harness 重写为可部署监督轨迹。 |
| 2026-10-14 | ⭐ [Cortex](https://arxiv.org/abs/2610.20399)（[本地卡片](../Memory/%5BArxiv%202610.20399%20TR%5D%20Cortex%20%28%E5%AD%97%E8%8A%82Seed-%E6%B5%99%E5%A4%A7%29%20%E2%AD%90/)） | ByteDance Seed（Jintian Zhang 等） | 同时改权重 | 仿生物系统巩固提出 Memory Consolidation，把上下文推理收益稳定内化进参数记忆。 |
| 2026-10-15 | ⭐ [Hy-Memory-30B-A3B](https://arxiv.org/abs/2610.22196)（[本地卡片](../Memory/%5BArxiv%202610.22196%5D%20Hy-Memory-30B-A3B%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)） | Tencent Hunyuan（Tianxiang Fei / Xiang Yu 等） | 记忆与技能 | Memory On-Policy Distillation + Attributed RL 专训 30B-A3B MoE 执行 Mem0/MemOS 等外部记忆写入路径。 |
| 2026-12-01 | ⭐ [Freehand](https://arxiv.org/abs/2612.02442)（[本地卡片](./%5BArxiv%202612.02442%5D%20Freehand%20%28Microsoft%29%20%E2%AD%90/)） | Microsoft Research × XJTU / ZJU / Fudan（交叉：[Agent/Harness](./)） | 改 Harness | 把 Bitter Lesson 带入 Harness：200 词 + 单 Bash + 自编辑记忆 + Meter 在 11 测试全胜三大原生 CLI（+5.1 分、省 49% 成本）。 |
| 2026-12-02 | ⭐ [SKILLTIDE](https://arxiv.org/abs/2612.04441)（[本地卡片](../Skills/%5BArxiv%202612.04441%5D%20SKILLTIDE%20%28%E6%AD%A6%E5%A4%A7-%E8%85%BE%E8%AE%AF%29%20%E2%AD%90/)） | Wuhan University、Tencent TEG、CUHK | 领域应用 | 从无标注生产反馈持续演化腾讯百万卡级机器学习平台 Agent 的结构化技能工作流。 |

### 2026 年 12 月 11 日补录（2 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2026-10-10 | [Trace Evolution Bench](https://arxiv.org/abs/2610.15055)（[本地卡片](../Evaluation-Benchmark/%5BArxiv%202610.15055%5D%20Trace-Evolution-Bench/)） | MatrixOrigin（Fangfei Li / Lv Guo 等） | 评测基准 （主列在 [Bench 时间线](../Evaluation-Benchmark/TIMELINE.md)） | 归因优先自进化评测协议（锁定留出 ID + 验证门控 + 四遍 `no_evolve` 噪声带 + 配对超额），揭露 `GEPA/ACE/ExpeL` 跨模型均无法稳超噪声带且退步达 `0.21–0.48`。 |
| 2026-12-10 | [ASSAY](https://arxiv.org/abs/2612.17171)（[本地卡片](./%5BArxiv%202612.17171%5D%20ASSAY%20%28UChicago-MIT-Stanford%29/)） | UChicago、MIT、Stanford | 改 Harness | 前缀树定位成败分叉状态 + 离线触发筛查 + 激活点配对 ON/OFF 反事实续写 + 留出序贯准入，4 基准 × 2 模型 `8/8` 全胜（均超最强基线 `+5.6` 分）。 |

### 2026 年 12 月 28 日补录（2 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 |
|---|---|---|---|---|
| 2026-12-04 | [NovaHarness](https://arxiv.org/abs/2612.07186)（[本地卡片](./%5BArxiv%202612.07186%5D%20NovaHarness/)） | NashNova Research（Ziyang He / Yong Hu） | 改 Harness | 针对金融高方差非二元任务，以 7 环证据链对比诊断 + 随机开关池混测（8 变更省时 `62.2%`），三金融基准均超 Self-Harness（`+13.4%`）与 Finance Agent v2。 |
| 2026-12-07 | [AgentCR](https://arxiv.org/abs/2612.11277)（[本地卡片](./%5BArxiv%202612.11277%5D%20AgentCR%20%28%E5%B0%8F%E7%BA%A2%E4%B9%A6-%E4%BA%BA%E5%A4%A7%29/)） | Xiaohongshu Inc.、Renmin University of China | 同时改权重 | 反思经验留存 + 先验保持最小改动标签 LoRA SFT 内化，使重排 Agent 学会选择性干预（减少误伤原 Top-1），工业 `R@1` 从 `25.38%` 提至 `32.89%` 反超 `SASRec`（`29.39%`）。 |
