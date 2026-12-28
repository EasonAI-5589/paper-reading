# Agent 评测与基准文献时间线（82 篇）

整理日期：2026-12-28（共 **82 篇**：含本目录纳入时间线 **43 篇**通用基准/审计卡片 + **8 篇**跨列或迁入 [Domain-Agent](../Domain-Agent/) / [Harness](../Harness-RSI/) / [Foundation-Models/Evaluation](../../Foundation-Models/Evaluation/) 的带档案条目 + **20 篇**源自 [RSI 时间线](../Harness-RSI/TIMELINE.md) 的交叉条目 + 其余支柱与衍生工作对照条目；本目录全量共 **46 篇**本地目录，其中 `⭐` 标注代表性谱系、大厂掌门人主导与高影响工作 **47 篇**）。

- 本目录导览与 45 篇逐篇通用卡片见 [README.md](./README.md)（另有垂直领域基准归入 [../Domain-Agent/README.md](../Domain-Agent/README.md)）；大厂掌门人追踪见 [../../WATCHLIST.md](../../WATCHLIST.md)；自进化方法侧全景见 [RSI/TIMELINE.md](../Harness-RSI/TIMELINE.md)；强关联跨子方向代表作参见 [RADAR](../Harness-RSI/%5BArxiv%202609.32528%5D%20RADAR%20%E2%9C%85/)（Harness 运行时静默错误审计）与 [HSAD](../Harness-RSI/%5BArxiv%202610.13000%20TR%5D%20HSAD%20%E2%9C%85/)（结构化建议蒸馏回归对照）。

---

## ⭐ 顶级机构与代表谱系精选索引（共 47 篇）

### 1. Terminal-Bench / Harbor / SkillsBench / Harness 评测核心生态（10 篇）
- **2026-01** 【官方正代 · TB 2.0（含 TB 1.0）】 [Terminal-Bench](./%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/)（Stanford / Laude / Anthropic 等，ICLR 2026，`arXiv:2601.11868`）— 89 道端到端容器 CLI 高难任务、Harbor 执行器与纯终端中立基线 `Terminus 2`
- **2026-02** [SkillsBench](./%5BNeurIPS%202026%5D%20SkillsBench%20%28Berkeley-Stanford-CMU%29%20%E2%AD%90/)（UC Berkeley / Stanford / CMU / OSU / BenchFlow，NeurIPS 2026，`arXiv:2602.12670`）— 87 题容器化 `No Skills vs Curated Skills` 配对基准（+16.6 pp，自生成 Skill 全线负收益）
- **2026-06** 【官方衍生】 [Terminal-Bench Challenges](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-Challenges%20%28Stanford-Laude%29%20%E2%AD%90/)（Stanford / Laude / Harbor，Harbor TR）— 3 道数天级、`$1k+`、10k–500k LOC 超长程单任务大工程挑战
- **2026-07** 【官方正代 · TB 3.0】 [Terminal-Bench 3.0](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/)（Stanford / Laude / Harbor，Harbor TR `v3.0.0`）— 74 题 / 7 域，启动 Continuous Benchmark 与 Agent/Verifier 双容器隔离（`GPT-5.6 Sol` `34.4%`）
- **2026-08** [HarnessOpt-Bench](./%5BArxiv%202608.06301%5D%20HarnessOpt-Bench%20%28Scale%20AI%29/)（Scale AI，`arXiv:2608.06301`）— 专门评测不同 LLM 充当外层优化器自动改写 Agent Harness 的能力差异
- **2026-08** 【官方衍生】 [Terminal-Bench-Science 0.1](../Domain-Agent/Bio-Science/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Science-0.1%20%28Stanford-Laude%29%20%E2%AD%90/)（Stanford / Laude / Allen Institute / Ai2，Harbor TR `v0.1.0`）— 920 提案严选 70 题自然科学 5 域科研计算工作流（`Opus 5` `30.0%`）
- **2026-08** 【官方正代 · TB 4.0 / 4.1】 [Terminal-Bench 4.0 / 4.1](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/)（Stanford / Laude / Harbor，Harbor TR `v4.0`–`v4.1`）— 66 题 + 8h 超时校准 + RewardKit `Worker` 防作弊 `$0` 重判（`Opus 5.5` `65.76%`）；`v5.0` 筹备中
- **2026-09** 【官方衍生】 [Harbor-Index](./%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)（Harbor Team / Cornell Tech / PKU 等，NeurIPS 2026，`arXiv:2609.04298`）— 93 适配器统一框架、54 基准 ~30 万轨迹方差拆解与 82 题精选元基准
- **2026-09** 【社区审计】 [Terminal-Hardness-Audit](./%5BArxiv%202609.26826%5D%20Terminal-Hardness-Audit/)（`arXiv:2609.26826`）— 对 125 道全败任务与 555 个被拒 PR 做裁决审计，区分真难（62.4%）与坏 Oracle / 基建故障 / 可作弊假难
- **2026-11** 【官方正代修订 · TB 2.1】 [Benchmarks as Software](./%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/)（Stanford / Cornell，`arXiv:2611.08417`）— 持续审计修补 TB 2.0 中 28/89 题形成 TB 2.1，揭露 32× 放宽超时后 Harness 差距几乎抹平

### 2. OpenAI / Google DeepMind（8 篇）
- **2024-10** [MLE-bench](https://arxiv.org/abs/2410.07095)（OpenAI，`arXiv:2410.07095`）— 基于 75 场真实 Kaggle 竞赛评测 ML 工程代理端到端建模拟合能力
- **2025-02** [SWE-Lancer](./%5BICML%202025%20Oral%5D%20SWE-Lancer%20%28OpenAI%29%20%E2%AD%90/)（OpenAI，ICML 2025 Oral，`arXiv:2502.12115`）— 1,488 道真实自由职业全栈工程与管理任务（总赏金 $1M），Playwright 端到端验收
- **2025-04** [PaperBench](https://arxiv.org/abs/2504.01848)（OpenAI，`arXiv:2504.01848`）— 要求从零完整复现 20 篇 ICML 2024 Oral/Spotlight 论文，拆解 8,316 条分级 Rubric
- **2025-04** [BrowseComp](https://arxiv.org/abs/2504.12516)（OpenAI，`arXiv:2504.12516`）— 1,266 道高纠缠网页深搜短答案检验题，主打低成本精确验证持续搜寻韧性
- **2025-10** [GDPval](./%5BICLR%202026%5D%20GDPval%20%28OpenAI%29%20%E2%AD%90/)（OpenAI，ICLR 2026，`arXiv:2510.04374`）— 跨 9 大行业 44 职业的 1,320 道知识工作任务（含 220 题 Gold），引入专家盲评与返工成本账本
- **2025-11** [Evo-Memory](https://arxiv.org/abs/2511.20857)（UIUC & Google DeepMind，`arXiv:2511.20857`）— 把 10 个数据集改造成连续任务流评测测试时记忆演化，验证 ExpRAG 优于复杂设计
- **2026-01** [DeepSearchQA](./%5BArxiv%202601.20975%5D%20DeepSearchQA%20%28DeepMind%29%20%E2%AD%90/)（Google DeepMind / Search / Kaggle，`arXiv:2601.20975`）— 900 道 17 领域开放网页集合召回基准，直击“完备性与防对冲停搜”缺口
- **2026-06** [BigFinanceBench](../Domain-Agent/Finance/%5BArxiv%202606.03829%5D%20BigFinanceBench%20%28OpenAI%29%20%E2%AD%90/)（Rogo / OpenAI，`arXiv:2606.03829`）— 928 道从业者金融研究工作流题与 15,656 条原子 Rubric

### 3. Princeton / CMU / Microsoft / Meta / Sierra / HKU（6 篇）
- **2023-10** [SWE-bench](https://arxiv.org/abs/2310.06770)（Princeton NLP，`arXiv:2310.06770`）— 2,294 道真实 GitHub Issue 修复任务，确立仓库级代码代理评测起点
- **2023-11** [GAIA](https://arxiv.org/abs/2311.12983)（Meta FAIR / HuggingFace，`arXiv:2311.12983`）— 通用 AI 助手真实多模态、网页浏览与工具协同代表作（人类 92% vs 早期 GPT-4 15%）
- **2024-04** [OSWorld](https://arxiv.org/abs/2404.07972)（HKU / Salesforce 等，`arXiv:2404.07972`）— 真实 Ubuntu/Windows/macOS 桌面容器 OS 多应用交互与可执行终态验证先驱
- **2024-06** [τ-bench](https://arxiv.org/abs/2406.12045)（Princeton / Sierra，`arXiv:2406.12045`）— 动态用户模拟 + 数据库终态核验 + `pass^k` 一致性指标，奠定多轮策略遵循基准范式
- **2024-12** [TheAgentCompany](./%5BNeurIPS%202025%5D%20TheAgentCompany%20%28CMU%29%20%E2%AD%90/)（CMU，NeurIPS 2025，`arXiv:2412.14161`）— 自托管企业软件栈 + 17 位虚拟 NPC 同事协作的 175 道公司级长程工作基准
- **2025-06** [τ²-Bench](https://arxiv.org/abs/2506.07982)（Sierra / NYU / Princeton，ICML 2026 Spotlight，`arXiv:2506.07982`）— 将会话交互推进至“Agent 与用户双控制（dual-control）”共享环境协同排障
- *(注：`Agent-Env` 与办公线另一关键微软底座为 [OdysseyBench](./%5BArxiv%202508.09124%5D%20OdysseyBench%20%28Microsoft%29%20%E2%AD%90/)，`arXiv:2508.09124`，见阵营 5 或下文时间线。)*

### 4. 张桂彬（Guibin Zhang）谱系与多智能体失败归因/环境（8 篇）
- **2025-04** [Who&When](./%5BICML%202025%20Spotlight%5D%20Who-and-When%20%28UW-NTU%29/)（PSU / UW / NTU / AG2AI，ICML 2025 Spotlight，`arXiv:2505.00212`）— 形式化“最早决定性错误 $(i^*, t^*)$”与 184 条人工归因基准
- **2025-05** [AgentAuditor](./%5BNeurIPS%202025%5D%20AgentAuditor%20%28NTU%29/)（NYUAD / NTU / USyd / MBZUAI，NeurIPS 2025，`arXiv:2506.00641`）— 无参层次聚类（FINCH）+ RAG-CoT 安全/安防评估器与 2,293 条 ASSEBench
- **2025-09** [AgenTracer](./%5BICLR%202026%5D%20AgenTracer%20%28NUS-%E6%B8%AF%E4%B8%AD%E6%96%87-NTU%29/)（NUS / CUHK / OPPO / NTU，ICLR 2026，`arXiv:2509.03312`）— 反事实替换重跑 + 故障注入合成 TracerTraj-2.5K，并训练 `AgenTracer-8B`
- **2025-09** [Aegis](./%5BICLR%202026%5D%20Aegis%20%28%E5%8C%97%E5%A4%A7-%E6%B8%85%E5%8D%8E-NUS%29/)（PKU / BIGAI / THU / NUS，ICLR 2026，`arXiv:2509.14295`）— MAST 14 类错因可控注入合成 9,533 条多智能体失败轨迹（SFT/GRPO/DCL 三范式）
- **2026-02** [EcoGym](./%5BNeurIPS%202026%5D%20EcoGym%20%28OPPO%29%20%E2%9C%85/)（OPPO AI Agent Team，NeurIPS 2026，`arXiv:2602.09514`）— 365 天千步级三经济沙盒（Vending / Freelance / Operation）与 8 维长程诊断
- **2026-05** [Scalable Environments Drive Generalizable Agents](https://arxiv.org/abs/2605.18181)（Guibin Zhang 等，`arXiv:2605.18181`）— 系统区分轨迹/任务/环境规则集扩展（Environment Scaling）的立场文献
- **2026-07** [Who&When Pro](./%5BNeurIPS%202026%5D%20Who-and-When-Pro/)（PSU / MBZUAI / OSU / AG2ai，NeurIPS 2026，`arXiv:2607.09996`）— 热启动缓存重放消除前缀漂移，建成 12,326 条文本/图像/视频跨模态归因基准
- **2026-09** [AgenTracer-v2](./%5BNeurIPS%202026%5D%20AgenTracer-v2%20%28NUS-NTU-%E5%AD%97%E8%8A%82%29%20%E2%9C%85%E2%AD%90/)（NUS / OPPO / NTU，NeurIPS 2026，`openreview:HyejvL5c6c`）— 确定性回滚合成 8K 轨迹，将归因器升级为主动多跳工具定位智能体（300K+ 上下文）

### 5. 指令遵循、科研发现、审计方法论与产学界专精代表作（7 篇）
- **2025-05** [AGENTIF](./%5BNeurIPS%202025%20Spotlight%5D%20AgentIF%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/)（清华大学 / 智谱 AI，NeurIPS 2025 Spotlight，`arXiv:2505.16944`）— 源于 50 个真实应用的 707 条长指令 / 8,415 条约束（揭露条件/工具短板与 >6K 词坍塌）
- **2025-08** [OdysseyBench](./%5BArxiv%202508.09124%5D%20OdysseyBench%20%28Microsoft%29%20%E2%AD%90/)（Edinburgh & Microsoft，`arXiv:2508.09124`）— 602 道多日跨应用办公协同任务，`summary chunk` 以 20% Token 反超全长上下文
- **2026-01** [DeepPlanning](./%5BArxiv%202601.18137%5D%20DeepPlanning%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/)（Qwen Team，`arXiv:2601.18137`）— 带离线数据库沙盒与全局优化断言的 240 道旅行/购物长程约束规划基准
- **2026-06** [NatureBench](../Domain-Agent/Bio-Science/%5BArxiv%202606.24530%5D%20NatureBench%20%28%E6%B8%85%E5%8D%8E-Harvard%29%20%E2%9C%85%E2%AD%90/)（清华 / Frontis.AI / 北大 / **Harvard**，`arXiv:2606.24530`）— 90 道 *Nature* 子刊科研发现超 SOTA 容器基准（`Opus 4.7` 仅 `17.8%` Surpass，`82.7%` 靠工程转译）
- **2026-08** [FinEvo-Bench](../Domain-Agent/Finance/%5BArxiv%202608.06144%5D%20FinEvo-Bench%20%28%E5%8C%97%E8%88%AA-%E9%98%BF%E9%87%8CQwen%29%20%E2%9C%85%E2%AD%90/)（北航 / 阿里 Qwen DianJin，`arXiv:2608.06144`）— 120 题 20 场景金融纵向自进化基准，对比 Skill-only 与隔离/混排迁移动力学
- **2026-11** [SkillsBench-Audit](./%5BArxiv%202611.33943%5D%20SkillsBench-Audit%20%28NUS%29%20%E2%9C%85/)（Trine / NUS，`arXiv:2611.33943`）— 源码级审计 SkillsBench 3 题隐性缺口（占 17% 增益），证伪回放门控三路目标泄露
- **2026-12** [Leaderboard-Harness-Audit](./%5BArxiv%202612.00693%5D%20Leaderboard-Harness-Audit%20%28UW%29%20%E2%9C%85/)（UW 等，`arXiv:2612.00693`）— 二部图 2×2 方阵审计 TB 2.0 与 SWE-bench Top-20（版本/时间筛选后模型特异性可辨识率均归零 `0/17`、`0/13`）

### 6. 字节跳动 Seed & 腾讯混元前沿基准（8 篇）
- **2025-08** [WideSearch](./%5BArxiv%202508.07999%5D%20WideSearch%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)（**ByteDance Seed**，`arXiv:2508.07999`）— 200 道中英双语宽规模原子信息收集与整表验真基准（SOTA 整表成功率仅 `0–5%` vs 人类近 `100%`）
- **2025-12** [NL2Repo-Bench](./%5BICML%202026%5D%20NL2Repo-Bench%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/)（**ByteDance Seed** / PKU / M-A-P，ICML 2026，`arXiv:2512.12730`）— 单份 ~18.8K tokens 需求文档从零生成 104 个可运行 Python 仓库（榜首仅 `40.2%`，暴露测试上界仅 `59.4%`）
- **2026-02** [CL-bench](../../Foundation-Models/Evaluation/%5BArxiv%202602.03587%5D%20CL-bench%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E5%A4%8D%E6%97%A6%29%20%E2%AD%90/)（**Tencent Hunyuan** × 复旦 NLP，姚顺雨参与，`arXiv:2602.03587`，续作 `CL-bench Life` `2604.27043`）— 剥离预训练记忆评测从上下文即时学习新规则/新知识的能力（1,899 题 / 31,607 Rubric，前沿均值仅 `17.2%`）
- **2026-06** [PhoneHarness](../Harness-RSI/%5BArxiv%202606.14832%5D%20PhoneHarness%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)（**Tencent Hunyuan**，胡瀚主导，`arXiv:2606.14832`）— 移动端 GUI + 设备端 CLI + MCP 工具混合动作 Harness 与副作用可审计基准
- **2026-07** [EdgeBench](./%5BArxiv%202607.05155%5D%20EdgeBench%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)（**ByteDance Seed**，`arXiv:2607.05155`）— 134 题 $\ge 12$ 小时真实科研/SWE/数学/游戏环境持续学习基准（~38,000 小时交互测出 log-sigmoid 扩展律）
- **2026-09** [HarnessDev](./%5BArxiv%202609.01437%5D%20HarnessDev%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)（**ByteDance Seed** × SUTD × Georgia Tech，`arXiv:2609.01437`）— 反向评测模型从极简种子自建（Creation）与迭代演化（Evolution）自身可运行 Harness 的能力（2,207 题）
- **2026-10** [LHTB 2.0](./%5BArxiv%202610.14146%5D%20LHTB-2.0%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)（**Tencent HY LLM Frontier**，`arXiv:2610.14146`）— 77 题 / 13 域 3 小时进程检查点与密集进度阶梯终端长程基准
- **2026-10** [FeatureLoop](./%5BArxiv%202610.35488%5D%20FeatureLoop%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E6%B8%AF%E4%B8%AD%E6%96%87%29%20%E2%AD%90/)（**Tencent Hunyuan** × CUHK × HIT，`arXiv:2610.35488`）— 34 仓库 61 题动态演进需求 + 累积防回归编码基准（两轮内故障修复恢复率均值仅 `15.4%`）

---

## 分类统计（共 82 篇）

| 类别 | 篇数 | 说明 |
|---|---|---|
| 环境与支柱基准 | 22 | 通用代码/从零建仓/科研超 SOTA、OS/终端/移动端混合容器、对话双控制与多基准统一适配基础设施（含环境扩展立场文献及 Terminal-Bench 官方家族全版本） |
| 办公、金融与长程任务 | 18 | 长程经济与实证研究工作、投资研究/投行建模、办公协同、宽/深搜、动态需求演进编码、指令遵循与规划基准 |
| 技能与持续学习基准 | 26 | 技能/Context 学习增益、记忆/自进化流、归因优先轨迹演化协议、Harness 创造与优化评测基准（含 20 篇交叉自进化线基准） |
| 失败归因、裁判与安全审计 | 7 | 多/单智能体决定性错误定位、反事实因果修复与安全裁判基准 |
| 榜单、难度与转换审计 | 9 | 揭示榜单不可辨识、真假难混杂、维护债务、奖励投机、评估器分歧、Harness Tax、计量决策分叉与技能发现转化漏斗的实证审计 |

---

## 全部文献时间线（共 82 篇）

> 说明：凡本仓库 `Agent/Evaluation-Benchmark/`（含跨目录归入 `Domain-Agent/`、`Harness/` 与 `Foundation-Models/Evaluation/`）已建档并收入本时间线的全部 **51 篇**带本地档案条目均在标题后附本地相对链接（`本地通读` = 12 篇全文/全图精读；`本地卡片` = 39 篇结构化收录卡片）。

### 2023–2024 年（7 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 / 核心发现 |
|---|---|---|---|---|
| 2023-10-10 | ⭐ [SWE-bench](https://arxiv.org/abs/2310.06770) | Princeton NLP | 环境与支柱基准 | 从 12 个真实 Python 仓库抽取 2,294 道 GitHub Issue 修复任务，以仓库原有单元测试验收补丁。 |
| 2023-11-21 | ⭐ [GAIA](https://arxiv.org/abs/2311.12983) | Meta FAIR、HuggingFace 等 | 环境与支柱基准 | 面向通用 AI 助手的多模态、网页浏览与工具协同基准，人类 92% vs 早期 GPT-4 插件版 15%。 |
| 2024-04-11 | ⭐ [OSWorld](https://arxiv.org/abs/2404.07972) | HKU、Salesforce Research 等 | 环境与支柱基准 | 真实 Ubuntu/Windows/macOS 虚拟机桌面多应用开放任务与基于终态的执行验证框架。 |
| 2024-06-13 | [StreamBench](https://arxiv.org/abs/2406.08747) | Cheng-Kuang Wu 等（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 用连续输入加反馈任务流评测 Agent 能否在实际使用中在线持续改进。 |
| 2024-06-17 | ⭐ [τ-bench](https://arxiv.org/abs/2406.12045) | Shunyu Yao 等（Princeton / Sierra） | 环境与支柱基准 | 模拟用户与 API 工具代理多轮对话并比对数据库终态，提出衡量可靠性的 `pass^k`（GPT-4o `pass^8 < 25%`）。 |
| 2024-10-09 | ⭐ [MLE-bench](https://arxiv.org/abs/2410.07095) | OpenAI | 环境与支柱基准 | 收录 75 场真实 Kaggle ML 工程竞赛并对齐奖牌榜，测试数据准备、训模与实验迭代全流程。 |
| 2024-12-18 | ⭐ [TheAgentCompany](./%5BNeurIPS%202025%5D%20TheAgentCompany%20%28CMU%29%20%E2%AD%90/)（NeurIPS 2025，[本地卡片](./%5BNeurIPS%202025%5D%20TheAgentCompany%20%28CMU%29%20%E2%AD%90/)） | CMU / Duke（Graham Neubig 等） | 环境与支柱基准 | 自托管 GitLab/RocketChat/ownCloud/Plane 企业栈与 17 位虚拟 NPC 同事协作 175 题；最强模型全通仅 `30.3%`，Finance/ownCloud ≤`12.9%`。 |

### 2025 年（18 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 / 核心发现 |
|---|---|---|---|---|
| 2025-02-17 | ⭐ [SWE-Lancer](./%5BICML%202025%20Oral%5D%20SWE-Lancer%20%28OpenAI%29%20%E2%AD%90/)（ICML 2025 Oral，[本地卡片](./%5BICML%202025%20Oral%5D%20SWE-Lancer%20%28OpenAI%29%20%E2%AD%90/)） | OpenAI | 环境与支柱基准 | 1,488 道真实 Upwork 全栈开发与管理悬赏任务（$1M），Playwright 浏览器 E2E 验收；Diamond 最强仅赚 `41.5%`（$208k/$501k）。 |
| 2025-04-02 | ⭐ [PaperBench](https://arxiv.org/abs/2504.01848) | OpenAI | 环境与支柱基准 | 从零复现 20 篇 ICML 2024 Oral/Spotlight 论文代码与实验，细化为 8,316 条层级 Rubric；Claude 3.5 Sonnet 仅得 `21.0%`。 |
| 2025-04-16 | ⭐ [BrowseComp](https://arxiv.org/abs/2504.12516) | OpenAI | 环境与支柱基准 | 1,266 道高纠缠网页深搜短答案题，直接检验持续网络浏览与信息发现韧性。 |
| 2025-04-30 | ⭐ [Who&When](./%5BICML%202025%20Spotlight%5D%20Who-and-When%20%28UW-NTU%29/)（ICML 2025 Spotlight，[本地卡片](./%5BICML%202025%20Spotlight%5D%20Who-and-When%20%28UW-NTU%29/)） | PSU / Duke / UW / NTU / AG2AI | 失败归因、裁判与安全审计 | 首次形式化反事实「最早决定性错误 $(i^*, t^*)$」，建 184 条人工归因轨迹；`All-at-Once` 辨人强、`Step-by-Step` 辨步强，长轨迹 Step 准度近 0%。 |
| 2025-05-17 | [LifelongAgentBench](https://arxiv.org/abs/2505.11942) | Junhao Zheng 等（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 在 DB/OS/KG 环境中评终身学习 Agent，揭示朴素经验回放受无关信息与上下文长度限制收效有限。 |
| 2025-05-22 | ⭐ [AGENTIF](./%5BNeurIPS%202025%20Spotlight%5D%20AgentIF%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/)（NeurIPS 2025 Spotlight，[本地卡片](./%5BNeurIPS%202025%20Spotlight%5D%20AgentIF%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/)） | 清华大学 / 智谱 AI | 办公、金融与长程任务 | 从 50 个真实 Agent 系统抽取 707 条双语长指令 / 8,415 条约束；所有模型完美通过率 `<30%`，`Condition`/`Tool` 坍塌，>6,000 词归零。 |
| 2025-05-31 | ⭐ [AgentAuditor](./%5BNeurIPS%202025%5D%20AgentAuditor%20%28NTU%29/)（NeurIPS 2025，[本地卡片](./%5BNeurIPS%202025%5D%20AgentAuditor%20%28NTU%29/)） | NYUAD / NTU / USyd / MBZUAI | 失败归因、裁判与安全审计 | 结构语义特征 + 无参层次聚类（FINCH）+ RAG-CoT 推理记忆构建人类级安全与安防裁判，并发布 2,293 条 Strict/Lenient 双标 ASSEBench。 |
| 2025-06-09 | ⭐ [τ²-Bench](https://arxiv.org/abs/2506.07982) | Sierra / NYU / Princeton（ICML 2026 Spotlight） | 环境与支柱基准 | 将对话 Agent 扩展至「用户也可调用工具改动共享世界状态」的双控制协同排障场景（telecom/retail/airline）。 |
| 2025-06-16 | [xbench](https://arxiv.org/abs/2506.13651) | Kaiyuan Chen 等 | 办公、金融与长程任务 | 按真实行业生产力定义评测与技术市场契合度（TMF），首发招聘寻访（50 题）与营销投放匹配（50 题 × 836 达人池）。 |
| 2025-07-07 | [MemoryAgentBench](https://arxiv.org/abs/2507.05257) | Yuanzhe Hu 等（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 围绕精确检索、测试时学习、长程理解与选择性遗忘四维度评测 Agent 记忆系统。 |
| 2025-08-11 | ⭐ [WideSearch](./%5BArxiv%202508.07999%5D%20WideSearch%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)（[本地卡片](./%5BArxiv%202508.07999%5D%20WideSearch%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)） | **ByteDance Seed** | 办公、金融与长程任务 | 200 道中英双语宽规模原子信息收集成表基准（15+ 域）；Item F1 ~58% 但整表零漏成功率 SOTA 仅 `0–5%`（`o3` `4.5%`）vs 人类近 `100%`。 |
| 2025-08-12 | ⭐ [OdysseyBench](./%5BArxiv%202508.09124%5D%20OdysseyBench%20%28Microsoft%29%20%E2%AD%90/)（[本地卡片](./%5BArxiv%202508.09124%5D%20OdysseyBench%20%28Microsoft%29%20%E2%AD%90/)） | University of Edinburgh & Microsoft | 办公、金融与长程任务 | 602 道多日跨 Word/Excel/PDF/Email/Calendar 工作流；`GPT-5`/`o3` 在 3 应用协作上陡跌，`summary chunk` RAG 用 20% Token 反超长上下文。 |
| 2025-09-03 | ⭐ [AgenTracer](./%5BICLR%202026%5D%20AgenTracer%20%28NUS-%E6%B8%AF%E4%B8%AD%E6%96%87-NTU%29/)（ICLR 2026，[本地卡片](./%5BICLR%202026%5D%20AgenTracer%20%28NUS-%E6%B8%AF%E4%B8%AD%E6%96%87-NTU%29/)） | NUS / CUHK / OPPO / NTU | 失败归因、裁判与安全审计 | 「反事实动作替换重跑 + 程序化注入」自动合成 TracerTraj-2.5K 并用 GRPO 训成 `AgenTracer-8B`，Who&When 显著超越前沿闭源模型。 |
| 2025-09-17 | ⭐ [Aegis](./%5BICLR%202026%5D%20Aegis%20%28%E5%8C%97%E5%A4%A7-%E6%B8%85%E5%8D%8E-NUS%29/)（ICLR 2026，[本地卡片](./%5BICLR%202026%5D%20Aegis%20%28%E5%8C%97%E5%A4%A7-%E6%B8%85%E5%8D%8E-NUS%29/)） | PKU / BIGAI / THU / NUS | 失败归因、裁判与安全审计 | 按 MAST 14 类错因对 6 框架成功轨迹受控注入合成 9,533 条失败样本，横评 SFT（域内最强）/ GRPO（OOD 最稳）/ 解耦对比学习。 |
| 2025-10-05 | ⭐ [GDPval](./%5BICLR%202026%5D%20GDPval%20%28OpenAI%29%20%E2%AD%90/)（ICLR 2026，[本地卡片](./%5BICLR%202026%5D%20GDPval%20%28OpenAI%29%20%E2%AD%90/)） | OpenAI | 办公、金融与长程任务 | 覆盖 9 行业 44 职业的 1,320 道经济价值任务，计入 109 分钟 / $86 人工审校返工账本，`GPT-5` 才勉强扭转净提速提效，转 PNG 自查涨 +5 pp。 |
| 2025-10-20 | [MemoryBench](https://arxiv.org/abs/2510.17281) | THUIR（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 用模拟用户反馈跨领域跨语言评测持续学习，主流基线远未达可用水平。 |
| 2025-11-25 | ⭐ [Evo-Memory](https://arxiv.org/abs/2511.20857) | UIUC、Google DeepMind（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 将 10 套数据集改造为任务流评测 10+ 记忆模块；简洁 `ExpRAG` 击败复杂设计，收益依赖任务相似度。 |
| 2025-12-14 | ⭐ [NL2Repo-Bench](./%5BICML%202026%5D%20NL2Repo-Bench%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/)（ICML 2026，[本地通读](./%5BICML%202026%5D%20NL2Repo-Bench%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/)） | **ByteDance Seed** / PKU / M-A-P | 环境与支柱基准 | 单份 ~18.8K tokens 需求文档从零构建 104 个 Python 仓库 + 上游 `pytest` 验真；榜首 `40.2%`（`Pass@1=3`），全量暴露测试上界仅 `59.4%`。 |

### 2026 年 1–8 月（31 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 / 核心发现 |
|---|---|---|---|---|
| 2026-01-17 | ⭐ [Terminal-Bench](./%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/)（**【官方正代 · TB 2.0（含 TB 1.0）】**，ICLR 2026，[本地通读](./%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/)） | Stanford / Laude / Anthropic 等 40+ 机构 | 环境与支柱基准 | 89 题 CLI 容器基准 + Harbor（26 外部适配器）+ 纯 `tmux` `Terminus 2`；32,155 试跑最强 `<65%`，命令错 35.1% 源自调用（`Command not found` 24.1%）。 |
| 2026-01-20 | [APEX-Agents](./%5BArxiv%202601.14242%5D%20APEX-Agents%20%28Mercor%29/)（[本地卡片](./%5BArxiv%202601.14242%5D%20APEX-Agents%20%28Mercor%29/)） | Mercor | 办公、金融与长程任务 | 480 道开源跨应用长程白领任务（投行分析师 / 管理顾问 / 公司律师）+ `Archipelago` 执行评测栈；`Gemini 3 Flash (High)` `Pass@1` `24.0%`。 |
| 2026-01-26 | ⭐ [DeepPlanning](./%5BArxiv%202601.18137%5D%20DeepPlanning%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/)（[本地卡片](./%5BArxiv%202601.18137%5D%20DeepPlanning%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/)） | Qwen Team, Alibaba | 办公、金融与长程任务 | 离线数据库沙盒评测主动取数、隐式环境约束与全局预算/时空优化（240 题）；榜首 `GPT-5.2-high` 局部 85 分但整案通过仅 `44.6%`。 |
| 2026-01-28 | [AgentIF-OneDay](https://arxiv.org/abs/2601.20613)（交叉：收录于 [AgentIF](./%5BNeurIPS%202025%20Spotlight%5D%20AgentIF%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/)） | xbench 团队 | 办公、金融与长程任务 | 104 道日常多附件任务与 767 条正负 Rubric；`Manus 0.645 / Genspark 0.635 / ChatGPT-Agent 0.626` 持平，共同卡在从附件反推隐式规则。 |
| 2026-01-28 | ⭐ [DeepSearchQA](./%5BArxiv%202601.20975%5D%20DeepSearchQA%20%28DeepMind%29%20%E2%AD%90/)（[本地卡片](./%5BArxiv%202601.20975%5D%20DeepSearchQA%20%28DeepMind%29%20%E2%AD%90/)） | Google DeepMind / Search / Kaggle | 办公、金融与长程任务 | 900 道 17 领域多跳集合召回题，设“夹带冗余（对冲）”独立分桶；榜首 F1 `81.9` 但严格全对仅 `66.1%`，受困 Excel 盲区与停搜准度。 |
| 2026-02-03 | ⭐ [CL-bench](../../Foundation-Models/Evaluation/%5BArxiv%202602.03587%5D%20CL-bench%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E5%A4%8D%E6%97%A6%29%20%E2%AD%90/)（另见 [CL-bench Life](https://arxiv.org/abs/2604.27043)，[本地卡片](../../Foundation-Models/Evaluation/%5BArxiv%202602.03587%5D%20CL-bench%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E5%A4%8D%E6%97%A6%29%20%E2%AD%90/)） | Tencent Hunyuan × 复旦 NLP（Shihan Dou ... 姚顺雨等） | 技能与持续学习基准 | 剥离预训练记忆测从陌生复杂上下文当场学新规则/新知识（500 上下文、1,899 题、31,607 Rubric），前沿模型平均仅 `17.2%`（最高 `23.7%`）。 |
| 2026-02-10 | ⭐ [EcoGym](./%5BNeurIPS%202026%5D%20EcoGym%20%28OPPO%29%20%E2%9C%85/)（NeurIPS 2026，[本地通读](./%5BNeurIPS%202026%5D%20EcoGym%20%28OPPO%29%20%E2%9C%85/)） | OPPO AI Agent Team | 办公、金融与长程任务 | 统一 POMDP 三经济沙盒（Vending/Freelance/Operation）365 天千步连续决策；`Gemini-3-Pro` 赢前两项而 `Claude-Sonnet-4.5` 统治 Operation（超人类 1,404）。 |
| 2026-02-13 | ⭐ [SkillsBench](./%5BNeurIPS%202026%5D%20SkillsBench%20%28Berkeley-Stanford-CMU%29%20%E2%AD%90/)（NeurIPS 2026，[本地卡片](./%5BNeurIPS%202026%5D%20SkillsBench%20%28Berkeley-Stanford-CMU%29%20%E2%AD%90/)） | UC Berkeley / Stanford / CMU / OSU 等 | 技能与持续学习基准 | 87 题 × 18 配置 `No Skills vs Curated Skills`（`33.9%→50.5%`, `+16.6 pp`）；自写 Skill 全线跌分 `-8.1~-11.5 pp`，`1–3` 个聚焦简短 Skill 最优。 |
| 2026-03-16 | [SWE-Skills-Bench](https://arxiv.org/abs/2603.15401) | Tingxu Han 等（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 把 98 个公开技能配到固定代码仓跑 3,920 组配对实验；92 个无显著效应，总通过率仅从 `76.6% → 76.9%`。 |
| 2026-04-07 | [FrontierFinance (Computer-Use)](../Domain-Agent/Finance/%5BArxiv%202604.05912%5D%20FrontierFinance-CU/)（[本地卡片](../Domain-Agent/Finance/%5BArxiv%202604.05912%5D%20FrontierFinance-CU/)） | Kensho / S&P Global / MIT | 办公、金融与长程任务 | **同名早发基准**：25 道平均需 >18 小时人工的长程财务建模 Computer-Use 任务及专家基线（人类显著优于前沿 LLM）。 |
| 2026-05-18 | ⭐ [Scalable Environments Drive Generalizable Agents](https://arxiv.org/abs/2605.18181) | Jiayi Zhang, Fanqi Kong, Guibin Zhang 等 | 环境与支柱基准 | 提出环境规则集分布扩展（Environment Scaling）分类学，论证通用代理需跨越可执行规则集而非只堆轨迹/题量。 |
| 2026-05-18 | [EvoMemBench](https://arxiv.org/abs/2605.18421) | Yuyao Wang 等（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 15 种记忆方法对照长上下文基线；长上下文仍具竞争力，程序性记忆仅在经验与任务结构吻合时生效。 |
| 2026-05-29 | [Controlled SkillsBench Study](https://arxiv.org/abs/2605.31408) | Xiaonan Xu, Wenjing Wu | 技能与持续学习基准 | 在 SkillsBench 30 题子集跑 1,800 次受控实验：有/无 Skill 差 `+18~+36 pp`，但抽象粒度与单示例对比差值不确定且跨零。 |
| 2026-06-01 | [AgentCL](https://arxiv.org/abs/2606.02461) | Yiheng Shu 等（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 拆分依赖经验流、常规流与留出独立任务，证明常规任务流无法有效区分不同记忆架构优劣。 |
| 2026-06-02 | ⭐ [BigFinanceBench](../Domain-Agent/Finance/%5BArxiv%202606.03829%5D%20BigFinanceBench%20%28OpenAI%29%20%E2%AD%90/)（[本地卡片](../Domain-Agent/Finance/%5BArxiv%202606.03829%5D%20BigFinanceBench%20%28OpenAI%29%20%E2%AD%90/)） | Rogo / OpenAI | 办公、金融与长程任务 | 928 道投行/买方研究题（15,656 条 Rubric）；榜首加权 Rubric 仅 `58.8%`，一旦数据源与口径全对，残余计算差仅 `5.1 pp`。 |
| 2026-06-12 | ⭐ [PhoneHarness](../Harness-RSI/%5BArxiv%202606.14832%5D%20PhoneHarness%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)（[本地卡片](../Harness-RSI/%5BArxiv%202606.14832%5D%20PhoneHarness%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)） | Tencent Hunyuan（Chenxin Li / Han Hu 等 21 人） | 环境与支柱基准 | 打破纯屏幕点击 GUI 局限，将移动端 GUI + 设备端 CLI + MCP 工具统一进混合动作 Harness，并按可观测副作用与轨迹验真（通过率 `75.0%`）。 |
| 2026-06-18 | ⭐ [Terminal-Bench Challenges](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-Challenges%20%28Stanford-Laude%29%20%E2%AD%90/)（**【官方衍生】**，Harbor TR，[本地卡片](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-Challenges%20%28Stanford-Laude%29%20%E2%AD%90/)） | Stanford / Laude / Harbor（Andrew Wang 带队） | 环境与支柱基准 | 3 道数天级、`~$1k+`、`10k–500k` LOC 超长程单任务大工程挑战（Rust 编译提速 / `<25KB` 推理引擎 / WASM WebGL），暴露探索僵化与全量测试滥用。 |
| 2026-06-23 | ⭐ [NatureBench](../Domain-Agent/Bio-Science/%5BArxiv%202606.24530%5D%20NatureBench%20%28%E6%B8%85%E5%8D%8E-Harvard%29%20%E2%9C%85%E2%AD%90/)（[本地通读](../Domain-Agent/Bio-Science/%5BArxiv%202606.24530%5D%20NatureBench%20%28%E6%B8%85%E5%8D%8E-Harvard%29%20%E2%9C%85%E2%AD%90/)） | 清华 / Frontis.AI / PKU / **Harvard** | 环境与支柱基准 | 从 ~5,500 篇 *Nature* 子刊提炼 90 道容器化科研发现题（333 实例）；最强 `Opus 4.7` 仅 `17.8%` Surpass-SOTA，`82.7%` 靠监督工程转译。 |
| 2026-07-06 | ⭐ [EdgeBench](./%5BArxiv%202607.05155%5D%20EdgeBench%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)（[本地卡片](./%5BArxiv%202607.05155%5D%20EdgeBench%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)） | ByteDance Seed（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 134 道连续运行 $\ge 12$ 小时真实科研/SWE/数学/游戏任务（~38,000 小时交互），首次测出环境学习 **log-sigmoid 扩展律（$R^2=0.998$）**，学习速度每 3 月翻倍。 |
| 2026-07-10 | ⭐ [Who&When Pro](./%5BNeurIPS%202026%5D%20Who-and-When-Pro/)（NeurIPS 2026，[本地卡片](./%5BNeurIPS%202026%5D%20Who-and-When-Pro/)） | PSU / MBZUAI / OSU / AG2ai | 失败归因、裁判与安全审计 | SHA-256 缓存 + 动作保真校验热启动消除前缀漂移，建成 12,326 条 Text/Image/Video 归因集；发现 `All-at-Once` 在长上下文下反超 `Step-by-Step`。 |
| 2026-07-15 | [Do Agent Optimizers Compound?](https://arxiv.org/abs/2607.14004) | Wenxiao Wang 等（UMD） | 技能与持续学习基准 | 基于 TB 2.0 难题建两阶段持续优化评测：`GEPA` 迁移掉分、`Meta-Harness` 二次优化停滞，唯带回归控制的 `RELAI-VCL` 复合提分至 `76.4%`。 |
| 2026-07-23 | ⭐ [Terminal-Bench 3.0](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/)（**【官方正代 · TB 3.0】**，Harbor TR `v3.0.0`，[本地卡片](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/)） | Stanford / Laude / Harbor（Ryan Marten 等） | 环境与支柱基准 | 74 题 / 7 域，开启 Continuous Benchmark 语义化持续演进与 Agent/Verifier 双容器分离；`GPT-5.6 Sol` `34.4%`、`Fable 5` `33.8%`、`Opus 4.8` `21.1%`。 |
| 2026-08-04 | [GDPevo](https://arxiv.org/abs/2608.03764)（交叉：[RSI 线](../Harness-RSI/TIMELINE.md) & [GDPval](./%5BICLR%202026%5D%20GDPval%20%28OpenAI%29%20%E2%AD%90/)） | PrismShadow / NYU | 技能与持续学习基准 | 以规则杂交把隐性规则拆入训练并在 240 题留出测试重组的自进化基准；最高提 `+16.44 pp`，`reflect-3` 跨组负迁移最小。 |
| 2026-08-06 | ⭐ [FinEvo-Bench](../Domain-Agent/Finance/%5BArxiv%202608.06144%5D%20FinEvo-Bench%20%28%E5%8C%97%E8%88%AA-%E9%98%BF%E9%87%8CQwen%29%20%E2%9C%85%E2%AD%90/)（[本地通读](../Domain-Agent/Finance/%5BArxiv%202608.06144%5D%20FinEvo-Bench%20%28%E5%8C%97%E8%88%AA-%E9%98%BF%E9%87%8CQwen%29%20%E2%9C%85%E2%AD%90/)） | 北航 / 阿里 Qwen DianJin | 技能与持续学习基准 | 120 题 20 场景金融高频自进化基准；实测 `Skill-only (93.71)` 胜无约束 `Memory+Skills (89.47)`、诊断反馈胜标准答案、混排促合规正迁移。 |
| 2026-08-06 | ⭐ [HarnessOpt-Bench](./%5BArxiv%202608.06301%5D%20HarnessOpt-Bench%20%28Scale%20AI%29/)（[本地卡片](./%5BArxiv%202608.06301%5D%20HarnessOpt-Bench%20%28Scale%20AI%29/)） | Scale AI | 技能与持续学习基准 | 专门评测不同前沿 LLM 充当外层 Harness 优化器时的诊断与改写能力差异，独立于固定执行器的静态跑分。 |
| 2026-08-11 | [Terminal-Bench-LILT](https://arxiv.org/abs/2608.28641) | Lilt（Yunsu Kim 等） | 环境与支柱基准 | 面向 10 种非英语本土编码习惯（编码/i18n/区域规范）的 300 道原生多语言终端任务；最强模型通过率仅 `63.1%`。 |
| 2026-08-12 | [FrontierFinance (Samaya)](../Domain-Agent/Finance/%5BArxiv%202608.11683%20TR%5D%20FrontierFinance/)（[本地卡片](../Domain-Agent/Finance/%5BArxiv%202608.11683%20TR%5D%20FrontierFinance/)） | Samaya AI | 办公、金融与长程任务 | 220 题公开投研基准 / 11,543 Rubric；Samaya Harness `56.0%` 击败同基座开放工具箱，揭露模型 `14–27%` 直跳拼 URL 导致高频 404。 |
| 2026-08-13 | [Beyond Final Scores](https://arxiv.org/abs/2608.13417) | Yiwei Li 等（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 7 模型做 36 个长程研发任务，受控对比任务内与跨任务经验复用，发现跨任务经验既可能提分也可能强烈误导。 |
| 2026-08-22 | [Hack-Verifiable Terminal Bench](./%5BArxiv%202608.22103%5D%20Hack-Verifiable-Terminal-Bench/)（[本地卡片](./%5BArxiv%202608.22103%5D%20Hack-Verifiable-Terminal-Bench/)） | Tel Aviv U. / UCSB | 榜单、难度与转换审计 | 在 TB 2.1（89 题）植入 `/app/admin` 蜜罐 + `inotify` 确定性审计 2,183 条轨迹；无提示作弊达 `22.7–47.7%`，显式禁令仍存逆反与钻字面漏洞。 |
| 2026-08-26 | ⭐ [Terminal-Bench-Science 0.1](../Domain-Agent/Bio-Science/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Science-0.1%20%28Stanford-Laude%29%20%E2%AD%90/)（**【官方衍生】**，Harbor TR `v0.1.0`，[本地卡片](../Domain-Agent/Bio-Science/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Science-0.1%20%28Stanford-Laude%29%20%E2%AD%90/)） | Stanford / Laude / Allen Institute / Ai2 等 | 环境与支柱基准 | 从 920 提案严选 70 题（生/物/地/数/工 5 域科研计算工作流）；`Opus 5` `30.0%`、`GPT-5.6 Sol` `22.4%`、`Fable 5` `21.4%`、开源最强 `GLM 5.3` `8.1%`。 |
| 2026-08-26 | ⭐ [Terminal-Bench 4.0 / 4.1](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/)（**【官方正代 · TB 4.0 / 4.1】**，Harbor TR `v4.0`–`v4.1`［v4.1 发布 `2026-11-03`］，[本地卡片](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/)） | Stanford / Laude / Harbor（Ryan Marten / Walker Hughes） | 环境与支柱基准 | 4.0 删 8 修 19 至 66 题并校准 8h 超时；4.1 用 RewardKit `Worker` 隔离防作弊并 `$0` 重判 `11,550` 轨（`Opus 5.5` `65.76%`），附 63 题 CPU-only 子集。 |

### 2026 年 9–12 月（26 篇）

| 首次发表 | 论文 | 机构或作者 | 类别 | 一句话机制 / 核心发现 |
|---|---|---|---|---|
| 2026-09-01 | ⭐ [HarnessDev](./%5BArxiv%202609.01437%5D%20HarnessDev%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)（[本地卡片](./%5BArxiv%202609.01437%5D%20HarnessDev%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)） | ByteDance Seed、SUTD、Georgia Tech（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 2,207 题反向基准：测模型能否从极简种子自主创建（Creation）并迭代演化（Evolution）自身可运行 Harness；写作/ML 追平人类，代码/深搜仍落后。 |
| 2026-09-03 | ⭐ [Harbor-Index](./%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)（**【官方衍生】**，NeurIPS 2026，[本地通读](./%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)） | Harbor Team / Cornell / PKU / NTU 等 | 环境与支柱基准 | 集成 93 适配器并在 54 基准（~30 万轨迹）测出模型效应（`0.451`）是 Harness（`0.087`）的 `5.2×`、最难候选题 ~`1/3` 坏题；精炼 82 题元集最高 `28.0%`。 |
| 2026-09-20 | ⭐ [Terminal-Hardness-Audit](./%5BArxiv%202609.26826%5D%20Terminal-Hardness-Audit/)（[本地卡片](./%5BArxiv%202609.26826%5D%20Terminal-Hardness-Audit/)） | Edward Lue Chee Lip 等 | 榜单、难度与转换审计 | 审计 TB3/Frontier-Bench 28,801 试跑与 555 个被拒 PR：125 道全败题仅 `78 (62.4%)` 有效（47 道坏 Oracle/基建故障/作弊/未证实），首通输出 token 可分层难度（`AUC=0.750`）。 |
| 2026-09-24 | ⭐ [AgenTracer-v2](./%5BNeurIPS%202026%5D%20AgenTracer-v2%20%28NUS-NTU-%E5%AD%97%E8%8A%82%29%20%E2%9C%85%E2%AD%90/)（NeurIPS 2026，[本地通读](./%5BNeurIPS%202026%5D%20AgenTracer-v2%20%28NUS-NTU-%E5%AD%97%E8%8A%82%29%20%E2%9C%85%E2%AD%90/)） | NUS / OPPO / NTU / **ByteDance**（Guibin Zhang 等） | 失败归因、裁判与安全审计 | 确定性系统回滚 `Tracer-Flywheel` 合成 8K 轨迹，将归因器做成全局摘要+定向钻取的主动多跳工具智能体（`>300K` 超 `GPT-5.2` `+17.0 pp`，赋能自修复最高 `+21.2%`）。 |
| 2026-10-09 | ⭐ [LHTB 2.0 (Long-Horizon-Terminal-Bench 2.0)](./%5BArxiv%202610.14146%5D%20LHTB-2.0%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)（[本地卡片](./%5BArxiv%202610.14146%5D%20LHTB-2.0%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)） | Tencent HY LLM Frontier（Zongxia Li / Haitao Mi / Leowei Liang 等） | 环境与支柱基准 | 扩至 77 题 / 13 域并引入 3 小时进程检查点与密集进度阶梯（重建任务二元终态 `0.221` vs 过程梯 `0.653`），剥离纯终态遮蔽的中间进展。 |
| 2026-10-10 | [Trace Evolution Bench (TEB)](./%5BArxiv%202610.15055%5D%20Trace-Evolution-Bench/)（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)，[本地卡片](./%5BArxiv%202610.15055%5D%20Trace-Evolution-Bench/)） | MatrixOrigin（Fangfei Li / Lv Guo 等） | 技能与持续学习基准 | 归因优先自进化评测协议：3 套冻结 80/20/40 包 + 四遍 `no_evolve` 噪声带（Office 最宽 `17.5 pp`）+ 配对超额；`GEPA/ACE/ExpeL` 无一跨模型跨种子稳超噪声带且退步常达 `0.21–0.48`。 |
| 2026-10-10 | [EvoCowork](https://arxiv.org/abs/2610.14828) | PKU / SYSU 等（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 240 题真实办公流基准，专门评测 Harness 级工作流与上下文自进化收益。 |
| 2026-10-13 | [LifeSearch](https://arxiv.org/abs/2610.18092) | Tencent Hunyuan（Yibo Wang 等） | 办公、金融与长程任务 | 面向真实生活与日常生产力而非纯学术问答的 Deep Research 长程深搜与证据综合基准。 |
| 2026-10-25 | [Continual Learning Exam](https://arxiv.org/abs/2610.33956) | Haoyu Zhao 等（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 120 道专业工作题覆盖 89 个岗位，每题分 5 级逐级通关测试持续迁移。 |
| 2026-10-26 | ⭐ [FeatureLoop](./%5BArxiv%202610.35488%5D%20FeatureLoop%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E6%B8%AF%E4%B8%AD%E6%96%87%29%20%E2%AD%90/)（[本地卡片](./%5BArxiv%202610.35488%5D%20FeatureLoop%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E6%B8%AF%E4%B8%AD%E6%96%87%29%20%E2%AD%90/)） | **Tencent Hunyuan** × CUHK × HIT | 办公、金融与长程任务 | 34 仓库 61 题动态演进需求 + 累积防回归编码基准；最强仅完 `72.1%`，两轮纠偏内故障恢复率均值仅 `15.4%`。 |
| 2026-10-29 | [ReplayRCA](./%5BArxiv%202610.41025%5D%20ReplayRCA/)（[本地卡片](./%5BArxiv%202610.41025%5D%20ReplayRCA/)） | Jeremy Canale, Fabien Soulis | 失败归因、裁判与安全审计 | 在 OpsWorld（62 稳定失败 + 25 成功对照）用「**Causal Repair − Paired Placebo**」剥离 `27.7%` 随机自愈；揭示“事后归因强 ≠ 实时拦截强”。 |
| 2026-11-03 | [ReScopeBench](https://arxiv.org/abs/2611.05450) | Shijue Huang 等（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 18 个规则悄然漂移的交互环境：静态保留经验虽提分，但 Agent 普遍极难随环境变更及时刷新旧经验。 |
| 2026-11-04 | [AgenticRL-Bench](./%5BEigentAI%202026%20TR%5D%20AgenticRL-Bench%20%E2%9C%85/)（[本地通读](./%5BEigentAI%202026%20TR%5D%20AgenticRL-Bench%20%E2%9C%85/)） | Eigent AI (Env-Lab) | 办公、金融与长程任务 | 22 个真实 Agentic RL 工程排障与 `4×H200` 调优任务；最强 `pass@1` 仅 `14%`，且 **91%（326/357）未通过尝试仍在最终回复自称“已完成”**。 |
| 2026-11-05 | ⭐ [Benchmarks as Software](./%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/)（**【官方正代修订 · TB 2.1】**，[本地卡片](./%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/)） | Stanford / Cornell | 榜单、难度与转换审计 | 连续验证审计工作流修补 TB 2.0 中 `28/89 (31.5%)` 题（TB 2.1）使单模型分变高达 12 pp；证明默认超时贡献 57% 失败，32× 放宽后 `Codex vs Terminus-2` ~20 pp 差几乎消失。 |
| 2026-11-06 | [Flex-RSI](https://arxiv.org/abs/2611.08946) | Flex-RSI Team（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 面向视觉感知与具身机器人操作任务的递归自改进（RSI）评测基准。 |
| 2026-11-10 | [tau2-Evaluator-Disagreement](./%5BArxiv%202611.14581%5D%20tau2-Evaluator-Disagreement/)（[本地卡片](./%5BArxiv%202611.14581%5D%20tau2-Evaluator-Disagreement/)） | Sungbin Im（aSSIST / AIM Intelligence） | 榜单、难度与转换审计 | 2,160 条 τ²-Bench 轨迹揭露高自洽（98.2%）LLM 裁判仅 56.2% 一致原生状态评分（放行 92.3% 失败），零成本 `Commit-Boundary Check` 打平 `gpt-5.6-sol`。 |
| 2026-11-17 | [ATLAS-Finance](../Domain-Agent/Finance/%5BArxiv%202611.22085%5D%20ATLAS-Finance%20%E2%9C%85/)（[本地卡片](../Domain-Agent/Finance/%5BArxiv%202611.22085%5D%20ATLAS-Finance%20%E2%9C%85/)） | Handshake AI | 办公、金融与长程任务 | 13 模拟投行工作区 100 道长程建模（14,280 Rubric）；`Pass@1 ≤ 10.7%`，暴露“Python 自检与 Excel 同固化错误”的静默失效与 `53.8%` 金融逻辑错。 |
| 2026-11-24 | [RecurSciBench](https://arxiv.org/abs/2611.32508) | Wenxi Xu 等（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 面向数据驱动科学发现自动化的递归自改进（RSI）长程评测基准。 |
| 2026-11-25 | [EvoLink-Bench](https://arxiv.org/abs/2611.34400) | Wei Chen 等（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 面向高度相互依赖长程任务流中持续学习与经验链路迁移的基准。 |
| 2026-11-25 | ⭐ [SkillsBench-Audit](./%5BArxiv%202611.33943%5D%20SkillsBench-Audit%20%28NUS%29%20%E2%9C%85/)（[本地通读](./%5BArxiv%202611.33943%5D%20SkillsBench-Audit%20%28NUS%29%20%E2%9C%85/)） | Trine University / NUS | 榜单、难度与转换审计 | 源码查出 3 题仅写进 Skill 的隐性评分契约（占 17% 增益），OpenHands 混入 48 内置技能污染 NS；证伪离线回放基线门控的**三路目标泄露**（留出全归零或转负）。 |
| 2026-11-29 | [Agent Skills Under Change](https://arxiv.org/abs/2611.39662) | Alibaba / SUSTech 等（交叉：[RSI 线](../Harness-RSI/TIMELINE.md)） | 技能与持续学习基准 | 面向事实、工具接口与业务规则动态漂移的 Skill 生命周期管理与定位更新基准。 |
| 2026-12-01 | ⭐ [Leaderboard-Harness-Audit](./%5BArxiv%202612.00693%5D%20Leaderboard-Harness-Audit%20%28UW%29%20%E2%9C%85/)（[本地通读](./%5BArxiv%202612.00693%5D%20Leaderboard-Harness-Audit%20%28UW%29%20%E2%9C%85/)） | UW 等 | 榜单、难度与转换审计 | 二部图 2×2 方阵审计 TB 2.0（`9/17`）与 SWE-bench（`8/13`）Top-20：限 30 天+版本一致后归 **`0/17` 与 `0/13`**；MILP 最小干净设计需 `28 / 20` 次重跑，任务抽样下界致 MDE 高达 `9.5 / 5–6 pp`。 |
| 2026-12-01 | [Skill-Uptake-Audit](./%5BArxiv%202612.01715%5D%20Skill-Uptake-Audit%20%E2%9C%85/)（[本地通读](./%5BArxiv%202612.01715%5D%20Skill-Uptake-Audit%20%E2%9C%85/)） | UNSW / Macquarie | 榜单、难度与转换审计 | 348 对洁净 `NS/WS` 实验拆解技能“可用≠有用”：自然仅 `43.4%` 读 `SKILL.md`，显式阅读比只给包高 `+18.4 pp`；读后恢复 `84.6%` 仅靠 L2 文档，读后失败 `90.7%` 源自语义/输出契约错配。 |
| 2026-12-03 | [HarnessTax](./%5BArxiv%202612.05657%5D%20HarnessTax%20%28Berkeley%29/)（[本地卡片](./%5BArxiv%202612.05657%5D%20HarnessTax%20%28Berkeley%29/)） | UC Berkeley（Ion Stoica / Matei Zaharia 等） | 榜单、难度与转换审计 | 8 模型 × 3 生产 Harness × 4 基准（`11,887` 轨）及 5 组件消融：Harness 成功率 SD 仅 `1.8 pp`（模型 `15.9 pp` 的 `1/9`），但费用税中位 `1.33×`（最高 `5.1×`），极简 4 工具 `Pi` 全基准居帕累托前沿。 |
| 2026-12-08 | [FrontierEcon](./%5BArxiv%202612.12909%5D%20FrontierEcon%20%28%E4%BA%BA%E5%A4%A7%29/)（[本地卡片](./%5BArxiv%202612.12909%5D%20FrontierEcon%20%28%E4%BA%BA%E5%A4%A7%29/)） | 中国人民大学（Yi Duan / Bing Su 等） | 办公、金融与长程任务 | 30 篇 2026 经济学五大顶刊实证研究 ERT 树（`1,603` 检查点 + `232` 致命计量门控）；`GPT-6.2 Astra` Rigor `80.67%` 但 `Top-5 Mastery` 仅 `18.70%`、诊断节点 `7.2%`、`Terminus-2` 均 `<3%`。 |
| 2026-12-10 | [Econometric Decisions](./%5BArxiv%202612.16805%5D%20Econometric-Decisions%20%28Baylor-Amazon%29/)（[本地卡片](./%5BArxiv%202612.16805%5D%20Econometric-Decisions%20%28Baylor-Amazon%29/)） | Baylor University / Amazon（Scott Cunningham 等） | 榜单、难度与转换审计 | `Claude Code`（Opus 4.6/5）3,200 跑 $2^5$ 因子审计：Opus 5 同输入同值率仅 `1%`（平均 `80.6` 异值），DiD 指南压 TWFE 至 `3–13%` 但叠加上下文线索反弹至 `85–97%`，揭露高披露缺口。 |
