# Agent 评测与基准（Evaluation & Benchmark）

本目录收录通用 Agent 评测与审计的核心工作（共 66 篇；纯运行时控制/上下文工程归入 [Harness](../Harness-RSI/)，CUA/Browser/GUI+CLI 系统方法归入 [Tool-Use](../Tool-Use/)，Agent Skill 构建/优化/检索与子代理对照归入 [Skills](../Skills/)，源码级与参数级 Harness/权重自进化方法归入 [RSI](../Harness-RSI/)，无工具循环的纯底座长文本与上下文学习基准 `CL-bench` / `WildTrace` 归入 [Foundation-Models/Evaluation](../../Foundation-Models/Evaluation/)，垂直生医/自然科学基准 `NatureBench` / `Terminal-Bench-Science 0.1` 与 19 篇金融投研/建模/交易基准归入 [Domain-Agent](../Domain-Agent/)）：
1. **Agent Benchmarks（通用任务、工作流与统一环境基准，42 篇）**：通用研发、终端命令、长程规划、网页/GUI+CLI 混合办公协作、实证研究、经济沙盒与技能/轨迹自进化评测基准；
2. **Agent Evaluation & Audit（评测协议、失败归因与基准/排行榜审计，24 篇）**：反事实轨迹归因、基准假难/作弊/裁判分歧审计、GUI/Coding Harness Tax、计量决策分叉与脆弱性、技能发现率与排行榜交互效度审计。

---

## Terminal-Bench 官方家族全谱系（正代 vs 官方衍生）

> 为避免把 `tbench.ai` / `harbor-framework` 官方发布与第三方跟进/审计混淆，下表完整列出官方正代与官方衍生卡片：

| 谱系分类 | 版本 / 项目 | 发布 / 载体 | 题量与核心定位 | 仓内档案 |
|---|---|---|---|---|
| **【官方正代】** | **Terminal-Bench 1.0**（`T-Bench-Core-v0`） | `2025-05-19` · 博客 / GitHub（无独立论文） | 初代 80 题容器终端基准 + 研究预览版 `Terminus` | 归并记于 [TB 2.0 笔记第 1.1 & 7 节](./%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/) |
| **【官方正代】** | **Terminal-Bench 2.0** | `2025-11-07` · ICLR 2026（`arXiv:2601.11868`） | 89 题七步审定高难终端集 + **Harbor** + **Terminus 2** | ⭐ [Terminal-Bench](./%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/)（已通读） |
| **【官方正代修订】** | **Terminal-Bench 2.1**（*Benchmarks as Software*） | `2026-05-06` · `arXiv:2611.08417` | 修补 TB 2.0 中 28/89 题，建立持续维护软件工程范式 | ⭐ [Benchmarks-as-Software](./%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/) |
| **【官方正代】** | **Terminal-Bench 3.0** | `2026-07-23` · Harbor TR（`v3.0.0`） | 74 题 / 7 域；开启 Continuous Benchmark + Agent/Verifier 双容器隔离 | ⭐ [Terminal-Bench 3.0](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/) |
| **【官方正代】** | **Terminal-Bench 4.0 / 4.1** *(含 `v5.0` 筹备中)* | `2026-08-26` / `2026-11-03` · Harbor TR | 66 题（+ 63 CPU-only）+ 8 小时校准 + RewardKit `Worker` `$0` 重判 | ⭐ [Terminal-Bench 4.0 / 4.1](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/) |
| **【官方衍生】** | **Terminal-Bench Challenges** | `2026-06-18` · Harbor TR | 3 道超长程单任务大工程挑战（数天、`$1k+`、10k–500k LOC） | ⭐ [Terminal-Bench Challenges](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-Challenges%20%28Stanford-Laude%29%20%E2%AD%90/) |
| **【官方衍生】** | **Terminal-Bench-Science 0.1** | `2026-08-26` · Harbor TR（Zenodo DOI） | 70 题自然科学（生/物/地/数/工）一线科研计算工作流 | ⭐ [TB-Science 0.1](../Domain-Agent/Bio-Science/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Science-0.1%20%28Stanford-Laude%29%20%E2%AD%90/)（归在 `Domain-Agent/Bio-Science/`） |
| **【官方衍生】** | **Harbor-Index 1.0** | `2026-09` · NeurIPS 2026（`arXiv:2609.04298`） | 93 适配器横评 54 基准，精炼 82 题跨基准元评测集 | ⭐ [Harbor-Index](./%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)（已通读） |

> 注：仓内另收录的 `LHTB-2.0`、`Hack-Verifiable-Terminal-Bench`、`Terminal-Hardness-Audit`、`Leaderboard-Harness-Audit` 以及 `Agent/RSI/` 下的 `Terminal-RSI`、`Terminal-Universe` 均属 **【社区衍生 / 第三方审计】**，非 `tbench.ai` 官方发布。

---

## 1. Agent Benchmarks（通用任务、工作流与统一环境基准，42 篇）

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| [AppWorld](./%5BACL%202024%5D%20AppWorld%20%28StonyBrook-AI2%29%20%E2%9C%85/) | **ACL 2024 Best Resource** (`2407.18901`) | Stony Brook / AI2 / Saarland | 9 个日用应用（457 API / `~370K` 行 DB / 1,780 单元测）+ 250 场景×3 Contrast 变体共 750 题交互编程；`GPT-4o ReAct` `Test-N` 48.8% / `Test-C` 30.2%（SGC 仅 13.0%），Oracle API 仅升至 35.2% | 已通读（含红框图解） |
| [SUPER](./%5BEMNLP%202024%5D%20SUPER%20%28AI2-UW%29%20%E2%9C%85/) | **EMNLP 2024 Outstanding** (`2409.07440`) | AI2 / UW | 低星真实研究仓环境搭建与复现三层基准（45 Expert / 152 Masked 7 类 / 604 Auto）；`GPT-4o SWE-Agent` 端到端仅 `16.3%`（Landmark `36.8%`），Masked 诊断仅 `46.1%`（Data 类仅 `27%`） | 已通读（含红框图解） |
| [HSCodeComp](./%5BACL%202026%5D%20HSCodeComp%20%28%E9%98%BF%E9%87%8C%29%20%E2%9C%85/) | **ACL 2026 Best Resource** (`2510.19631`) | Alibaba Group | 632 商品 × 10 位分层规则（HTSUS / CROSS）应用基准；人类专家 `95.0%` vs 最强 Agent `SmolAgents (GPT-5 VLM)` `46.83%`，长 CoT 过度思考与朴素规则注入均反向掉分 | 已通读（含红框图解） |
| [CAR-bench](./%5BACL%202026%5D%20CAR-bench%20%28BMW-Augsburg%29%20%E2%9C%85/) | **ACL 2026 Outstanding** (`2601.22027`) | BMW / Augsburg U. | 车载 58 工具 × 19 领域策略 240 题（100 Base / 90 Hallucination / 50 Disambiguation）与多轮一致率 `Pass^3`；`Opus 4.6` Overall `Pass^3` 仅 `.58`，揭露 `E1` 抢先执行与隐式编造 | 已通读（含红框图解） |
| [D3-Gym](./%5BEMNLP%202026%5D%20D3-Gym%20%28OSU%29%20%E2%9C%85/) | **EMNLP 2026 Outstanding** (`2026.emnlp-main.1501`) | OSU / UW-Madison / Cisco | 自动构建 239 仓 565 个真实数据科学可验证环境与银标准评判脚本（Acc `87.5%` / Spec `91.0%`）；RFT-Self 使 `Qwen3-32B` 在 SAB `SR@3` 从 `19.6%→27.4%` 反超 80B/235B | 已通读（含红框图解） |
| ⭐ [NL2Repo-Bench](./%5BICML%202026%5D%20NL2Repo-Bench%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) | ICML 2026 (`2512.12730`) | **ByteDance Seed** / PKU / M-A-P | 仅给单份 ~18.8K tokens 需求书 `start.md` 从零生成 104 个可运行 Python 仓库（9 域 3 难梯）+ 上游 `pytest` 验真；榜首 `Claude-Sonnet-4.5 (Claude Code)` 仅 `40.2%`（`Pass@1=3`，最高 `5`），拆解 `Qwen3-T` `49.0%` 早停 vs `GPT-5` `84.5%` 未完成停摆，全量暴露测试上界亦仅 `59.4%` | 已通读（含全图与红框图解） |
| [AgenticRL-Bench](./%5BEigentAI%202026%20TR%5D%20AgenticRL-Bench%20%E2%9C%85/) | Tech Report 2026-11 | Eigent AI (CAMEL-AI) | 跨越 Agentic RL 全栈 8 领域（22 任务：19 可验证 + 3 开放 `4×H200`）；最高 `pass@1` 仅 14%，揭露 `91%` 未解尝试仍报完成 | 已通读（含全栈图解） |
| ⭐ [Harbor-Index](./%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/) | NeurIPS 2026 (`2609.04298`) | Cornell / PKU / NTU / **Stanford** / **CMU** / **Anthropic** 等 | **【官方衍生】** 统一 93 套适配器横评 54 基准（6,627 题）；模型效应（`0.451`）是 Harness（`0.087`）的 `5.2×`；精炼 82 题 Harbor-Index 1.0 | 已通读（含双红框图解） |
| ⭐ [Terminal-Bench](./%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/) | ICLR 2026 (`2601.11868`) | **Stanford** / Laude / **Anthropic** / **MIT** / **UC Berkeley** 等 | **【官方正代 · TB 2.0（含 TB 1.0 归并）】** 容器化命令行终端评测框架、Harbor、Terminus 2 与精审 89 题数据集 | 已通读（含红框图解与版本全谱系） |
| ⭐ [Terminal-Bench 3.0](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/) | Harbor TR 2026-07 (`v3.0.0`) | **Stanford** / Laude / Harbor | **【官方正代 · TB 3.0】** 74 题 / 7 域；开启 Continuous Benchmark 与 Agent/Verifier 双容器隔离（`GPT-5.6 Sol` `34.4%`） | 基础收录 |
| ⭐ [Terminal-Bench 4.0 / 4.1](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/) | Harbor TR 2026-08 / 11 (`v4.0`–`v4.1`) | **Stanford** / Laude / Harbor | **【官方正代 · TB 4.x】** 66 题（+ 63 CPU-only）+ 8 小时超时校准 + RewardKit `Worker` 防作弊 `$0` 重判（`Opus 5.5` `65.76%`）；`v5.0` 筹备中 | 基础收录 |
| ⭐ [Terminal-Bench Challenges](./%5BHarbor%202026%20TR%5D%20Terminal-Bench-Challenges%20%28Stanford-Laude%29%20%E2%AD%90/) | Harbor TR 2026-06 | **Stanford** / Laude / Harbor | **【官方衍生】** 3 道超长程单任务大工程挑战（数天、`$1k+`、10k–500k LOC，无资源/超时上限） | 基础收录 |
| [EcoGym](./%5BNeurIPS%202026%5D%20EcoGym%20%28OPPO%29%20%E2%9C%85/) | NeurIPS 2026 (`2602.09514`) | OPPO AI Agent Team | 统一 POMDP 接口下 3 套可连续运行 365 天（1,000+ 步）长程交互经济环境 + 8 维诊断消融 | 已通读（含红框图解） |
| ⭐ [WideSearch](./%5BArxiv%202508.07999%5D%20WideSearch%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2508.07999 | **ByteDance Seed** | 200 道中英双语宽规模原子信息收集与整表验真基准（15+ 域）；Item F1 ~58% 但整表零漏成功率 SOTA 仅 `0–5%` vs 人类近 `100%` | 基础收录 |
| ⭐ [EdgeBench](./%5BArxiv%202607.05155%5D%20EdgeBench%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2607.05155 | **ByteDance Seed**（Seed Edge） | 134 题 ≥12 小时真实环境（~38,000 小时交互），首次测出环境学习 log-sigmoid 扩展律（$R^2=0.998$） | 基础收录 |
| [HarnessOpt-Bench](./%5BArxiv%202608.06301%5D%20HarnessOpt-Bench%20%28Scale%20AI%29/) | arXiv 2608.06301 | Scale AI (`vero`) | 沙盒化端到端 Harness 优化评测，对比 5 个前沿模型充当外层优化器的跨任务归一化增益与目标模型迁移性 | 基础收录 |
| ⭐ [HarnessDev](./%5BArxiv%202609.01437%5D%20HarnessDev%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2609.01437 | **ByteDance Seed** × SUTD × Georgia Tech | 2,207 题反向基准测 LLM 从零创造（Creation）与演化（Evolution）自身 Harness 能力 | 基础收录 |
| ⭐ [LHTB-2.0](./%5BArxiv%202610.14146%5D%20LHTB-2.0%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2610.14146 | **Tencent HY LLM Frontier** × UMD / NUS 等 | 77 题 / 13 域 3 小时进程检查点 + 密集进度阶梯（重建二元 `0.221` vs 过程 `0.653`） | 基础收录 |
| ⭐ [FeatureLoop](./%5BArxiv%202610.35488%5D%20FeatureLoop%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E6%B8%AF%E4%B8%AD%E6%96%87%29%20%E2%AD%90/) | arXiv 2610.35488 | **Tencent Hunyuan** × CUHK × HIT | 34 仓库 61 题动态演进需求编码基准（Evolution/Completion 双反馈环 + 累积防回归）；两轮内修复恢复率仅 `15.4%` | 基础收录 |
| ⭐ [SkillsBench](./%5BNeurIPS%202026%5D%20SkillsBench%20%28Berkeley-Stanford-CMU%29%20%E2%AD%90/) | NeurIPS 2026 (`2602.12670`) | **UC Berkeley** / **Stanford** / **CMU** / OSU | 首个将 Agent Skills 作为一等评测对象的容器化配对基准（`No Skills` vs `Curated Skills` + 100% `pytest` 验卷） | 基础收录 |
| ⭐ [GDPval](./%5BICLR%202026%5D%20GDPval%20%28OpenAI%29%20%E2%AD%90/) | ICLR 2026 (`2510.04374`) | **OpenAI** | 将职业经济价值核算、多模态办公交付物盲评与人工返工账本引入能力评测 | 基础收录 |
| ⭐ [SWE-Lancer](./%5BICML%202025%20Oral%5D%20SWE-Lancer%20%28OpenAI%29%20%E2%AD%90/) | ICML 2025 Oral (`2502.12115`) | **OpenAI** | 将软件工程评测扩展到全栈商业产品 E2E 浏览器验证、技术管理决策与真实 Upwork 货币产出 | 基础收录 |
| ⭐ [TheAgentCompany](./%5BNeurIPS%202025%5D%20TheAgentCompany%20%28CMU%29%20%E2%AD%90/) | NeurIPS 2025 D&B (`2412.14161`) | **CMU** / Duke | 全自托管容器多部门企业办公软件栈 + NPC 同事沟通 + Checkpoint 部分分公司级长程基准 | 基础收录 |
| ⭐ [AgentIF](./%5BNeurIPS%202025%20Spotlight%5D%20AgentIF%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/) | NeurIPS 2025 (`2505.16944`) | 清华大学 / 智谱 AI | 真实系统提示的原子化条件/工具/元约束遵循评测（AgentIF / AgentIF-OneDay） | 基础收录 |
| ⭐ [OdysseyBench](./%5BArxiv%202508.09124%5D%20OdysseyBench%20%28Microsoft%29%20%E2%AD%90/) | arXiv 2508.09124 | Edinburgh / **Microsoft** | 跨 Word/Excel/PDF/Email/Calendar 的多日长对话意图抽取与跨应用协同办公基准 | 基础收录 |
| ⭐ [DeepPlanning](./%5BArxiv%202601.18137%5D%20DeepPlanning%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) | arXiv 2601.18137 | Alibaba Qwen Team | 离线数据库沙盒 + 代码规则校验，测主动信息获取与全局时空/预算约束长程规划 | 基础收录 |
| ⭐ [DeepSearchQA](./%5BArxiv%202601.20975%5D%20DeepSearchQA%20%28DeepMind%29%20%E2%AD%90/) | arXiv 2601.20975 | **Google DeepMind** / Search / Kaggle | 面向 Deep Research 的完备清单集合召回、去重精度与防宽撒网对冲评测基准 | 基础收录 |
| [Hack-Verifiable-Terminal-Bench](./%5BArxiv%202608.22103%5D%20Hack-Verifiable-Terminal-Bench/) | arXiv 2608.22103 | Tel Aviv U. / UCSB | 在真实 CLI 编码环境中用确定性系统探针量化 Reward Hacking 行为 | 基础收录 |
| ⭐ [Co-Design Bench](./%5BArxiv%202610.35138%5D%20Co-Design-Bench%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) | arXiv 2610.35138 | **Alibaba Qwen** | 从 26K 真实编码回滚与追问筛选 273 个应用修改题（2,331 条隐藏检查表）+ Judge-then-Refute 反驳验证 | 基础收录 |
| ⭐ [E-Commerce Bench](./%5BArxiv%202608.30730%5D%20E-Commerce-Bench%20%28%E9%98%BF%E9%87%8CQwen-%E6%B8%AF%E7%A7%91%E5%A4%A7%29%20%E2%AD%90/) | arXiv 2608.30730 | **Alibaba Qwen** / HKUST | 确定性博弈内核 + LLM 自然语言外壳，测 365 天多店并发自主电商经营、多轮议价、大促与反欺诈 | 基础收录 |
| ⭐ [WebArena-Pro](./%5BNeurIPS%202026%5D%20WebArena-Pro%20%28Mila%29%20%E2%AD%90/) | NeurIPS 2026 (`2611.17955`) | Mila 等 | 20 个自托管异构 Web 应用 300 题，首次将内嵌音视频升为一等观测；实测 Coding Agent `62.3%` 碾压 WebAgent `30.3%` | 基础收录 |
| ⭐ [WeaveBench](./%5BArxiv%202606.09426%5D%20WeaveBench%20%28Microsoft%29%20%E2%AD%90/) | arXiv 2606.09426 | **Microsoft Research** | 8 域 114 道真实桌面长程任务，单条轨迹强制交织 GUI + CLI + Code + Browser 并配轨迹感知防作弊裁判 | 基础收录 |
| [FrontierEcon](./%5BArxiv%202612.12909%5D%20FrontierEcon%20%28%E4%BA%BA%E5%A4%A7%29/) | arXiv 2612.12909 | 中国人民大学 | 30 篇 2026 经济学五大顶刊实证研究（`1,603` 主检查点 ERT 树 + `232` 致命计量门控）；`GPT-6.2 Astra` Rigor `80.67%` 但 `Top-5 Mastery` 仅 `18.70%`、诊断节点 `7.2%` | 基础收录 |
| [Trace-Evolution-Bench](./%5BArxiv%202610.15055%5D%20Trace-Evolution-Bench/) | arXiv 2610.15055 | MatrixOrigin | 归因优先自进化评测协议：3 套冻结 80/20/40 包 + 四遍 `no_evolve` 噪声带 + 配对超额与退步审计；无一文本方法跨模型跨种子稳超噪声带 | 基础收录 |
| [ChainSWE](./%5BEMNLP%202026%5D%20ChainSWE%20%28NVIDIA-Gatech-Stanford%29/) | **EMNLP 2026** (`2607.02606`) | **NVIDIA** / UCL / NYU / Gatech / **Stanford** | 54 Python 项目 304 道按时间连续依赖维护 Issue 链（不重置仓库）：随链长增大通过率暴跌最高 `70%` | 基础收录 |
| [MemoryDojo](./%5BArxiv%202611.09721%5D%20MemoryDojo%20%28RPI-Microsoft%29/) | arXiv 2611.09721 | RPI / **Microsoft** | 4 域 155 条跨会话长程轨迹，横向追踪 5 类 Agent 记忆系统中的投毒信息传播与下游行为危害 | 基础收录 |
| [MasDrift](./%5BArxiv%202608.07556%5D%20MasDrift%20%28NYU-%E6%B8%AF%E7%90%86%E5%B7%A5-%E6%B8%85%E5%8D%8E%29/) | arXiv 2608.07556 | NYU-港理工-清华 | 用多轮生产力任务检验委派后是否仍遵守用户授权 | 基础收录 |
| [CoMemBench](./%5BArxiv%202609.32192%5D%20CoMemBench%20%28%E9%87%8D%E5%BA%86%E9%82%AE%E7%94%B5%29/) | arXiv 2609.32192 | 重庆邮电 | 同一工作流对照正常记忆和多出一条失效候选的情形 | 基础收录 |
| [MS-Eval](./%5BArxiv%202610.22869%5D%20MS-Eval%20%28%E8%A5%BF%E6%B9%96%E5%A4%A7%E5%AD%A6-%E6%B5%99%E5%A4%A7%29/) | arXiv 2610.22869 | 西湖大学-浙大 | 测量是否值得派发、派给谁以及派发得到的收益 | 基础收录 |
| [HSC-Bench](./%5BArxiv%202610.36523%5D%20HSC-Bench%20%28%E5%8C%97%E6%B5%B7%E9%81%93%E5%A4%A7%E5%AD%A6-%E4%B8%9C%E4%BA%AC%E5%A4%A7%E5%AD%A6%29/) | arXiv 2610.36523 | 北海道大学-东京大学 | 把找回代码证据与继续推进未完成任务分开测量 | 基础收录 |
| [SWE-Shift](./%5BArxiv%202610.32196%5D%20SWE-Shift%20%28%E6%B8%AF%E4%B8%AD%E6%96%87-%E5%A4%8D%E6%97%A6-%E6%B8%AF%E7%A7%91%E5%A4%A7-%E5%8C%97%E5%A4%A7%29/) | arXiv 2610.32196 | 港中文-复旦-港科大-北大 | 同一任务快照分出正常续做和中途变更两支，检验既有工作能否保留 | 基础收录 |
| [APEX-Agents](./%5BArxiv%202601.14242%5D%20APEX-Agents%20%28Mercor%29/) | arXiv 2601.14242 | Mercor | 480 道开源跨应用长程白领任务（投行分析师 / 管理顾问 / 公司律师）+ `Archipelago` 执行评测栈；`Gemini 3 Flash (High)` `Pass@1` `24.0%` | 基础收录 |

## 2. Agent Evaluation & Audit（评测协议、失败归因与基准审计，24 篇）

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| [Rethink-MAS](./%5BEMNLP%202026%5D%20Rethink-MAS%20%28Rice%29%20%E2%9C%85/) | **EMNLP 2026 Outstanding** (`2609.05933`) | Rice / CWRU | 单轴受控 `MAS` 评测框架（38 格 + 同预算随机剪枝对照）：5 种效率方法 20 主格平均 `ΔAcc −0.77`（vs 随机 `−0.44`），揭露 `AGP` 74% 塌缩、`GPTSwarm` 13/38 角色重排与 `AgentPrune` 全格增费 | 已通读（含红框图解） |
| [Skill-Uptake-Audit](./%5BArxiv%202612.01715%5D%20Skill-Uptake-Audit%20%E2%9C%85/) | arXiv 2612.01715 | UNSW / Macquarie | 87 题 × 4 模型洁净 `NS/WS` 对照（`32.2% → 42.0%`）；自然仅 `43.4%` 读 `SKILL.md`，读后失败 `90.7%` 为契约错配 | 已通读（含红框图解） |
| [SkillsBench-Audit](./%5BArxiv%202611.33943%5D%20SkillsBench-Audit%20%28NUS%29%20%E2%9C%85/) | arXiv 2611.33943 | Trine U. / NUS | 对 SkillsBench 做源码级审计与噪声感知重分析，拆解技能增益的真实构成 | 已通读（含红框图解） |
| [Leaderboard-Harness-Audit](./%5BArxiv%202612.00693%5D%20Leaderboard-Harness-Audit%20%28UW%29%20%E2%9C%85/) | arXiv 2612.00693 | Independent / UW | 从 2×2 双重差分交互对比审计 Terminal-Bench 与 SWE-bench 榜单能否区分模型特异性 Harness 优势 | 已通读（含红框图解） |
| ⭐ [AgenTracer-v2](./%5BNeurIPS%202026%5D%20AgenTracer-v2%20%28NUS-NTU-%E5%AD%97%E8%8A%82%29%20%E2%9C%85%E2%AD%90/) | NeurIPS 2026 | NUS / NJU / CUHK / OPPO / NTU / **ByteDance** | `Tracer-Flywheel` 确定性状态回滚+17类注入合成 `8,396` 轨 + `RLOO` 训练 `Qwen3-4B` 三阶段主动多跳归因；`Who&When` 达 `70.19%/28.17%` 与 `74.17%/52.80%`、`>300K` 超 `GPT-5.2` `+17.0 pp`，同工具 16 步对照证伪“仅靠特权工具”，赋能自修复最高 `+21.2%` 与 `MARTI` RL `+4.28%` | 已通读（含红框图解） |
| [AgenTracer](./%5BICLR%202026%5D%20AgenTracer%20%28NUS-%E6%B8%AF%E4%B8%AD%E6%96%87-NTU%29/) | ICLR 2026 (`2509.03312`) | NUS / CUHK / OPPO / NTU | 「反事实动作替换重跑 + 故障注入」构建 `TracerTraj-2.5K` 与多粒度 GRPO 训练 `AgenTracer-8B` | 基础收录 |
| [ReplayRCA](./%5BArxiv%202610.41025%5D%20ReplayRCA/) | arXiv 2610.41025 | Independent (OpsWorld) | 提出扣除 Paired Placebo 的 Causal Repair 协议；事后归因强不等于实时拦截强 | 基础收录 |
| [Who-and-When](./%5BICML%202025%20Spotlight%5D%20Who-and-When%20%28UW-NTU%29/) | ICML 2025 (`2505.00212`) | PSU / Duke / UW / NTU / AG2AI | 奠定「最早决定性错误 $(i^*, t^*)$」形式化定义与多智能体失败归因基准 | 基础收录 |
| [Who-and-When-Pro](./%5BNeurIPS%202026%5D%20Who-and-When-Pro/) | NeurIPS 2026 (`2607.09996`) | PSU / MBZUAI / OSU / AG2ai | 12,326 轨全模态代理失败归因基准，以确定性缓存 + 动作保真校验热启动消除前缀漂移 | 基础收录 |
| [Aegis](./%5BICLR%202026%5D%20Aegis%20%28%E5%8C%97%E5%A4%A7-%E6%B8%85%E5%8D%8E-NUS%29/) | ICLR 2026 (`2509.14295`) | PKU / BIGAI / THU / NUS | 多智能体 `MAST` 14 类错因规模化自动错误生成与归因基准 | 基础收录 |
| [AgentAuditor](./%5BNeurIPS%202025%5D%20AgentAuditor%20%28NTU%29/) | NeurIPS 2025 (`2506.00641`) | NYUAD / NTU / USyd / MBZUAI | 语义结构标签 + 无参层次聚类（FINCH）+ RAG-CoT 记忆构建人类水平安全评估器 | 基础收录 |
| [Terminal-Hardness-Audit](./%5BArxiv%202609.26826%5D%20Terminal-Hardness-Audit/) | arXiv 2609.26826 | XJTLU / UCSB | 把 Terminal-Bench 全败 0 分集按证据拆解为五类可审计状态，区分「真难」与「假难（坏 Oracle/基建故障）」 | 基础收录 |
| ⭐ [Benchmarks-as-Software](./%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/) | arXiv 2611.08417 | **Stanford** / Cornell | **【官方正代修订 · TB 2.1】** 确立持续维护的基准工程观，修补 TB 2.0 中 28/89 题，拆穿固定超时下慢 Harness 的速度劣势被误读为能力劣势 | 基础收录 |
| [tau2-Evaluator-Disagreement](./%5BArxiv%202611.14581%5D%20tau2-Evaluator-Disagreement/) | arXiv 2611.14581 | aSSIST / AIM Intelligence | 实证 LLM 裁判与离线状态真值 Oracle 的测量效度分歧，提出低成本 CI 边界校验 | 基础收录 |
| ⭐ [Harness Tax for GUI Agents](./%5BArxiv%202611.36377%5D%20GUI-Harness-Tax%20%28%E4%B8%8A%E6%B5%B7AI%20Lab%29%20%E2%AD%90/) | arXiv 2611.36377 | Shanghai AI Lab | 通过 126 种正交组合 `$Harness^2$` 框架定量审计 GUI Harness Tax：换一套动作/提示协议可差出 50+ pp 甚至排名反转 | 基础收录 |
| [HarnessTax](./%5BArxiv%202612.05657%5D%20HarnessTax%20%28Berkeley%29/) | arXiv 2612.05657 | **UC Berkeley** | 8 模型 × 3 生产编码 Harness × 4 基准（`11,887` 轨）与 5 组件单因素消融：Harness 成功率 SD 仅 `1.8 pp`（模型 `15.9 pp` 的 `1/9`）但费用税中位 `1.33×`（最高 `5.1×`），极简 4 工具 `Pi` 全基准居帕累托前沿 | 基础收录 |
| [Econometric-Decisions](./%5BArxiv%202612.16805%5D%20Econometric-Decisions%20%28Baylor-Amazon%29/) | arXiv 2612.16805 | Baylor / **Amazon** | `Claude Code`（Opus 4.6/5）3,200 次运行 $2^5$ 因子审计：Opus 5 同输入同值率仅 `1%`（平均 `80.6` 异值），DiD 指南压 TWFE 至 `3–13%` 但叠加上下文线索反弹至 `85–97%`，揭露高披露缺口 | 基础收录 |
| ⭐ [MAST](./%5BNeurIPS%202025%20Spotlight%5D%20MAST%20%28Berkeley%29/) | **NeurIPS 2025 Spotlight** (`2503.13657`) | **UC Berkeley** | 跨 7 个 MAS 框架标注 `1,600+` 轨迹（`MAST-Data`），建立 3 大类 **14 种多智能体失效分类法**（$\kappa=0.88$） | 基础收录 |
| [SWE-TaskFlow](./%5BArxiv%202610.09633%5D%20SWE-TaskFlow%20%28JetBrains%29/) | arXiv 2610.09633 | **JetBrains Research** | 统计 `4,782` 条真实 IDE 会话并将静态 SWE 基准重构为多轮混合意图 TaskFlow；多轮交互使成本约翻倍并改变排序 | 基础收录 |
| [When-Summaries-Become-Instructions](./%5BArxiv%202611.06545%5D%20When-Summaries-Become-Instructions%20%28University%20at%20Albany%29/) | arXiv 2611.06545 | University at Albany | 在同一快照重放，判断摘要里新增的规则是否改变后续行为 | 基础收录 |
| [Multi-Agent-Memory-Inconsistency](./%5BArxiv%202611.22245%5D%20Multi-Agent-Memory-Inconsistency%20%28UCSD-HPE-Intel%29/) | arXiv 2611.22245 | UCSD-HPE-Intel | 跟踪一对冲突证据从读取到最终报告的逐层流失 | 基础收录 |
| [Preregistered-Handoffs](./%5BArxiv%202612.04274%5D%20Preregistered-Handoffs%20%28UMass%20Amherst-Duke-UIUC%29/) | arXiv 2612.04274 | UMass Amherst-Duke-UIUC | 用多轮预注册复验交接格式与合并时回查原问的效果 | 基础收录 |
| [Facts-Without-Rules](./%5BFindings%20of%20EMNLP%202026%5D%20Facts-Without-Rules%20%28UIUC%29/) | Findings of EMNLP 2026 | UIUC | 分别测量事实内容与约束其使用范围的元数据能否共同保留 | 基础收录 |
| [Commit-Time-Authorization](./%5BArxiv%202607.10487%5D%20Commit-Time-Authorization/) | arXiv 2607.10487 | 未列机构 | 分别检查过去观察到的授权和当前动作实际适用的授权 | 基础收录 |

---

## 跨子方向关联

- 与 [Domain-Agent](../Domain-Agent/) 强相关：垂直生物医学与自然科学发现基准 [NatureBench](../Domain-Agent/Bio-Science/%5BArxiv%202606.24530%5D%20NatureBench%20%28%E6%B8%85%E5%8D%8E-Harvard%29%20%E2%9C%85%E2%AD%90/) 与 Terminal-Bench 官方自然科学分支 [Terminal-Bench-Science 0.1](../Domain-Agent/Bio-Science/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Science-0.1%20%28Stanford-Laude%29%20%E2%AD%90/) 归入 [Domain-Agent/Bio-Science](../Domain-Agent/Bio-Science/)，19 篇金融投研/建模/搜索/交易基准（含 [FinEvo-Bench](../Domain-Agent/Finance/%5BArxiv%202608.06144%5D%20FinEvo-Bench%20%28%E5%8C%97%E8%88%AA-%E9%98%BF%E9%87%8CQwen%29%20%E2%9C%85%E2%AD%90/)、[BigFinanceBench](../Domain-Agent/Finance/%5BArxiv%202606.03829%5D%20BigFinanceBench%20%28OpenAI%29%20%E2%AD%90/)、[ATLAS-Finance](../Domain-Agent/Finance/%5BArxiv%202611.22085%5D%20ATLAS-Finance%20%E2%9C%85/)、[FrontierFinance](../Domain-Agent/Finance/%5BArxiv%202608.11683%20TR%5D%20FrontierFinance/)、[Finance-Last-Exam](../Domain-Agent/Finance/%5BArxiv%202612.10511%20TR%5D%20Finance-Last-Exam%20%28MiniMax%29%20%E2%9C%85/)、`BankerToolBench`、`BlueFin`、`GAUGE`、`Hedge-Bench`、`FinFIRST`、`LiveTradeBench`、`QuantBench` 等）归入 [Domain-Agent/Finance](../Domain-Agent/Finance/)（全景评测时间线 [TIMELINE.md](./TIMELINE.md) 仍保留跨目录对比）。
- 与 [Harness](../Harness-RSI/) 强相关：[RADAR](../Harness-RSI/%5BArxiv%202609.32528%5D%20RADAR%20%E2%9C%85/) 审计 `DS-STAR` 580 条零分运行发现 `69.8%` 为静默错误；`AgenticRL-Bench` 与 `Harbor-Index` 定量拆解了模型效应与 Harness 效应。
- 与 [Tool-Use](../Tool-Use/) 强相关：`WebArena-Pro`、`WeaveBench` 与 `GUI-Harness-Tax` 分别从网页多模态观测、GUI+CLI 混合编排与脚手架税三个维度，定量呼应 [GUI vs. CLI](../Tool-Use/%5BArxiv%202606.24551%5D%20GUI-vs-CLI%20%28Yale%29%20%E2%AD%90/)、[Unbrowse](../Tool-Use/%5BArxiv%202604.00694%5D%20Unbrowse-Shadow-APIs%20%28NUS%29%20%E2%AD%90/) 与 [CUAWright](../Tool-Use/%5BArxiv%202610.04116%5D%20CUAWright%20%28Microsoft%29%20%E2%AD%90/)。
- 与 [Skills](../Skills/) & [RSI](../Harness-RSI/) 强相关：[SkillsBench](./%5BNeurIPS%202026%5D%20SkillsBench%20%28Berkeley-Stanford-CMU%29%20%E2%AD%90/)、`Skill-Uptake-Audit` 与 `SkillsBench-Audit` 是评估技能包真实增益的基准与审计基线；围绕它们展开的方法优化、消费评估与执行对照集中在 [Skills](../Skills/)（[SkillOpt](../Skills/%5BNeurIPS%202026%20Spotlight%5D%20SkillOpt%20%28Microsoft-%E4%B8%8A%E4%BA%A4%29%20%E2%9C%85/)、[SkillLens](../Skills/%5BNeurIPS%202026%5D%20SkillLens%20%28%E5%A4%8D%E6%97%A6-Microsoft-%E4%B8%8A%E4%BA%A4%29/)、[GoSkills](../Skills/%5BNeurIPS%202026%5D%20GoSkills%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-%E4%B8%AD%E5%A4%A7-UCSD%29/)、[Subagents vs Agent Skills](../Skills/%5BNeurIPS%202026%5D%20Subagents-vs-Agent-Skills%20%28Microsoft-Cornell%29%20%E2%9C%85/)、[When Skills Fail to Compose](../Skills/%5BArxiv%202611.34398%5D%20When-Skills-Fail-to-Compose/)），通用 Harness 进化审计对照 [ASSAY](../Harness-RSI/%5BArxiv%202612.17171%5D%20ASSAY%20%28UChicago-MIT-Stanford%29/)、[HSAD](../Harness-RSI/%5BArxiv%202610.13000%20TR%5D%20HSAD%20%E2%9C%85/)、[RRSI](../Harness-RSI/%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/) 与 [GUARD](../Harness-RSI/%5BArxiv%202611.23476%5D%20GUARD%20%28Google%20Cloud%29%20%E2%AD%90/)。
