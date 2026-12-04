![Paper Reading Banner](./banner.png)

# Paper Reading 📚

Eason 的文献阅读仓库，以 **Agent** 与 **Robotic** 为两大长期主线组织。每篇精读论文保留原文 + 内嵌批注，通读论文配原图编号红框图解与核心结果核验。

> **2026-11-29 起在 Zotero 里读论文。** 条目、PDF、高亮和短笔记都在 Zotero 个人库（按课题分 collection，PDF 放 Dropbox `Zotero-PDF/`），agent 通过 Zotero 本地 API 维护。本仓库保存逐节批读笔记，并由 Zotero 导出镜像到 [`zotero-export/`](./zotero-export/)；仓库目录和 Zotero 条目的对照见 [`zotero/INDEX.md`](./zotero/INDEX.md)，分工和每台机器的设置见 [`zotero/README.md`](./zotero/README.md)。仓库里不再放 PDF。

## 为什么有这个仓库

要读的论文很多，难的不是读，而是读完留不下来：读过的找不到，理解了的没归档，归档了的做项目时用不上。这个仓库把「读 → 理解 → 归档 → 用得上」交给 agent 跑成一条流水线，每篇论文读完都留下能检索的东西。

| 环节 | 怎么做 | 留下什么 |
|---|---|---|
| 快速拆解 | 丢一个 arXiv 号，agent 用 `paper-reading` 技能解析全文、讲清楚，需要时逐节批读 | 全文 `full.md`、逐节批读 `sections/`、红框图解 |
| 自动归类 | 按 `Agent` / `Robotic` 主线放进对应目录和 Zotero collection，首页索引同步更新 | 课题目录、索引表 |
| 标出用处 | 每篇卡片写明哪个模块或做法对我们哪个方向的哪件事有用 | 卡片里的「对我们的用处」 |
| 经验回流 | 读出来的读法、写法、画图做法记账，攒够了改进技能 | [LESSONS.md](./LESSONS.md)、[FIGURES.md](./FIGURES.md) |

三个定位：

1. **Agent 与 Robotic 是两大长期主线。** 所有 Agent 及大厂模型架构相关论文统一收在 [`Agent/`](./Agent/)（7 个子方向）；具身智能 VLA、物理世界模型与实时推理加速统一收在 [`Robotic/`](./Robotic/)（2 个子方向）；另有 `MLLM-Token-Compression/` 保留在顶层。
2. **一个课题读到啃透为止。** 同一课题的论文在同一个会话里接着读，上下文一直攒着，不读一篇收一篇。
3. **这是后续工作的语料库。** 全文、批读和图解都按固定结构留痕，写论文、做实验、让 agent 检索时直接拿来用。

想知道仓库现在读到什么程度，跑 `python3 scripts/repo_status.py`：每个课题的篇数、批读深度、索引漏列和检查警告都是现查的。

## 怎么用这个仓库

- **放论文**：把 arXiv 号、DOI 或 PDF 丢给 agent，说清要「收录」还是「批读」。agent 先在 Zotero 建条目，再把笔记写进对应课题目录，读完自动提交并推到 `main`。
- **读图**：架构图、方法图在原图副本上打编号红框逐框讲；读到画得好的图记进 [FIGURES.md](./FIGURES.md)，作为画图参考图库的候选。
- **经验回流**：每篇读完把学到的读法、写法、画图做法记进 [LESSONS.md](./LESSONS.md)，攒够了给技能库 [agent-skills](https://github.com/EasonAI-5589/agent-skills) 开 PR。技能都在技能库，本仓库不放技能。
- **关注追踪**：按 **「大厂前沿技术掌门人（腾讯混元/字节 Seed/Google/OpenAI/Anthropic 等）× 顶级高校实验室 PI」** 双轨组织的清单见 [WATCHLIST.md](./WATCHLIST.md)（与小红书 `xiaohongshu` 检索词表同步）。
- agent 的完整约定见 [AGENTS.md](./AGENTS.md)，批读格式见 [docs/batch-reading-format.md](./docs/batch-reading-format.md)。

---

## 课题列表

### 🤖 Agent（长期主线）
所有和 Agent 及底层大模型架构相关的论文都收在 [`Agent/`](./Agent/) 下，按 7 个子方向归类；收什么/不收什么见 [Agent/README.md](./Agent/README.md)。

#### 🏗️ Foundation Models（大厂模型架构与技术报告，1 篇）
大厂旗舰底座模型的架构创新（注意力/MoE/长上下文）与 Agentic 后训练技术报告（Kimi、DeepSeek、Qwen、ByteDance Seed、Tencent Hunyuan、Claude、Gemini 等）；目录说明见 [Agent/Foundation-Models/README.md](./Agent/Foundation-Models/README.md)。

| 论文 | 发布 | 机构 | 核心架构 / 技术亮点 |
|------|------|------|----------------------|
| [Seed2.0 Model Card](./Agent/Foundation-Models/%5BArxiv%202607.00248%5D%20Seed2.0/) | arXiv 2607.00248 | ByteDance Seed | **前瞻性评测牵引的旗舰底座**（基础收录）- 重点攻克长尾知识与复杂指令遵循，强化推理、视觉与搜索能力 |

#### 🧬 RSI（递归自我改进与自演化，57 篇）
涵盖 RSI 综述与元审计（4 篇）及五大方向：代码/算法演化（5）、自指元改进（5）、冻结权重 Harness/Skill 自改进（25）、Harness×权重协同演化（11）、验证器共演化与祛魅门控（7）；完整分节地图、七大可复用机制与推荐阅读顺序见 [Agent/RSI/README.md](./Agent/RSI/README.md)，242 篇全景时间线见 [TIMELINE.md](./Agent/RSI/TIMELINE.md)。

| 论文 | 会议 / ID | 方向与核心机制 |
|------|-----------|----------------|
| ⭐ [Survey: Two Perspectives on RSI](./Agent/RSI/%5BArxiv%202610.14625%5D%20Survey-RSI-Two-Perspectives/) | arXiv 2610.14625 | **综述** - 4 组 9 维统一 RSI 设计空间 + 深度学习/演化计算机制映射（附 `awesome-rsi`） |
| ⭐ [Survey: What Improves, Who Drives It](./Agent/RSI/%5BArxiv%202611.37168%5D%20Survey-RSI-Roadmap/) | arXiv 2611.37168 | **综述** - 「What Improves × Who Drives Improve」双轴分类 + 7 阶段可靠 RSI 路线图 |
| [Survey: Trustworthy RSI](./Agent/RSI/%5BArxiv%202610.35193%5D%20Survey-Trustworthy-RSI/) | arXiv 2610.35193 | **综述** - 可信 RSI 四主题 × 三视角 × S1–S4+RI 分阶段风险、退化与可控性框架 |
| ⭐ [Auditing the Product, Not the Recursion](./Agent/RSI/%5BArxiv%202610.27610%5D%20Auditing-Product-Not-Recursion/) | arXiv 2610.27610 | **元审计** - 114 篇全文编码：90 篇自称 RSI 仅 22% 重跑 ≥2 轮，26 篇宣称改进器变强仅 **4 篇**同起点等预算对比 |
| [AlphaEvolve](./Agent/RSI/%5BArxiv%202506.13131%5D%20AlphaEvolve%20%E2%9C%85/) / [Google-ERA](./Agent/RSI/%5BNature%202026%5D%20Google-ERA%20%E2%9C%85/) / [ShinkaEvolve](./Agent/RSI/%5BICLR%202026%5D%20ShinkaEvolve%20%E2%9C%85/) / [ArchAgent v2](./Agent/RSI/%5BArxiv%202608.09874%5D%20ArchAgent-v2%20%E2%9C%85/) | arXiv 2506 / Nature 2026 / ICLR 2026 / arXiv 2608 | **代码演化（已通读）** - 整文件演化与 2026 后续谱系：Google-ERA 跨六域科学软件（Flat UCB+两两重组）、ShinkaEvolve 150 样本破圆堆叠并附 MoE LBL、ArchAgent v2 级联分治芯片预取（DPC4 `+3.8%`） |
| [DGM](./Agent/RSI/%5BArxiv%202505.22954%5D%20DGM/) / [Hyperagents](./Agent/RSI/%5BArxiv%202603.19461%5D%20Hyperagents/) / [Skill^∞](./Agent/RSI/%5BArxiv%202610.35434%5D%20Skill-Infinity/) | 2505 / 2603 / 2610 | **自指元改进** - Agent 改写自身源码 / 跨领域元修改器 / Meta-Skill 递归优化自身（另含 [RSI-Opt](./Agent/RSI/%5BArxiv%202610.32026%5D%20RSI-Opt/)、[SIM](./Agent/RSI/%5BArxiv%202611.18856%5D%20SIM%20%E2%9C%85/)） |
| [AutoHarness](./Agent/RSI/%5BArxiv%202603.03329%5D%20AutoHarness%20%E2%9C%85/) / [RRSI](./Agent/RSI/%5BArxiv%202609.24972%5D%20RRSI%20%E2%9C%85/) / [Harness²](./Agent/RSI/%5BArxiv%202610.14224%5D%20Harness2%20%E2%9C%85/) | arXiv 2603 / 2609 / 2610 | **冻结权重自改进**（已通读）- 代码护栏合成 / 七项正则化 OOD 提分降 36.3% Token / 无判分器双层递归（另含 [AHE](./Agent/RSI/%5BArxiv%202604.25850%5D%20AHE/)、[HarnessX](./Agent/RSI/%5BArxiv%202606.14249%5D%20HarnessX/)、[TTHE](./Agent/RSI/%5BArxiv%202607.08124%5D%20TTHE/)、[RiseHarness](./Agent/RSI/%5BArxiv%202610.27435%5D%20RiseHarness/)、[SKILLTIDE](./Agent/RSI/%5BArxiv%202612.04441%5D%20SKILLTIDE/)、[JIT-Agent](./Agent/RSI/%5BArxiv%202608.25593%5D%20JIT-Agent%20%E2%9C%85/)、[HSAD](./Agent/RSI/%5BArxiv%202610.13000%5D%20HSAD%20%E2%9C%85/)、[RSIAgent](./Agent/RSI/%5BArxiv%202609.15364%5D%20RSIAgent/)、[MaD-RSI](./Agent/RSI/%5BArxiv%202610.28201%5D%20MaD-RSI/)、[MESH](./Agent/RSI/%5BArxiv%202612.00733%5D%20MESH/) 等 25 篇） |
| [TTT-Discover](./Agent/RSI/%5BArxiv%202601.16175%5D%20TTT-Discover%20%E2%9C%85/) / [Self-HPO](./Agent/RSI/%5BArxiv%202610.22791%5D%20Self-HPO/) / [CoEvo-RSI](./Agent/RSI/%5BArxiv%202610.25078%5D%20CoEvo-RSI/) / [Evo²](./Agent/RSI/%5BArxiv%202610.13025%5D%20Evo2/) | arXiv 2601 / 2609 / 2610 | **权重×Harness 共演化 / 测试时 RL** - 单题测试时 LoRA RL（$J_\beta$ + `max`-`PUCT` 开源反超 AlphaEvolve）/ 交替 H/P 步联合超加性 / 双向历史继承治脑-身错配 / EvoTIDE（另含 [Environment-Evolution](./Agent/RSI/%5BArxiv%202609.04128%5D%20Environment-Evolution/)、[Recursive-Self-Rewrite](./Agent/RSI/%5BArxiv%202610.02826%5D%20Recursive-Self-Rewrite/)、[Terminal-RSI](./Agent/RSI/%5BArxiv%202610.22192%5D%20Terminal-RSI/)、[HarnessRL](./Agent/RSI/%5BArxiv%202610.26426%5D%20HarnessRL/)、[BaseRSI](./Agent/RSI/%5BArxiv%202611.24578%5D%20BaseRSI%20%E2%9C%85/) 等 11 篇） |
| [UCoE](./Agent/RSI/%5BArxiv%202610.17609%5D%20UCoE/) / [More-Memory-Worse-Agents](./Agent/RSI/%5BArxiv%202610.27406%5D%20More-Memory-Worse-Agents/) / [Self-Regression-Test](./Agent/RSI/%5BArxiv%202611.36802%5D%20Self-Regression-Test/) | arXiv 2610 / 2611 | **验证器与组合门控** - 可执行验证器免训练共演化 / 揭示 Error Reproduction 与 Anti-Persistence / 正负行为契约回归套件（全量 57 篇列表见 [Agent/RSI/README.md](./Agent/RSI/README.md)） |

#### 🛠 Harness（静态/运行时框架与上下文工程，6 篇）
上下文工程、组件受控解剖、运行时防静默错误校验与 Agent 运行框架（动态自改进演化统一在 [Agent/RSI](./Agent/RSI/)）；目录说明见 [Agent/Harness/README.md](./Agent/Harness/README.md)。

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| [Context-Folding (FoldAgent)](./Agent/Harness/%5BArxiv%202510.11967%5D%20Context-Folding/) | arXiv 2510.11967 | ByteDance Seed 等（基础收录）：主动分支 `branch/fold` 上下文 + FoldGRPO，活跃上下文缩小 **10×** 胜静态滚动摘要 |
| [PhoneHarness](./Agent/Harness/%5BArxiv%202606.14832%5D%20PhoneHarness/) | arXiv 2606.14832 | Tencent Hunyuan（基础收录）：移动端 GUI + CLI + 工具混合动作 Harness 与可观测副作用基准，通过率 `75.0%`（`+12.9 pp`） |
| [RADAR](./Agent/Harness/%5BArxiv%202609.32528%5D%20RADAR%20%E2%9C%85/) | arXiv 2609.32528 | Independent / Purdue（已通读）：揭露 `DS-STAR` 580 条零分中 `69.8%` 为“代码跑通却交错”的静默错误；以证据保真探索 + 类型化算子运行时校验使总静默错误降 `-28.6%`（转换错降 `-70.2%`），但 `Scope/selection` 仍占残余 `55.7%` |
| [Demystifying Autoresearch Harness](./Agent/Harness/%5BArxiv%202611.28244%5D%20Demystifying-Autoresearch-Harness/) | arXiv 2611.28244 | HKUST / UTokyo / NTU / NVIDIA（基础收录）：量化科研 Agent Harness 组件独立作用，证明独立实验记录 + Context Folding 胜摘要，选择性 Skill Deletion 胜合并 |
| [Letting Models Manage Their Own Context](./Agent/Harness/%5BArxiv%202611.34147%5D%20Letting%20Models%20Manage%20Their%20Own%20Context%20%E2%9C%85/) | arXiv 2611.34147 | NVIDIA 实证报告（收录 + 通读）：同一框架 NOOA 里对比「框架管」和「模型自己管」上下文压缩，GPT-6.1 Sol 在 32K 预算下 21%→56%，但 Opus 5.5 几乎不用 API；后缀 KV 复用每次请求再省 4–15% prefill |
| [Freehand](./Agent/Harness/%5BArxiv%202612.02442%5D%20Freehand/) | arXiv 2612.02442 | Microsoft Research Asia 等（基础收录）：Bitter Lesson 极简 Harness，仅给 Shell + 自管理记忆 + Meter，5 域 11 设置全胜各自原生 CLI（`+5.1` 分、成本 `-49%`） |

#### 🧠 Memory（外置记忆 + 参数化记忆/TTT + 隐式记忆，23 篇）
统一收录 Agent 记忆全谱系；完整分节与说明见 [Agent/Memory/README.md](./Agent/Memory/README.md)。

| 论文 | 会议 | 类型与方法特点 |
|------|------|----------------|
| [Survey: Memory in the Age of AI Agents](./Agent/Memory/%5BArxiv%202512.13564%5D%20Memory%20in%20the%20Age%20of%20AI%20Agents%20%E2%9C%85/) | arXiv 2512.13564 | **外置/综述** - Forms×Functions×Dynamics 三维分类框架，400+ 文献 |
| [Coconut](./Agent/Memory/%5BICLR%202025%5D%20Coconut%20%E2%9C%85/) | ICLR 2025 | **隐式** - Chain of Continuous Thought，hidden state 直接反馈做 latent reasoning，涌现 BFS |
| [MA-LMM](./Agent/Memory/%5BCVPR%202024%5D%20MA-LMM%20%E2%9C%85/) | CVPR 2024 | **外置** - Dual memory bank (visual+query) + MBC 压缩，在线逐帧处理，plug-and-play |
| [G-Memory](./Agent/Memory/%5BNeurIPS%202025%5D%20G-Memory%20%E2%9C%85/) | NeurIPS 2025 Spotlight | **外置** - 三层图记忆 (Query→Insight→Interaction)，双向遍历 + agentic update |
| [VisMem](./Agent/Memory/%5BArxiv%202511.11007%5D%20VisMem%20%E2%9C%85/) | arXiv 2511.11007 | **隐式** - 短期（视觉）+ 长期（语义）latent vision memory，特殊 token 按需调用，两阶段 GRPO |
| [Mirage](./Agent/Memory/%5BArxiv%202506.17218%5D%20Mirage%20%E2%9C%85/) | arXiv 2506.17218 | **隐式** - Machine Mental Imagery，hidden state 重铸为 latent visual token，两阶段 SFT+RL |
| [MemEvolve](./Agent/Memory/%5BArxiv%202512.18746%5D%20MemEvolve%20%E2%9C%85/) | ICML 2026 | **外置** - EvolveLab 四组件统一记忆库（12 套系统）+ 双层元进化，Flash-Searcher 最高 +17.06 pp（完整批读） |
| [AgeMem](./Agent/Memory/%5BArxiv%202601.01885%5D%20AgeMem%20%E2%9C%85/) | arXiv 2601.01885 | **外置** - 统一 LTM+STM 为 tool action，三阶段渐进 RL + step-wise GRPO，5 benchmark SOTA |
| [Mem-T](./Agent/Memory/%5BArxiv%202601.23014%5D%20Mem-T%20%E2%9C%85/) | arXiv 2601.23014 | **外置** - 层次化记忆数据库 + 密集化奖励训练 Memory Agent |
| [MemSkill](./Agent/Memory/%5BArxiv%202602.02474%5D%20MemSkill%20%E2%9C%85/) | arXiv 2602.02474 | **外置** - Memory 操作 → 可学习可进化 skill，Controller(RL)+Executor+Designer 闭环 |
| [LatentMem](./Agent/Memory/%5BArxiv%202602.03036%5D%20LatentMem%20%E2%9C%85/) | arXiv 2602.03036 | **隐式** - 可学习多智能体 latent memory，Memory Composer + LMPO，角色感知 + token 高效 |
| [MemGen](./Agent/Memory/%5BICLR%202026%5D%20MemGen%20%E2%9C%85/) | ICLR 2026 | **隐式** - 生成式隐式记忆，推理-记忆交织，超 ExpeL/AWM 38% |
| [MemoryLLM](./Agent/Memory/%5BICML%202024%5D%20MemoryLLM%20%E2%9C%85/) | ICML 2024 | **参数化** - Transformer 隐空间 memory pool (1B params)，免反传自更新，百万次更新无退化 |
| [M+](./Agent/Memory/%5BICML%202025%5D%20M-Plus%20%E2%9C%85/) | ICML 2025 | **参数化** - MemoryLLM + CPU 端 Long-Term Memory + 联合训练检索器，知识保留 20k→160k+ |
| [Titans](./Agent/Memory/%5BArxiv%202501.00663%5D%20Titans%20%E2%9C%85/) | arXiv 2501.00663 | **参数化** - Neural long-term memory (surprise + momentum + weight decay)，MAC/MAG/MAL，2M+ context |
| [Nested Learning](./Agent/Memory/%5BNeurIPS%202025%5D%20Nested-Learning%20%E2%9C%85/) | NeurIPS 2025 | **参数化** - 嵌套优化范式，优化器 = 联想记忆，Continuum Memory System + Hope 架构 |
| [ParamMem](./Agent/Memory/%5BArxiv%202602.23320%5D%20ParamMem%20%E2%9C%85/) | arXiv 2602.23320 | **参数化** - 参数化 reflection 记忆，LoRA 编码跨样本反思模式，~500 样本即有效 |
| [In-Place TTT](./Agent/Memory/%5BICLR%202026%5D%20In-Place%20TTT%20%E2%9C%85/) | ICLR 2026 | **参数化** - MLP $W_{\text{down}}$ 复用为 fast weights，NTP 对齐目标 + chunk-wise 更新 |
| ⭐ [LaCT (TTT Done Right)](./Agent/Memory/%5BArxiv%202505.23884%5D%20TTT-Done-Right%20%E2%9C%85/) | arXiv 2505.23884 | **参数化** - Large Chunk TTT (2K~1M)，GPU 利用率 <5%→70%，SwiGLU+Muon，三模态 |
| [TTT-E2E](./Agent/Memory/%5BArxiv%202512.23675%5D%20E2E-TTT-LongContext%20%E2%9C%85/) | arXiv 2512.23675 | **参数化** - SWA Transformer + inner-loop NTP TTT + outer-loop meta-learning，128K prefill 2.7× 加速 |
| [DMLR](./Agent/Memory/%5BArxiv%202512.12623%5D%20DMLR%20%E2%9C%85/) | arXiv 2512.12623 | **隐式** - Test-time + Training-free 多模态 latent 推理，L=4 latent think tokens + Dynamic Visual Injection |
| [Hy-Memory-30B-A3B](./Agent/Memory/%5BArxiv%202610.22196%5D%20Hy-Memory-30B-A3B/) | arXiv 2610.22196 | **外置**（基础收录）- Tencent Hunyuan：Memory OPD + Attributed RL 专训 30B-A3B MoE 记忆写入器，全胜 Mem0/MemOS/EverMemOS（`55.49%` 胜 Opus 5） |
| [Cortex](./Agent/Memory/%5BArxiv%202610.20399%5D%20Cortex/) | arXiv 2610.20399 | **参数化**（基础收录）- ByteDance Seed：前瞻性查询蒸馏为结构化 FFN 更新，50 次编辑恢复 `88.9%` 增益并保留 `99.8%` 非目标能力 |

#### 🧪 Evaluation & Benchmark（37 篇）
Agent 任务与模拟环境基准（24 篇）、评测协议、失败归因与基准/榜单审计（13 篇）；全部 37 篇完整索引见 [Agent/Evaluation-Benchmark/README.md](./Agent/Evaluation-Benchmark/README.md)（下表列代表性通读与核心基准）：

| 论文 | 发表 | 方法特点 |
|------|------|----------|
| [NL2Repo-Bench](./Agent/Evaluation-Benchmark/%5BICML%202026%5D%20NL2Repo-Bench%20%E2%9C%85/) | ICML 2026 (`2512.12730`) | **Benchmark** - ByteDance Seed / PKU / M-A-P：单份 ~18.8K tokens 文档从零构建 104 个 Python 仓库 + 上游 `pytest` 验真；榜首 `40.2%`（`Pass@1=3`），暴露 `Qwen3-T` `49.0%` 早停与 `GPT-5` `84.5%` 未完成停摆，暴露测试集上界亦仅 `59.4%`（已通读） |
| [NatureBench](./Agent/Evaluation-Benchmark/%5BArxiv%202606.24530%5D%20NatureBench%20%E2%9C%85/) | arXiv 2606.24530 | **Benchmark** - `NatureGym` 从 *Nature* 子刊提炼 90 道去源方法科研发现题（6 域 333 实例）；最强 `Opus 4.7` 仅 `17.8%` Surpass / `47.8%` Match-SOTA，`82.7%` 靠监督工程转译（已通读） |
| [AgenticRL-Bench](./Agent/Evaluation-Benchmark/%5BEigentAI%202026%5D%20AgenticRL-Bench%20%E2%9C%85/) | Eigent AI 2026-11 | **Benchmark** - 22 个真实 RL 研发栈任务（19 可验证 + 3 开放 `4×H200`）；最高 `pass@1` 仅 14%，91% 未解尝试仍报完成（已通读） |
| [FinEvo-Bench](./Agent/Evaluation-Benchmark/%5BArxiv%202608.06144%5D%20FinEvo-Bench%20%E2%9C%85/) | arXiv 2608.06144 | **Benchmark** - 北航 / 阿里 Qwen DianJin（已通读）：6 金融领域 × 20 场景 × 120 开放式多文件题纵向自进化基准；Skill-only (93.71) 胜无约束 Memory+Skills (89.47)、诊断反馈胜完整参考答案 |
| [Harbor-Index](./Agent/Evaluation-Benchmark/%5BNeurIPS%202026%5D%20Harbor-Index%20%E2%9C%85/) | NeurIPS 2026 (`2609.04298`) | **Benchmark** - 集成 93 适配器横评 54 基准（6,627 题，模型效应 `0.451` vs Harness `0.087`）；审计精炼 82 题元数据集（已通读） |
| [Terminal-Bench](./Agent/Evaluation-Benchmark/%5BICLR%202026%5D%20Terminal-Bench%20%E2%9C%85/) | ICLR 2026 | **Benchmark** - 容器化命令行终端评测框架与 Terminal-Bench 2.0 高难数据集（已通读） |
| [EcoGym](./Agent/Evaluation-Benchmark/%5BNeurIPS%202026%5D%20EcoGym%20%E2%9C%85/) | NeurIPS 2026 (`2602.09514`) | **Benchmark** - 统一 POMDP 接口 3 套 365 天（1,000+ 步）交互经济环境与 8 维诊断消融（已通读） |
| [Skill-Uptake-Audit](./Agent/Evaluation-Benchmark/%5BArxiv%202612.01715%5D%20Skill-Uptake-Audit%20%E2%9C%85/) | arXiv 2612.01715 | **Evaluation** - 87 题 × 4 模型洁净 `NS/WS` 对照（`32.2% → 42.0%`）；自然仅 `43.4%` 读 `SKILL.md`，读后失败 `90.7%` 为契约错配（已通读） |
| [SkillsBench-Audit](./Agent/Evaluation-Benchmark/%5BArxiv%202611.33943%5D%20SkillsBench-Audit%20%E2%9C%85/) | arXiv 2611.33943 | **Evaluation** - SkillsBench 源码级审计与噪声感知重分析（已通读） |
| [Leaderboard-Harness-Audit](./Agent/Evaluation-Benchmark/%5BArxiv%202612.00693%5D%20Leaderboard-Harness-Audit%20%E2%9C%85/) | arXiv 2612.00693 | **Evaluation** - 2×2 双重差分审计 Terminal-Bench 与 SWE-bench 榜单的 Harness 模型特异性（已通读） |
| [AgenTracer-v2](./Agent/Evaluation-Benchmark/%5BNeurIPS%202026%5D%20AgenTracer-v2%20%E2%9C%85/) | NeurIPS 2026 | **Evaluation** - `Tracer-Flywheel` 确定性回滚合成 `8,396` 轨 + `RLOO` 训 `Qwen3-4B` 三阶段主动多跳归因；`>300K` 超 `GPT-5.2` `+17.0 pp`，同工具对照稳居第一，赋能下游最高 `+21.2%` 与 `MARTI` RL `+4.28%`（已通读） |
| *其余 26 篇* | — | 大厂上下文/环境与 Harness 基准（[CL-bench](./Agent/Evaluation-Benchmark/%5BArxiv%202602.03587%5D%20CL-bench/)、[EdgeBench](./Agent/Evaluation-Benchmark/%5BArxiv%202607.05155%5D%20EdgeBench/)、[HarnessOpt-Bench](./Agent/Evaluation-Benchmark/%5BArxiv%202608.06301%5D%20HarnessOpt-Bench/)、[HarnessDev](./Agent/Evaluation-Benchmark/%5BArxiv%202609.01437%5D%20HarnessDev/)、[LHTB-2.0](./Agent/Evaluation-Benchmark/%5BArxiv%202610.14146%5D%20LHTB-2.0/)）、金融/办公/规划/技能基准（ATLAS-Finance、BigFinanceBench、FrontierFinance、SkillsBench、GDPval、SWE-Lancer、TheAgentCompany、AgentIF、OdysseyBench、DeepPlanning、DeepSearchQA 等）与失败归因/审计（AgenTracer v1、ReplayRCA、Who&When/Pro、Aegis、AgentAuditor 等）全量列表见 [Agent/Evaluation-Benchmark/README.md](./Agent/Evaluation-Benchmark/README.md) |

#### 🧭 Domain Agent（科研 + 生物医学 + 金融与链上，8 篇）
垂直专业领域 Agent 系统；目录说明与分组见 [Agent/Domain-Agent/README.md](./Agent/Domain-Agent/README.md)。

| 论文 | 发表 | 领域与方法特点 |
|------|------|----------------|
| [InsightPro](./Agent/Domain-Agent/%5BArxiv%202611.40962%5D%20InsightPro%20%E2%9C%85/) | arXiv 2611.40962 | **自主科研**（已通读）- 离线将 256,227 篇十年 AI 论文压缩为 856 域 `insights`/`problems`（约 137× 压缩，1M 窗口容 ~8 域），38 域×5 模型领先 9 基线 |
| [Biomni](./Agent/Domain-Agent/%5BScience%202026%5D%20Biomni%20%E2%9C%85/) | Science 2026 | **生物医学**（已通读）- Stanford / Arc Institute：`E1`（150 工具/105 软件/59 库）+ `A1`（LLM 索引检索 + `[ ]` 清单 + `CodeAct`）；DbQA `74.4%` / SeqQA `81.9%` / HLE `17.3%`，含 `B2M` 克隆湿实验与附表 Prompt/口径核验 |
| [Agentic-J](./Agent/Domain-Agent/%5BArxiv%202606.02080%5D%20Agentic-J/) | arXiv 2606.02080 | **生物医学**（基础收录）- 面向 ImageJ/Fiji 的容器化多智能体助手 |
| [CopilotJ](./Agent/Domain-Agent/%5BNature%20Methods%202026%5D%20CopilotJ/) | Nature Methods 2026 | **生物医学**（基础收录）- 对话式多智能体生物图像分析系统 |
| [FinMem](./Agent/Domain-Agent/%5BarXiv%202311.13743%5D%20FinMem/) | arXiv 2311.13743 | **金融交易**（基础收录）- 分层记忆与角色设计的 LLM 交易 Agent |
| [FinAgent](./Agent/Domain-Agent/%5BarXiv%202402.18485%5D%20FinAgent/) | arXiv 2402.18485 | **金融交易**（基础收录）- 多模态、工具增强的金融交易 Agent，双层反思 + 多样化记忆检索 |
| [Eliza](./Agent/Domain-Agent/%5BarXiv%202501.06781%5D%20Eliza%20%E2%9C%85/) | arXiv 2501.06781 | **金融/Web3**（已批读）- Web3 友好的 AI Agent 操作系统 |
| [Web3Agent](./Agent/Domain-Agent/%5BACM%20TWEB%202026%5D%20Web3Agent%20%E2%9C%85/) | ACM TWEB 2026 | **金融/Web3**（已批读）- LLM Agent 端到端链上操作，六模块流水线 + 领域专用 RAG，94.1% Query SR / 80.3% Op SR |

#### 🌍 Economic World Model（经济世界模型与多智能体仿真，21 篇）
面向社会/人群、宏观政策、金融市场微观结构与制度共演化的多智能体经济世界模型；路线图与 L1–L6 能力阶梯见 [Agent/Economic-World-Model/README.md](./Agent/Economic-World-Model/README.md)，57 篇全景时间线见 [TIMELINE.md](./Agent/Economic-World-Model/TIMELINE.md)。

| 论文 | 发表 / ID | 脉络与核心特点 |
|------|-----------|----------------|
| ⭐ [Generative Agents](./Agent/Economic-World-Model/%5BUIST%202023%5D%20Generative-Agents/) | UIST 2023 (`2304.03442`) | 社会仿真（L3 起点）：Smallville 25 人 AI 小镇，记忆流—反思—规划奠基作（仅收录） |
| ⭐ [Concordia](./Agent/Economic-World-Model/%5BArxiv%202312.03664%5D%20Concordia/) | arXiv 2312.03664 | 社会仿真（DeepMind）：通用 GABM 开源库，首创 Game Master 仲裁物理/社会/数字规则（仅收录） |
| ⭐ [Generative-Agent-1000](./Agent/Economic-World-Model/%5BArxiv%202411.10109%5D%20Generative-Agent-1000/) | arXiv 2411.10109 | 社会仿真校准（Simile 前身）：1,052 真人深访降 GSS 失真 53.5%，**但未消经济博弈超理性**（仅收录） |
| ⭐ [OASIS](./Agent/Economic-World-Model/%5BArxiv%202411.11581%5D%20OASIS/) | arXiv 2411.11581 | 社会仿真（CAMEL-AI / Shanghai AI Lab）：百万级开源社交网络仿真器，复现极化与羊群效应（仅收录） |
| ⭐ [AgentSociety](./Agent/Economic-World-Model/%5BArxiv%202502.08691%5D%20AgentSociety/) | arXiv 2502.08691 | 社会仿真（清华）：万级主体 × 500 万交互城市社会实验平台，覆盖 UBI 与灾害冲击（仅收录） |
| ⭐ [MatrAIx](./Agent/Economic-World-Model/%5BArxiv%202608.04205%5D%20MatrAIx%20%E2%9C%85/) | arXiv 2608.04205 | 人口底座（Harvard / MIT / Stanford / Berkeley，收录 + 通读）：83 亿（开源 100 万）× 1,290 维 Persona 库，坦承跨模型结论剧烈漂移（极差 71.3 pp）且个体一致率 $\kappa \approx 0$ |
| ⭐ [AI Economist](./Agent/Economic-World-Model/%5BScience%20Advances%202022%5D%20AI-Economist/) | Science Advances 2022 (`2108.02755`) | 宏观政策（L5 奠基）：双层深度 MARL 税制演化，面对避税套利仍优于 Saez 理论解（仅收录） |
| ⭐ [Homo Silicus](./Agent/Economic-World-Model/%5BArxiv%202301.07543%5D%20Homo-Silicus/) | arXiv 2301.07543 | 宏观政策（MIT / NBER）：将 LLM 作为“硅基经济人”低成本复刻行为经济学实验（仅收录） |
| ⭐ [EconAgent](./Agent/Economic-World-Model/%5BACL%202024%5D%20EconAgent/) | ACL 2024 (`2310.10436`) | 宏观政策（清华）：LLM 感知与记忆驱动劳动消费决策，涌现菲利普斯曲线等宏观规律（仅收录） |
| ⭐ [EconGym](./Agent/Economic-World-Model/%5BArxiv%202506.12110%5D%20EconGym/) | arXiv 2506.12110 | 宏观政策（中科院自动化所 / 北大 / NTU）：11 角色 × 25+ 经济任务 × 万级主体测试床（仅收录） |
| ⭐ [LLM Economist](./Agent/Economic-World-Model/%5BArxiv%202507.15815%5D%20LLM-Economist/) | arXiv 2507.15815 | 宏观政策（Princeton，L5）：人口普查采样工人 + 上下文 RL 规划者演化分段税率（仅收录） |
| ⭐ [ABIDES](./Agent/Economic-World-Model/%5BArxiv%201904.12066%5D%20ABIDES/) | arXiv 1904.12066 | 金融市场（Georgia Tech / J.P. Morgan，L1/L2）：仿纳斯达克 ITCH/OUCH 的高保真 LOB 市场仿真器（仅收录） |
| [StockAgent](./Agent/Economic-World-Model/%5BACM%20TIST%202026%5D%20StockAgent/) | ACM TIST 2026 (`2407.18957`) | 金融市场：去泄漏受控多智能体股市，隔离测试利率、财报与新闻对交易的影响（仅收录） |
| ⭐ [TwinMarket](./Agent/Economic-World-Model/%5BArxiv%202502.01506%5D%20TwinMarket/) | arXiv 2502.01506 | 金融市场（港中深）：行为金融偏差与情绪传播耦合模拟股市，涌现泡沫与踩踏（仅收录） |
| ⭐ [LLM-Not-Human-Traders](./Agent/Economic-World-Model/%5BArxiv%202502.15800%5D%20LLM-Not-Human-Traders/) | arXiv 2502.15800 | 金融市场祛魅（Caltech / Camerer）：实验金融证实 LLM 过度教科书理性、方差低、难生泡沫（仅收录） |
| [FinEvo](./Agent/Economic-World-Model/%5BArxiv%202602.00948%5D%20FinEvo/) | arXiv 2602.00948 | 金融市场（L3/L4）：规则/DL/RL/LLM 生态市场博弈，取代静态孤立回测揭示策略崩溃与结盟（仅收录） |
| ⭐ [Agentic-Economies-Blueprint](./Agent/Economic-World-Model/%5BArxiv%202608.06020%5D%20Agentic-Economies-Blueprint/) | arXiv 2608.06020 | **EWM 总纲**（港中深 / NTU / Cornell）：737 篇实证综述、L1–L6 能力阶梯与四层运行时蓝图（仅收录） |
| ⭐ [WonderEcon](./Agent/Economic-World-Model/%5BEMNLP%202026%5D%20WonderEcon/) | EMNLP 2026 Best Demo | EWM 前沿（L6 交互）：五大市场宏观闭环 + 四步报价链 + 浏览器人类接管反事实系统（仅收录） |
| ⭐ [S2-MAS](./Agent/Economic-World-Model/%5BArxiv%202610.27746%5D%20S2-MAS/) | arXiv 2610.27746 | EWM 规模化（L4）：5 亿家庭画像 + 显式账本 + 专训小模型策略，14 GPU 4 小时跑 2.88 亿账本态（仅收录） |
| ⭐ [JaxMARL-BC](./Agent/Economic-World-Model/%5BArxiv%202610.28907%5D%20JaxMARL-BC/) | arXiv 2610.28907 | EWM 加速底座（L2/L4）：JAX 提速 75×–724× 秒级跑 20 万 MARL 家庭并校验 DSGE 极限（仅收录） |
| ⭐ [Economic-World-Model](./Agent/Economic-World-Model/%5BArxiv%202611.32663%5D%20Economic-World-Model/) | arXiv 2611.32663 | EWM 同名新作（L5/L6）：微数据学家庭策略 + 宏观校准结构转移，消费分布重合 94.9%（仅收录） |

---

### 🦾 Robotic（长期主线）
所有具身 VLA、物理世界模型与实时动作分块推理加速论文收在 [`Robotic/`](./Robotic/) 下；主线总览见 [Robotic/README.md](./Robotic/README.md)。

#### 🌐 VLA & World Model（19 篇）
视觉-语言-动作模型、具身物理世界模型与 RL 训练系统

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| [RoboBrain](./Robotic/VLA-WM/%5BCVPR%202025%5D%20RoboBrain%20%E2%9C%85/) | CVPR 2025 | LLaVA + A-LoRA/T-LoRA，ShareRobot 数据集 |
| [RoboBrain 2.0](./Robotic/VLA-WM/%5BArxiv%202507.02029%5D%20RoboBrain-2.0%20%E2%9C%85/) | arXiv 2507.02029 | Qwen2.5-VL base，统一空间 + 时间推理 |
| [RoboBrain 2.5](./Robotic/VLA-WM/%5BArxiv%202601.14352%5D%20RoboBrain-2.5%20%E2%9C%85/) | arXiv 2601.14352 | 精确 3D 空间推理 + 密集时间价值估计 |
| [π0](./Robotic/VLA-WM/%5BCoRL%202025%5D%20pi0%20%E2%9C%85/) | CoRL 2025 | Flow matching policy |
| [π0.5](./Robotic/VLA-WM/%5BCoRL%202025%5D%20pi0.5%20%E2%9C%85/) | CoRL 2025 Oral | VLM-based robot policy |
| [π0.6-RECAP](./Robotic/VLA-WM/%5BICLR%202026%5D%20Pi0.6-RECAP%20%E2%9C%85/) | ICLR 2026 | CoT reasoning robot policy |
| ⭐ [π0.6-MEM](./Robotic/VLA-WM/%5BPI%202026%5D%20MEM%20%E2%9C%85/) | PI 2026-03 | **多尺度具身记忆** - 短时视频记忆（ViT 空时注意力）+ 长时语言记忆，支持 15 分钟长任务，in-context 自适应 |
| [Cosmos Policy](./Robotic/VLA-WM/%5BArxiv%202601.16163%5D%20Cosmos-Policy%20%E2%9C%85/) | arXiv 2601.16163 | **Video Model → Policy**，Latent Frame Injection，零架构修改，LIBERO 98.5% / RoboCasa 67.1% / ALOHA 93.6% SOTA |
| [Ctrl-World](./Robotic/VLA-WM/%5BICLR%202026%5D%20Ctrl-World%20%E2%9C%85/) | ICLR 2026 (`2510.10125`) | Stanford / 清华，面向机器人操作的可控生成式世界模型 |
| [VLAW](./Robotic/VLA-WM/%5BarXiv%202602.12063%5D%20Iterative%20Co-Improvement%20of%20VLA%20Policy%20and%20World%20Model%20%E2%9C%85/) | arXiv 2602.12063 | 迭代修正世界模型过度乐观偏差 + 合成数据提升 VLA，DROID 5 任务 +39.2%（另见 [VLAW 精读副本](./Robotic/VLA-WM/%5BarXiv%202026%5D%20VLAW%20%E2%9C%85/)） |
| [WoVR](./Robotic/VLA-WM/%5BarXiv%202602.13977%5D%20WoVR%20World%20Models%20as%20Reliable%20Simulators%20for%20VLA%20RL%20%E2%9C%85/) | arXiv 2602.13977 | Hallucination-aware RL 框架：KIR + PACE + Wan 5B World Model，LIBERO +29.3pp，真实机器人 +30pp |
| ⭐ [Robo-Dopamine](./Robotic/VLA-WM/%5BCVPR%202026%5D%20Robo-Dopamine%20%E2%9C%85/) | CVPR 2026 | **通用过程奖励模型 GRM** - hop-based 相对进度 + 多视角融合 + PBRS policy-invariant shaping，150 rollouts → 95% SR |
| [RLinf](./Robotic/VLA-WM/%5BarXiv%202509.15965%5D%20RLinf%20%E2%9C%85/) | arXiv 2509.15965 | **RL 训练系统** - M2Flow 宏微流变换，弹性流水线 + 上下文切换 + 自动调度，Embodied RL 2.43× 加速 |
| ⭐ [Motus](./Robotic/VLA-WM/%5BArxiv%202512.13030%5D%20Motus%20%E2%9C%85/) | arXiv 2512.13030 | **统一 Latent Action World Model** - MoT（Wan5B+Qwen3-VL-2B+Action）三专家共享注意力，光流 latent action 跨本体 |
| [Action-Sketcher](./Robotic/VLA-WM/%5BArxiv%202601.01618%5D%20Action-Sketcher%20%E2%9C%85/) | arXiv 2601.01618 | 北大 / BAAI，以视觉草图（Visual Sketches）衔接长程操作推理与动作执行 |
| [LaST0](./Robotic/VLA-WM/%5BarXiv%202601.05248%5D%20LaST0%20%E2%9C%85/) | ICML 2026 (`2601.05248`) | 北大 / CUHK，面向机器人 VLA 的隐空间时空思维链（Latent Spatio-Temporal CoT） |
| [Fast-WAM](./Robotic/VLA-WM/%5BArxiv%202603.16666%5D%20Fast-WAM%20%E2%9C%85/) | arXiv 2603.16666 | 清华 IIIS / 星海图，审视 World Action Models 推理时是否必须显式想象未来视频 |
| [LeWorldModel](./Robotic/VLA-WM/%5BArxiv%202603.19312%5D%20LeWorldModel%20%E2%9C%85/) | arXiv 2603.19312 | Mila / NYU（Yann LeCun 等），从像素稳定端到端训练的 JEPA 世界模型 |

#### ⚡ VLA Real-Time Chunking（4 篇）
VLA 实时推理加速 - Action Chunking 的异步执行与校正

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| [RTC](./Robotic/VLA-RTC/%5BNeurIPS%202025%5D%20RTC%20%E2%9C%85/) | NeurIPS 2025 | **Real-Time Chunking** - 推理时 inpainting 异步执行，无需重训练，高动态任务 |
| [Training-time RTC](./Robotic/VLA-RTC/%5BArxiv%202512.05964%5D%20Training-time%20RTC/) | arXiv 2512.05964 | 训练时模拟延迟 + action prefix conditioning，RTC 的 drop-in 替代，更低开销 |
| [VLASH](./Robotic/VLA-RTC/%5BArxiv%202512.01031%5D%20VLASH%20%E2%9C%85/) | arXiv 2512.01031 | MIT Han Lab，Future-State-Aware 异步推理，2.03× 加速 / 17.4× 反应延迟降低 |
| [A2C2](./Robotic/VLA-RTC/%5BArxiv%202509.23224%5D%20A2C2%20Leave-No-Observation-Behind%20%E2%9C%85/) | arXiv 2509.23224 | 轻量校正头，per-step correction，+23% over RTC on Kinetix，plug-in |

---

### 📊 MLLM Token Compression
多模态大模型视觉 Token 压缩方法

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| ⭐ [Survey](./MLLM-Token-Compression/%5BArxiv%202507.20198%5D%20Survey-Token-Compression%20%E2%9C%85/) | arXiv 2507.20198 | **综述** - 50+ 方法全景，4 位置 × 5 决策维度分类 |
| [Survey (TechRxiv)](./MLLM-Token-Compression/%5BTechRxiv%202025%5D%20Survey-Token-Compression%20%E2%9C%85/) | TechRxiv 2025 | **综述** - Token 压缩全景综述 |
| [FastV](./MLLM-Token-Compression/%5BECCV%202024%5D%20FastV%20%E2%9C%85/) | ECCV 2024 | 第 2 层后固定剪枝，简单高效 |
| [SparseVLM](./MLLM-Token-Compression/%5BICML%202025%5D%20SparseVLM%20%E2%9C%85/) | ICML 2025 | 文本引导 + Token 回收 |
| [PyramidDrop](./MLLM-Token-Compression/%5BCVPR%202025%5D%20PyramidDrop%20%E2%9C%85/) | CVPR 2025 | 金字塔式渐进剪枝 |
| [SwiftVLM](./MLLM-Token-Compression/%5BArxiv%202602.03134%5D%20SwiftVLM%20%E2%9C%85/) | arXiv 2602.03134 | Bypass 范式 + DP 选层 |
| [IDPruner](./MLLM-Token-Compression/%5BArxiv%202602.13315%5D%20IDPruner%20%E2%9C%85/) | arXiv 2602.13315 | Tencent AngelSlim，调和重要性与多样性的多模态视觉 Token 剪枝 |
| [DivPrune](./MLLM-Token-Compression/%5BCVPR%202025%5D%20DivPrune%20%E2%9C%85/) | CVPR 2025 | MMDP 最大化 token 多样性 |
| [VisionZip](./MLLM-Token-Compression/%5BCVPR%202025%5D%20VisionZip%20%E2%9C%85/) | CVPR 2025 | Text-agnostic，[CLS] attention + similarity merging |
| [CDPruner](./MLLM-Token-Compression/%5BNeurIPS%202025%5D%20CDPruner%20%E2%9C%85/) | NeurIPS 2025 | DPP 条件多样性剪枝 |
| [SCOPE](./MLLM-Token-Compression/%5BNeurIPS%202025%5D%20SCOPE%20%E2%9C%85/) | NeurIPS 2025 | Saliency + Coverage 联合优化 |
| [VScan](./MLLM-Token-Compression/%5BTMLR%202026%5D%20VScan%20%E2%9C%85/) | TMLR 2026 | 两阶段 Global+Local Scan + Middle Layer Pruning |
| [VisionTrim](./MLLM-Token-Compression/%5BICLR%202026%5D%20VisionTrim%20%E2%9C%85/) | ICLR 2026 | Training-free，DVTS (global-local 选) + TGVC (text-guided 补)，两阶段统一压缩 |
| [HoloV](./MLLM-Token-Compression/%5BNeurIPS%202025%5D%20HoloV%20%E2%9C%85/) | NeurIPS 2025 | Crop-wise 自适应分配 + Diversity Variance，88.9% 剪枝保留 95.8% 性能 |

📖 [方法对比总结](./MLLM-Token-Compression/methods-list.md)

---

## 目录结构

```
paper-reading/
├── Agent/                           # 主线 1：Agent 与大厂底层模型架构（7 个子方向）
│   ├── README.md                    # Agent 主线地图：子方向怎么分、新论文放哪
│   ├── Foundation-Models/           # 大厂旗舰模型架构与技术报告（Kimi / DeepSeek / Qwen 等）
│   ├── RSI/                         # 递归自我改进（RSI）全谱系：综述/代码演化/自指/Harness×权重共演化
│   ├── Harness/                     # 静态/运行时框架、上下文工程、组件解剖与防静默错误校验
│   ├── Memory/                      # 外置记忆 + 参数化记忆/TTT + 隐式记忆（三合一）
│   ├── Evaluation-Benchmark/        # Agent 任务基准（Benchmark）与评测/归因审计（Evaluation）
│   ├── Domain-Agent/                # 垂直领域 Agent（科研 / 生物医学 / 金融与链上）
│   └── Economic-World-Model/        # 经济世界模型与多智能体社会/宏观/市场仿真
│
├── Robotic/                         # 主线 2：具身智能与机器人控制（2 个子方向）
│   ├── README.md                    # Robotic 主线地图
│   ├── VLA-WM/                      # VLA 策略 + 物理世界模型 + 具身 RL 系统
│   └── VLA-RTC/                     # VLA 实时动作分块异步推理加速
│
├── MLLM-Token-Compression/          # 多模态大模型视觉 Token 压缩
│
├── zotero/                          # 和 Zotero 的分工、插件清单、目录↔条目对照
├── zotero-export/                   # Zotero 笔记和批注的 Markdown 镜像（zot.py export 生成，不手改）
├── docs/batch-reading-format.md     # 批读格式与 MinerU 解析参考
├── scripts/                         # check_repository.py、mark_paper.py、repo_status.py、verify_bibtex.sh
├── AGENTS.md                        # agent 在本仓库的工作约定（CLAUDE.md 导入它）
├── LESSONS.md                       # 读论文学到的做法，待回流到 agent-skills
├── FIGURES.md                       # 读到的好图，figure-skills 参考图库候选
└── README.md                        # 本文件
```

每个课题有多少篇、读到多深，不写在这里（手写的数字会过期），跑 `python3 scripts/repo_status.py` 现查。

---

## 论文文件夹结构

每篇论文包含：
```
[会议 年份] 论文名 ✅/   # 完成精读（sections/ 逐节批读，或新版全文大纲+原文图表/红框精讲）加 ✅；重点加 ⭐（→ ✅⭐）
├── README.md           # 论文概览 + Section 导航
├── sections/           # 批读笔记（原文 + 内嵌批注）
│   ├── 00-abstract.md
│   ├── 01-introduction.md
│   └── ...
├── full.md             # MinerU 解析的完整内容
├── images/             # 论文图片（MinerU 提取）
├── images/annotated/   # 原图副本上的编号红框标注图（有才建）
├── content_list.json   # 结构化内容
└── （PDF、layout.json、result.zip 不进仓库，在 Zotero / Dropbox `Zotero-PDF/<课题>/`）
```

---

## 命名规范

文件夹命名: `[会议 年份] 论文名`
- 例: `[CVPR 2025] Chapter-Llama`
- 例: `[NeurIPS 2025] CDPruner ✅`
- 例: `[Arxiv 2507.20198] Survey-Token-Compression ✅`

状态与重要度后缀（放目录末尾，使用纯单码点字符）：
- ` ✅`（`U+2705`）：已完成精读的论文目录（覆盖 `sections/` 逐节批读，以及新版全文大纲 + 原文图表/红框精讲；仅收录卡片不加）
- ` ⭐`（`U+2B50`）：Eason 指定的重点代表作；同时具备两者时固定为 ` ✅⭐`（统一通过 `scripts/mark_paper.py` 增删并自动更新全仓相对链接）

## 仓库维护

提交前运行本地结构检查，验证 Markdown 本地链接、论文目录 README 和大文件：

```bash
python3 scripts/check_repository.py
```

批量同步已精读后缀 `✅`，或为指定论文增删 `✅` / `⭐`（自动 `git mv` 并同步相对链接）：

```bash
python3 scripts/mark_paper.py "<课题>/<论文目录>" --star
python3 scripts/mark_paper.py --sync-read
```

验证单篇论文的 BibTeX 元数据：

```bash
scripts/verify_bibtex.sh "Agent/Memory/[ICLR 2026] MemGen ✅"
```

不传目录时会检查仓库内所有包含 `README.md` 的目录。可通过
`REQUEST_DELAY=2` 调整 Semantic Scholar API 请求间隔。

---

## 相关资源

- 📖 [葵花宝典](https://github.com/EasonAI-5589/openclaw-baodian) - OpenClaw 配置文档

---

## 📋 待读清单

### Video Generation / World Model 基座

| 论文 | arXiv | 日期 | 关键词 | 课题 |
|------|-------|------|--------|------|
| **Wan** | [2503.20314](https://arxiv.org/abs/2503.20314) | 2025-03 | 阿里通义，1.3B/14B DiT 视频基座，开源 SOTA | Robotic/VLA-WM |
| **VACE** | [2503.07598](https://arxiv.org/abs/2503.07598) | 2025-03 | All-in-One 视频创作与编辑，Video Condition Unit | Robotic/VLA-WM |
| **Wan-S2V** | [2508.18621](https://arxiv.org/abs/2508.18621) | 2025-08 | 音频驱动电影级视频生成 (Wan2.2) | Robotic/VLA-WM |
| **Wan-Move** | [2512.08765](https://arxiv.org/abs/2512.08765) | 2025-12 | 运动可控，Latent Trajectory Guidance | Robotic/VLA-WM |
| **Open-Sora** | [2412.20404](https://arxiv.org/abs/2412.20404) | 2024-12 | HPC-AI Tech，STDiT 架构，15s/720p 开源 | Robotic/VLA-WM |
| **Open-Sora 2.0** | [2503.09642](https://arxiv.org/abs/2503.09642) | 2025-03 | $200k 训练成本，对标 HunyuanVideo / Runway Gen-3 | Robotic/VLA-WM |
| **Open-Sora Plan** | [2412.00131](https://arxiv.org/abs/2412.00131) | 2024-11 | 北大，Wavelet-Flow VAE + Skiparse Denoiser | Robotic/VLA-WM |
| **LDA-1B** | [2602.12215](https://arxiv.org/abs/2602.12215) | 2026-02 | 北大 EPIC，DINO latent space 建模 dynamics+action，3万小时异构数据，跨本体 scale up | Robotic/VLA-WM |
| **Interactive World Sim** | [2603.08546](https://arxiv.org/abs/2603.08546) | 2026-03 | Columbia+TRI，action-conditioned video WM，10min@15FPS 单卡4090，policy训练+评估 | Robotic/VLA-WM |
| **ConRFT** | [2502.05450](https://arxiv.org/abs/2502.05450) | 2025-02 | VLA 一致性策略强化微调，8个真实任务 96.3% SR，比 SFT +144% | Robotic/VLA-WM |
| **OpenVLA-OFT** | [2502.19645](https://arxiv.org/abs/2502.19645) | 2025-02 | VLA 微调最佳实践（并行解码+action chunking+L1），LIBERO 76.5%→97.1%，26x 加速 | Robotic/VLA-WM |

### VLA 新方向

| 论文 | arXiv | 日期 | 关键词 | 课题 |
|------|-------|------|--------|------|
| **BagelVLA** | [2602.09849](https://arxiv.org/abs/2602.09849) | 2026-02 | Interleaved VL-Action Generation，Residual Flow Guidance，长程操作 | Robotic/VLA-WM |
| **DreamZero** | [2602.15922](https://arxiv.org/abs/2602.15922) | 2026-02 | NVIDIA，14B World Action Model，Video Diffusion → Policy，零样本泛化 39.5%，7Hz 实时 | Robotic/VLA-WM |
| **GigaBrain-0.5M\*** | 待确认 | 2026-02 | RAMP（World Model-conditioned RL），Laundry/Box/Espresso +30%，自进化闭环 | Robotic/VLA-WM |

---

*更新: 2026-12-04 | 篇数以各课题目录和 [zotero/INDEX.md](./zotero/INDEX.md) 为准*
