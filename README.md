![Paper Reading Banner](./banner.png)

# Paper Reading 📚

Eason 的文献阅读仓库，按课题组织。每篇论文都有「批读格式」阅读笔记：原文完整保留 + 内嵌批注。

> **2026-11-29 起在 Zotero 里读论文。** 条目、PDF、高亮和短笔记都在 Zotero 个人库（按课题分 collection，PDF 放 Dropbox `Zotero-PDF/`），agent 通过 Zotero 本地 API 维护。本仓库保存逐节批读笔记，并由 Zotero 导出镜像到 [`zotero-export/`](./zotero-export/)；仓库目录和 Zotero 条目的对照见 [`zotero/INDEX.md`](./zotero/INDEX.md)，分工和每台机器的设置见 [`zotero/README.md`](./zotero/README.md)。仓库里不再放 PDF。

## 为什么有这个仓库

要读的论文很多，难的不是读，而是读完留不下来：读过的找不到，理解了的没归档，归档了的做项目时用不上。这个仓库把「读 → 理解 → 归档 → 用得上」交给 agent 跑成一条流水线，每篇论文读完都留下能检索的东西。

| 环节 | 怎么做 | 留下什么 |
|---|---|---|
| 快速拆解 | 丢一个 arXiv 号，agent 用 `paper-reading` 技能解析全文、讲清楚，需要时逐节批读 | 全文 `full.md`、逐节批读 `sections/`、红框图解 |
| 自动归类 | 按课题放进对应目录和 Zotero collection，首页索引同步更新 | 课题目录、索引表 |
| 标出用处 | 每篇卡片写明哪个模块或做法对我们哪个方向的哪件事有用 | 卡片里的「对我们的用处」 |
| 经验回流 | 读出来的读法、写法、画图做法记账，攒够了改进技能 | [LESSONS.md](./LESSONS.md)、[FIGURES.md](./FIGURES.md) |

三个定位：

1. **Agent 是长期主线。** 凡是和 Agent 相关的论文（记忆、上下文与 Harness、工具使用、技能进化、多智能体、评测）都收进来归类；世界模型、VLA、金融与交易、多模态压缩等方向各有自己的课题目录。
2. **一个课题读到啃透为止。** 同一课题的论文在同一个会话里接着读，上下文一直攒着，不读一篇收一篇。
3. **这是后续工作的语料库。** 全文、批读和图解都按固定结构留痕，写论文、做实验、让 agent 检索时直接拿来用。

想知道仓库现在读到什么程度，跑 `python3 scripts/repo_status.py`：每个课题的篇数、批读深度、索引漏列和检查警告都是现查的。

## 怎么用这个仓库

- **放论文**：把 arXiv 号、DOI 或 PDF 丢给 agent，说清要「收录」还是「批读」。agent 先在 Zotero 建条目，再把笔记写进对应课题目录，读完自动提交并推到 `main`。
- **读图**：架构图、方法图在原图副本上打编号红框逐框讲；读到画得好的图记进 [FIGURES.md](./FIGURES.md)，作为画图参考图库的候选。
- **经验回流**：每篇读完把学到的读法、写法、画图做法记进 [LESSONS.md](./LESSONS.md)，攒够了给技能库 [agent-skills](https://github.com/EasonAI-5589/agent-skills) 开 PR。技能都在技能库，本仓库不放技能。
- **关注追踪**：按 Agent / Infra / Model 分域的重点学者与实验室清单见 [WATCHLIST.md](./WATCHLIST.md)（与小红书 `xiaohongshu` 检索词表同步）。
- agent 的完整约定见 [AGENTS.md](./AGENTS.md)，批读格式见 [docs/batch-reading-format.md](./docs/batch-reading-format.md)。

---

## 课题列表

### 🤖 Agent（长期主线）
所有和 Agent 相关的论文都收在 [`Agent/`](./Agent/) 下，按子方向分目录；子方向怎么分、新论文放哪见 [Agent/README.md](./Agent/README.md)

#### 🧠 Memory
Agent 记忆机制

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| [Survey: Memory in the Age of AI Agents](./Agent/Memory/%5BArxiv%202512.13564%5D%20Memory%20in%20the%20Age%20of%20AI%20Agents/) | arXiv 2512.13564 | **综述** - Forms×Functions×Dynamics 三维分类框架, 400+文献 |
| [Coconut](./Agent/Memory/%5BICLR%202025%5D%20Coconut/) | ICLR 2025 | Chain of Continuous Thought，hidden state 直接反馈做 latent reasoning，涌现 BFS，MemGen 理论基础 |
| [MA-LMM](./Agent/Memory/%5BCVPR%202024%5D%20MA-LMM/) | CVPR 2024 | Dual memory bank (visual+query) + MBC 压缩，在线逐帧处理，plug-and-play，LVU/Breakfast/COIN SOTA |
| [G-Memory](./Agent/Memory/%5BNeurIPS%202025%5D%20G-Memory/) | NeurIPS 2025 Spotlight | 三层图记忆 (Query→Insight→Interaction)，双向遍历+agentic update，LatentMem 的前作 |
| [VisMem](./Agent/Memory/%5BArxiv%202511.11007%5D%20VisMem/) | arXiv 2511.11007 | 短期(视觉)+长期(语义) latent vision memory，特殊 token 按需调用，两阶段 GRPO，+11% |
| [Mirage](./Agent/Memory/%5BArxiv%202506.17218%5D%20Mirage/) | arXiv 2506.17218 | Machine Mental Imagery，hidden state 重铸为 latent visual token，两阶段 SFT+RL，VisMem 的 latent baseline |
| [MemEvolve](./Agent/Memory/%5BArxiv%202512.18746%5D%20MemEvolve/) | ICML 2026 | EvolveLab 四组件统一记忆库（12 套系统）+ 双层元进化（Diagnose-and-Design），Flash-Searcher 最高 +17.06 pp，跨任务/模型/框架迁移（完整批读） |
| [AgeMem](./Agent/Memory/%5BArxiv%202601.01885%5D%20AgeMem/) | arXiv 2601.01885 | 统一 LTM+STM 为 tool action，三阶段渐进 RL + step-wise GRPO，5 benchmark SOTA |
| [Mem-T](./Agent/Memory/%5BArxiv%202601.23014%5D%20Mem-T/) | arXiv 2601.23014 | 层次化记忆数据库 + 密集化奖励训练 Memory Agent |
| [MemSkill](./Agent/Memory/%5BArxiv%202602.02474%5D%20MemSkill/) | arXiv 2602.02474 | Memory 操作→可学习可进化 skill，Controller(RL)+Executor+Designer 闭环，4 benchmark SOTA |
| [LatentMem](./Agent/Memory/%5BArxiv%202602.03036%5D%20LatentMem/) | arXiv 2602.03036 | 可学习多智能体 latent memory，Memory Composer + LMPO，角色感知+token高效，6 benchmark × 4 MAS SOTA |
| [MemGen](./Agent/Memory/%5BICLR%202026%5D%20MemGen/) | ICLR 2026 | 生成式隐式记忆，推理-记忆交织，超 ExpeL/AWM 38% |

#### 🧠 Parametric Memory
参数化记忆机制 - 将知识/经验编码到模型参数中

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| [MemoryLLM](./Agent/Parametric-Memory/%5BICML%202024%5D%20MemoryLLM/) | ICML 2024 | Transformer 隐空间 memory pool (1B params), self-update 无需反向传播, 百万次更新无退化 |
| [M+](./Agent/Parametric-Memory/%5BICML%202025%5D%20M-Plus/) | ICML 2025 | MemoryLLM + CPU 端 Long-Term Memory + co-trained retriever, 知识保留 20k→160k+ |
| [Titans](./Agent/Parametric-Memory/%5BArxiv%202501.00663%5D%20Titans/) | arXiv 2501.00663 | Neural long-term memory (surprise metric + momentum + weight decay), MAC/MAG/MAL 三变体, 2M+ context |
| [Nested Learning](./Agent/Parametric-Memory/%5BNeurIPS%202025%5D%20Nested-Learning/) | NeurIPS 2025 | 嵌套优化范式, 优化器=联想记忆, Continuum Memory System + Hope 架构 |
| [ParamMem](./Agent/Parametric-Memory/%5BArxiv%202602.23320%5D%20ParamMem/) | arXiv 2602.23320 | 参数化 reflection 记忆, LoRA 编码跨样本反思模式, ~500 样本即有效 |
| [In-Place TTT](./Agent/Parametric-Memory/%5BICLR%202026%5D%20In-Place%20TTT/) | ICLR 2026 | MLP $W_{down}$ 复用为 fast weights, NTP 对齐目标 + chunk-wise 更新, drop-in 增强 LLM 长上下文能力 |
| ⭐ [LaCT (TTT Done Right)](./Agent/Parametric-Memory/%5BArxiv%202505.23884%5D%20TTT-Done-Right/) | arXiv 2505.23884 | **Large Chunk TTT** - chunk size 2K~1M, GPU 利用率 <5%→70%, fast weight 占模型 40%, SwiGLU+Muon, 三模态 (NVS/LM/Video) |
| [TTT-E2E](./Agent/Parametric-Memory/%5BArxiv%202512.23675%5D%20E2E-TTT-LongContext/) | arXiv 2512.23675 | 标准 SWA Transformer + inner-loop NTP TTT + outer-loop meta-learning，**双 E2E**，3B/164B scaling 比肩 full attention，128K prefill 2.7× 加速 |

#### 🌀 Latent Memory
Latent 空间的隐式记忆/推理机制

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| [DMLR](./Agent/Latent-Memory/%5BArxiv%202512.12623%5D%20DMLR/) | arXiv 2512.12623 | **Test-time + Training-free** 多模态 latent 推理。L=4 可优化 latent think tokens，confidence-guided REINFORCE 更新 + Dynamic Visual Injection（reward-gated best patch 累积），6 backbone × 7 benchmark 95%+ 最优，VLAA-Thinking 在 MathVista +6.81% |

#### 🛠 Harness
上下文工程与 Agent 运行框架；目录说明见 [Agent/Harness/README.md](./Agent/Harness/README.md)

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| [RADAR](./Agent/Harness/%5BArxiv%202609.32528%5D%20RADAR/) | arXiv 2609.32528 | Independent / Purdue（已通读）：揭露 `DS-STAR` 580 条零分中 `69.8%` 为“代码跑通却交错”的静默错误；以证据保真探索 + 类型化算子运行时校验使总静默错误降 `-28.6%`（转换错降 `-70.2%`），但 `Scope/selection` 仍占残余 `55.7%` |
| [Letting Models Manage Their Own Context](./Agent/Harness/%5BArxiv%202611.34147%5D%20Letting%20Models%20Manage%20Their%20Own%20Context/) | arXiv 2611.34147 | NVIDIA 实证报告（收录 + 通读）：同一框架 NOOA 里对比「框架管」和「模型自己管」上下文压缩，GPT-6.1 Sol 在 32K 预算下 21%→56%，但 Opus 5.5 几乎不用 API、紧预算下反而更低；后缀 KV 复用每次请求再省 4–15% prefill |

#### 🧬 Skill Evolution
技能库演化、Agent/Harness 递归自改进（RSI）与 LLM 驱动代码/算法演化；路线图见 [Agent/Skill-Evolution/README.md](./Agent/Skill-Evolution/README.md)（已建 31 篇重点卡片），222 篇全景时间线（含 ⭐ 38 篇顶级机构与大佬精选，更新至 2026-12-02）见 [TIMELINE.md](./Agent/Skill-Evolution/TIMELINE.md)

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| [FunSearch](./Agent/Skill-Evolution/%5BNature%202024%5D%20FunSearch/) | Nature 2024 | 奠基作：LLM + 沙盒自动评估器 + 岛屿种群，在函数空间搜索发现数学与装箱新算法（仅收录） |
| [AlphaEvolve](./Agent/Skill-Evolution/%5BArxiv%202506.13131%5D%20AlphaEvolve/) | arXiv 2506.13131 | DeepMind 工业级代码演化（收录 + 通读）：整文件 `SEARCH/REPLACE` diff 变异 + Gemini 2.0 Flash/Pro 混编 + 级联异步评估 + MAP-Elites/岛屿程序库；54 个矩阵乘目标刷新 14 项 SOTA（含 56 年来首次打破 Strassen 的 $4\times 4$ 复数 48 乘），50+ 数学题约 20% 破 SOTA，并落地 Borg 调度（+0.7%）、Gemini Pallas 核（+23% / 整训 -1%）、FlashAttention XLA IR（+32%）与 TPU Verilog RTL |
| [ShinkaEvolve](./Agent/Skill-Evolution/%5BICLR%202026%5D%20ShinkaEvolve/) | ICLR 2026 | Sakana AI 高样本效率开源演化框架：新颖度拒绝采样 + 岛屿交叉 + Bandit 选模型，适合有限 Token 预算（仅收录） |
| [DGM](./Agent/Skill-Evolution/%5BArxiv%202505.22954%5D%20DGM/) | arXiv 2505.22954 | Darwin Gödel Machine：开放式踏脚石归档 + Agent 改写自身源码，代码级 RSI 代表作（仅收录） |
| [GEPA](./Agent/Skill-Evolution/%5BICLR%202026%5D%20GEPA/) | ICLR 2026 Oral | 读完整执行轨迹做自然语言反思变异 + 逐题帕累托采样，几百次 rollout 胜过数万次 GRPO（仅收录） |
| [ReasoningBank](./Agent/Skill-Evolution/%5BICLR%202026%5D%20ReasoningBank/) | ICLR 2026 | 测试题流自评成败并提炼通用策略记忆，固定检索框架对照四种经验载体（仅收录） |
| [AutoHarness](./Agent/Skill-Evolution/%5BArxiv%202603.03329%5D%20AutoHarness/) | arXiv 2603.03329 | Google DeepMind（已通读）：汤普森采样树搜索合成代码护栏/纯代码策略，145 题自测 100% 合法，Flash+Harness 2P 反超 Pro（56.3% vs 38.2%），纯代码策略 1P 均分 0.870 胜 GPT-5.2-High（0.844）且零推理成本；实局验证器 7/16 仍有漏检，纯代码胜场集中于 3 道组合搜索题 |
| [Hyperagents](./Agent/Skill-Evolution/%5BArxiv%202603.19461%5D%20Hyperagents/) | arXiv 2603.19461 | Meta / UBC：任务 Agent 与元修改器合一为可编辑程序，实现跨领域元认知自修改（仅收录） |
| [Meta-Harness](./Agent/Skill-Evolution/%5BArxiv%202603.28052%5D%20Meta-Harness/) | arXiv 2603.28052 | Stanford：保留全量候选源码与原始轨迹，让编码 Agent 自主翻日志端到端改写 Harness（仅收录） |
| [Self-Harness](./Agent/Skill-Evolution/%5BArxiv%202606.09498%5D%20Self-Harness/) | arXiv 2606.09498 | 做题模型自己聚类失败证据包，在显式可编辑面逐处改写 + 零退步回归门禁（仅收录） |
| [Rethinking Harness Evolution](./Agent/Skill-Evolution/%5BArxiv%202607.12227%5D%20Rethinking-Harness-Evolution/) | arXiv 2607.12227 | UW 等：等预算简单搜索基线 + 严格三切分检验，揭示无留出集评测下新题净收益归零风险（仅收录） |
| [RHI](./Agent/Skill-Evolution/%5BArxiv%202607.15524%5D%20RHI/) | arXiv 2607.15524 | Sakana AI / UC Berkeley：历史成对反馈递归改 Harness，低推理设置反超满推理并省 60% 成本（仅收录） |
| [JIT-Agent](./Agent/Skill-Evolution/%5BArxiv%202608.25593%5D%20JIT-Agent/) | arXiv 2608.25593 | NUS / EverMind AI / NTU（收录 + 通读）：训练 27B 模型按题现写四模块 Harness 给别的模型执行，9 基准均值 GLM-5.2 +7.7、DeepSeek-V4-Flash +8.8；全文无消融，公开训练数据与 DeepPlanning 两个测试集的题一一对应 |
| [RRSI](./Agent/Skill-Evolution/%5BArxiv%202609.24972%5D%20RRSI/) | arXiv 2609.24972 | Google Cloud AI / UNC / Stanford / WUSTL（已通读）：提案侧 3 项（$L_0$ 退火、负证据账本、停滞探索）+ 筛选侧 4 项（diff 泄漏审查、噪声地板 $\delta$、$L_2$ Token 自证、$L_1$ 剪枝），三域八基准 OOD 全线正迁移（工作区均值 `39.7 → 43.6`）且降 `36.3%` 策略 Token |
| [MASS](./Agent/Skill-Evolution/%5BArxiv%202610.12176%5D%20MASS/) | arXiv 2610.12176 | UC Berkeley / Sakana AI：多智能体工作流演化与高分轨迹 SFT 交替自举，27B 内化协作（仅收录） |
| [HSAD](./Agent/Skill-Evolution/%5BArxiv%202610.13000%5D%20HSAD/) | arXiv 2610.13000 | Samaya AI（已通读）：多臂探索 + 见真值教师写指导蒸馏给 8B 顾问实时注入冻结执行器；FrontierFinance `52.9% → 56.6%`（降本 `37%`）、拿掉指令选择验证降 `-6.7 pp`，BIRD `+3.07 pp` 伴随 `72` 例过度套用回归 |
| [Harness²](./Agent/Skill-Evolution/%5BArxiv%202610.14224%5D%20Harness2/) | arXiv 2610.14224 | Northwestern / Google Cloud AI（已通读）：无外部判分器双层递归（任务级 INV/DOM 双域 Propose–Probe–Compose + Harnessing 级经验库），三基准四配置全线涨分（最高 `+11.5` / `+4.5` / `+11.8 pp`）并公开开源仓库与 9 例退分失败剖析 |
| [Harmony Harness](./Agent/Skill-Evolution/%5BArxiv%202610.15150%5D%20Harmony-Harness/) | arXiv 2610.15150 | Google Cloud AI / DeepMind：多目标帕累托分解 + 通用机制与环境适配因子化演化（仅收录） |
| [SIM](./Agent/Skill-Evolution/%5BArxiv%202611.18856%5D%20SIM/) | arXiv 2611.18856 | Google Cloud AI / DeepMind / PSU（已通读）：面向优化器的按根因结构化自改进记忆，6 组跨数据（超无记忆续跑 `2.43–4.35` 分）与 4 组跨模型（超 `3.60–11.33` 分）全胜，10 组配对编码 9/10 胜出（`+2.36`, $p=0.003$）；未拆解源记忆继承与目标期记账各自贡献 |
| [GUARD](./Agent/Skill-Evolution/%5BArxiv%202611.23476%5D%20GUARD/) | arXiv 2611.23476 | Google Cloud AI：执行前自检项 + 方向性 Regret + Soft-HURT 门控防持续进化回归（仅收录） |
| [BaseRSI](./Agent/Skill-Evolution/%5BArxiv%202611.24578%5D%20BaseRSI/) | arXiv 2611.24578 | CUHK-Shenzhen / NUS 等（收录 + 通读）：外层进化 Harness、内层免反传写进 VLM 权重，Qwen3.8-27B 在 ID / OOD 视觉推理均值 +11.7 / +6.1；约 2/3 来自提高看图分辨率，写进神经元的流程部分较小 |
| [Demystifying Autoresearch Harness](./Agent/Skill-Evolution/%5BArxiv%202611.28244%5D%20Demystifying-Autoresearch-Harness/) | arXiv 2611.28244 | HKUST / UTokyo / NTU / NVIDIA：独立记录+Context Folding 胜摘要，Skill Deletion 胜合并（仅收录） |
| [HyperHarness](./Agent/Skill-Evolution/%5BArxiv%202611.29062%5D%20HyperHarness/) | arXiv 2611.29062 | Notre Dame / UCSB / Microsoft：训练共享生成器单遍按历史合成个性化 Harness，省 90% Token（仅收录） |
| [Which Failure Does an Intervention Repair?](./Agent/Skill-Evolution/%5BArxiv%202611.29290%5D%20Which-Failure-Intervention-Repairs/) | arXiv 2611.29290 | 90 万条轨迹控制变量审计：揭示干预非加性、自进化 Skill 天花板与 20 题模型路由（仅收录） |
| [AGL-SKILL](./Agent/Skill-Evolution/%5BArxiv%202611.31794%5D%20AGL-SKILL/) | arXiv 2611.31794 | Microsoft Research Asia：直接用 Coding Harness 当 Skill 优化器，5 基准全面领先专门方法（仅收录） |
| [Failure Broadens, Success Sharpens](./Agent/Skill-Evolution/%5BArxiv%202611.33612%5D%20Failure-Broadens-Success-Sharpens/) | arXiv 2611.33612 | UW / Microsoft：双极性程序记忆（失败拓宽探索、成功锐化执行）+ 周期容量整理（仅收录） |
| [TransHarness](./Agent/Skill-Evolution/%5BArxiv%202611.33757%5D%20TransHarness/) | arXiv 2611.33757 | 同题成败对比演化「触发条件-诊断指导」+ 跨任务回放筛选，DeepSWE 76.4% / TB2.1 95.5%（仅收录） |
| [When Skills Fail to Compose](./Agent/Skill-Evolution/%5BArxiv%202611.34398%5D%20When-Skills-Fail-to-Compose/) | arXiv 2611.34398 | 揭示单测 90%+ 技能直接组合跌至 7.6%，验证显式多步中间接口与兼容性评测必要性（仅收录） |
| [Self-Regression-Test](./Agent/Skill-Evolution/%5BArxiv%202611.36802%5D%20Self-Regression-Test/) | arXiv 2611.36802 | 为每个 Skill 建正负向行为契约持久回归套件，留存率 +8.3~11.4 分（仅收录） |
| [MASH](./Agent/Skill-Evolution/%5BArxiv%202611.38998%5D%20MASH/) | arXiv 2611.38998 | NUS / USTC / CMU / PolyU：沿 Node/Edge/Graph 三层做信息缺口去重诊断与渐进筛查（仅收录） |
| [Where Self-Evolving Memory Loses Gains](./Agent/Skill-Evolution/%5BArxiv%202611.39847%5D%20Where-Self-Evolving-Memory-Loses-Gains/) | arXiv 2611.39847 | 剖析自进化记忆循环平台化三失效（重测噪声、共享组件串扰、修复不累积）（仅收录） |

#### 🔬 Research Agent
自主科研、科研构想与科学发现智能体；目录说明见 [Agent/Research-Agent/README.md](./Agent/Research-Agent/README.md)

| 论文 | 发表 | 方法特点 |
|------|------|----------|
| [InsightPro](./Agent/Research-Agent/%5BArxiv%202611.40962%5D%20InsightPro/) | arXiv 2611.40962 | Einsia.AI / 清华（收录 + 通读）：离线将 256,227 篇十年 AI 论文压缩为 856 域的 `insights`（53,301）与 `problems`（51,858），单域 ~116k tokens（约 137× 体积压缩，1M 窗口容 ~8 域）；38 域×5 模型领先 9 基线（Importance +10.7%、Novelty +9.0%），37 域历史重建机制命中率近翻倍，并以 Card vs. Blueprint 消融证明 Soundness/Quality 主要反映篇幅详略 |

#### 🧬 Bio Agent
面向生物医学研究的 Agent：通用生物医学 Agent、生物图像分析等专用 Agent；目录说明见 [Agent/Bio-Agent/README.md](./Agent/Bio-Agent/README.md)

| 论文 | 发表 | 方法特点 |
|------|------|----------|
| [Biomni](./Agent/Bio-Agent/%5BScience%202026%5D%20Biomni/) | Science 2026 | Stanford / Arc Institute 等（基础收录）：E1 从 25 个领域的论文挖工具、数据库和实验方案组成统一环境，A1 结合推理、检索增强规划和代码执行；附开源代码 `7748868` 对照（224 条工具说明、76 个数据湖文件、113 个软件，与官网 150 / 59 / 105 口径不同） |
| [Agentic-J](./Agent/Bio-Agent/%5BArxiv%202606.02080%5D%20Agentic-J/) | arXiv 2606.02080 | 面向 ImageJ/Fiji 的容器化多智能体助手，子智能体分管插件、代码、调试、质检和统计，产出可复现的项目结构（基础收录，只读摘要） |
| [CopilotJ](./Agent/Bio-Agent/%5BNature%20Methods%202026%5D%20CopilotJ/) | Nature Methods 2026 | 对话式多智能体生物图像分析系统，代码 `neurogeom/CopilotJ`（基础收录，只有元数据） |

#### 🧪 Evaluation & Benchmark
Agent 任务与模拟环境基准（Benchmark）、评测协议、失败归因与技能转化审计（Evaluation）；目录说明见 [Agent/Evaluation-Benchmark/README.md](./Agent/Evaluation-Benchmark/README.md)

| 论文 | 发表 | 方法特点 |
|------|------|----------|
| [AgenticRL-Bench](./Agent/Evaluation-Benchmark/%5BEigentAI%202026%5D%20AgenticRL-Bench/) | Eigent AI 2026-11 | **Benchmark** - 22 个真实 RL 研发栈任务（19 可验证 + 3 开放 `4×H200`）；最高 `pass@1` 仅 14%，91% 未解尝试仍报完成（已通读） |
| [FinEvo-Bench](./Agent/Evaluation-Benchmark/%5BArxiv%202608.06144%5D%20FinEvo-Bench/) | arXiv 2608.06144 | **Benchmark** - 北航 / 阿里 Qwen DianJin（收录 + 通读）：6 金融领域 × 20 场景 × 120 开放式多文件题纵向自进化基准；四框架（Qwen3.7-Max）全线 +9.33~19.37 分，揭示 Skill-only (93.71) 胜无约束 Memory+Skills (89.47)、诊断反馈胜完整参考答案、隔离提分但混排促合规迁移 |
| [Harbor-Index](./Agent/Evaluation-Benchmark/%5BNeurIPS%202026%5D%20Harbor-Index/) | NeurIPS 2026 (`arXiv 2609.04298`) | **Benchmark** - Harbor Team / Cornell / PKU 等（已通读）：集成 93 适配器并在 54 基准（6,627 题）横评 8 模型 × `Terminus-2`/原生 Harness（模型效应 `0.451` vs Harness `0.087`）；审计清洗 82 题 / 29 基准元数据集（最强 `GPT-5.5 + Codex` 仅 28.0%） |
| [ATLAS-Finance](./Agent/Evaluation-Benchmark/%5BArxiv%202611.22085%5D%20ATLAS-Finance/) | arXiv 2611.22085 | **Benchmark** - Handshake AI（基础收录）：13 模拟投行工作区 100 道长程建模题 + 14,280 条 Rubric；最强 `Pass@1` 仅 `10.7%`，失败主因 `53.8%` 为金融逻辑错误，揭示自检与工作簿共固化错误导致通过自检仍关键门槛零分 |
| [BigFinanceBench](./Agent/Evaluation-Benchmark/%5BArxiv%202606.03829%5D%20BigFinanceBench/) | arXiv 2606.03829 / ICLR 2027 在审 | **Benchmark** - Rogo / OpenAI（基础收录）：928 道从业者撰写金融研究题（15,656 条 Rubric / 36,241 分）；榜首加权 Rubric `58.8%`，阶段拆解证明主要差距在检索与口径定义，干净设定下残余计算差异仅 `5.1 pp` |
| [Skill-Uptake-Audit](./Agent/Evaluation-Benchmark/%5BArxiv%202612.01715%5D%20Skill-Uptake-Audit/) | arXiv 2612.01715 | **Evaluation** - UNSW / Macquarie（已通读）：87 题 × 4 模型 348 对洁净 `NS/WS` 对照实验（`32.2% → 42.0%`，仅 Claude 4.6 显著 `+21.8 pp`）；自然仅 `43.4%` 读 `SKILL.md`，显式阅读比只给包高 `+18.4 pp`，读后失败 `90.7%` 源自语义/输出契约错配 |
| [AgenTracer](./Agent/Evaluation-Benchmark/%5BICLR%202026%5D%20AgenTracer/) | ICLR 2026 (`arXiv 2509.03312`) | **Evaluation** - NUS / CUHK / OPPO / NTU（基础收录）：「反事实替换重跑 + 故障注入」构建 `TracerTraj-2.5K` 并以多粒度 GRPO 训练 `AgenTracer-8B`；`Who&When` Handcraft 达 `69.10%` Agent 级 / `20.68%` Step 级 |
| [ReplayRCA](./Agent/Evaluation-Benchmark/%5BArxiv%202610.41025%5D%20ReplayRCA/) | arXiv 2610.41025 | **Evaluation** - Canale & Soulis（基础收录）：在可复原 OpsWorld 定义扣除 **Paired Placebo** 的 **Causal Repair**；随机步重放裸修回 `27.7%`，强迫最后一步令 `GPT-6.1 Sol` 暴跌 `-17.1 pp`，事后归因强不代表实时监督强 |

#### 💹 Finance Agent
金融与交易 Agent；金融工作流评测基准见 [Agent/Evaluation-Benchmark](./Agent/Evaluation-Benchmark/)

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| [FinMem](./Agent/Finance-Agent/%5BarXiv%202311.13743%5D%20FinMem/) | arXiv 2311.13743 | 分层记忆与角色设计的 LLM 交易 Agent（仅收录） |
| [FinAgent](./Agent/Finance-Agent/%5BarXiv%202402.18485%5D%20FinAgent/) | arXiv 2402.18485 | 多模态、工具增强的金融交易 Agent，双层反思 + 多样化记忆检索（仅收录） |
| [Eliza](./Agent/Finance-Agent/%5BarXiv%202501.06781%5D%20Eliza/) | arXiv 2501.06781 | Web3 友好的 AI Agent 操作系统（已批读） |
| [Web3Agent](./Agent/Finance-Agent/%5BACM%20TWEB%202026%5D%20Web3Agent/) | ACM TWEB 2026 | LLM Agent 端到端链上操作，六模块流水线 + 领域专用 RAG，94.1% Query SR / 80.3% Op SR（已批读） |

---

### 📊 MLLM Token Compression
多模态大模型视觉 Token 压缩方法

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| ⭐ [Survey](./MLLM-Token-Compression/%5BArxiv%202507.20198%5D%20Survey-Token-Compression/) | arXiv 2507.20198 | **综述** - 50+ 方法全景，4 位置 × 5 决策维度分类 |
| [Survey (TechRxiv)](./MLLM-Token-Compression/%5BTechRxiv%202025%5D%20Survey-Token-Compression/) | TechRxiv 2025 | **综述** - Token 压缩全景综述 |
| [FastV](./MLLM-Token-Compression/%5BECCV%202024%5D%20FastV/) | ECCV 2024 | 第 2 层后固定剪枝，简单高效 |
| [SparseVLM](./MLLM-Token-Compression/%5BICML%202025%5D%20SparseVLM/) | ICML 2025 | 文本引导 + Token 回收 |
| [PyramidDrop](./MLLM-Token-Compression/%5BCVPR%202025%5D%20PyramidDrop/) | CVPR 2025 | 金字塔式渐进剪枝 |
| [SwiftVLM](./MLLM-Token-Compression/%5BArxiv%202602.03134%5D%20SwiftVLM/) | arXiv 2602.03134 | Bypass 范式 + DP 选层 |
| [DivPrune](./MLLM-Token-Compression/%5BCVPR%202025%5D%20DivPrune/) | CVPR 2025 | MMDP 最大化 token 多样性 |
| [VisionZip](./MLLM-Token-Compression/%5BCVPR%202025%5D%20VisionZip/) | CVPR 2025 | Text-agnostic, [CLS] attention + similarity merging |
| [CDPruner](./MLLM-Token-Compression/%5BNeurIPS%202025%5D%20CDPruner/) | NeurIPS 2025 | DPP 条件多样性剪枝 |
| [SCOPE](./MLLM-Token-Compression/%5BNeurIPS%202025%5D%20SCOPE/) | NeurIPS 2025 | Saliency + Coverage 联合优化 |
| [VScan](./MLLM-Token-Compression/%5BTMLR%202026%5D%20VScan/) | TMLR 2026 | 两阶段 Global+Local Scan + Middle Layer Pruning |
| [VisionTrim](./MLLM-Token-Compression/%5BICLR%202026%5D%20VisionTrim/) | ICLR 2026 | Training-free, DVTS (global-local 选) + TGVC (text-guided 补), 两阶段统一压缩 |
| [HoloV](./MLLM-Token-Compression/%5BNeurIPS%202025%5D%20HoloV/) | NeurIPS 2025 | Crop-wise 自适应分配 + Diversity Variance, 88.9% 剪枝保留 95.8% 性能 |

📖 [方法对比总结](./MLLM-Token-Compression/methods-list.md)

---

### 🎬 Video Chaptering
视频章节生成 - 自动将长视频分割成语义连贯的章节

| 论文 | 会议 | 方法特点 | 性能 (F1) |
|------|------|----------|-----------|
| [SODA](./Video-Chaptering/%5BECCV%202020%5D%20SODA/) | ECCV 2020 | **评估指标** - 考虑故事性的评估框架 | - |
| [VidChapters-7M](./Video-Chaptering/%5BNeurIPS%202023%5D%20VidChapters-7M/) | NeurIPS 2023 | **THE Benchmark** - 817K 视频, 7M 章节 | 25.0 |
| [Chapter-Llama](./Video-Chaptering/%5BCVPR%202025%5D%20Chapter-Llama/) | CVPR 2025 | LLM 文本域方法, Speech-guided 采样 | 45.3 |
| [ARC-Chapter](./Video-Chaptering/%5BarXiv%202025%5D%20ARC-Chapter/) | arXiv 2025 | **SOTA** - Qwen2.5-VL + GRPO, GRACE 指标 | **59.3** |

📖 [Video Chaptering 详细总结](./Video-Chaptering/README.md)

---

### 🤖 VLA (Vision-Language-Action)
视觉-语言-动作模型，机器人操作

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| [RoboBrain](./VLA-WM/%5BCVPR%202025%5D%20RoboBrain/) | CVPR 2025 | LLaVA + A-LoRA/T-LoRA, ShareRobot 数据集 |
| [RoboBrain 2.0](./VLA-WM/%5BArxiv%202507.02029%5D%20RoboBrain-2.0/) | arXiv 2507.02029 | Qwen2.5-VL base, 统一空间+时间推理 |
| [RoboBrain 2.5](./VLA-WM/%5BArxiv%202601.14352%5D%20RoboBrain-2.5/) | arXiv 2601.14352 | 精确 3D 空间推理 + 密集时间价值估计 |
| [π0](./VLA-WM/%5BCoRL%202025%5D%20pi0/) | CoRL 2025 | Flow matching policy |
| [π0.5](./VLA-WM/%5BCoRL%202025%5D%20pi0.5/) | CoRL 2025 Oral | VLM-based robot policy |
| [π0.6-RECAP](./VLA-WM/%5BICLR%202026%5D%20Pi0.6-RECAP/) | ICLR 2026 | CoT reasoning robot policy |
| ⭐ [π0.6-MEM](./VLA-WM/%5BPI%202026%5D%20MEM/) | PI 2026-03 | **多尺度具身记忆** - 短时视频记忆(ViT空时注意力)+长时语言记忆，支持15分钟长任务，in-context 自适应 |
| [Cosmos Policy](./VLA-WM/%5BArxiv%202601.16163%5D%20Cosmos-Policy/) | arXiv 2601.16163 | **Video Model → Policy**, Latent Frame Injection, 零架构修改, LIBERO 98.5% / RoboCasa 67.1% / ALOHA 93.6% SOTA |
| [VLAW](./VLA-WM/%5BarXiv%202602.12063%5D%20Iterative%20Co-Improvement%20of%20VLA%20Policy%20and%20World%20Model/) | arXiv 2602.12063 | 迭代修正世界模型过度乐观偏差 + 合成数据提升 VLA，DROID 5任务 +39.2% |
| [WoVR](./VLA-WM/%5BarXiv%202602.13977%5D%20WoVR%20World%20Models%20as%20Reliable%20Simulators%20for%20VLA%20RL/) | arXiv 2602.13977 | Hallucination-aware RL框架：KIR + PACE + Wan 5B World Model，LIBERO +29.3pp，真实机器人 +30pp |
| ⭐ [Robo-Dopamine](./VLA-WM/%5BCVPR%202026%5D%20Robo-Dopamine/) | CVPR 2026 | **通用过程奖励模型 GRM** - hop-based 相对进度 + 多视角融合 + PBRS policy-invariant shaping, 150 rollouts → 95% SR |
| [RLinf](./VLA-WM/%5BarXiv%202509.15965%5D%20RLinf/) | arXiv 2509.15965 | **RL 训练系统** - M2Flow 宏微流变换, 弹性流水线+上下文切换+自动调度, Embodied RL 2.43x加速, LIBERO 97.83% SR |
| ⭐ [Motus](./VLA-WM/%5BArxiv%202512.13030%5D%20Motus/) | arXiv 2512.13030 | **统一 Latent Action World Model** - MoT(Wan5B+Qwen3-VL-2B+Action)三专家共享注意力, 光流latent action跨embodiment, +45% over π0.5 |

---

### ⚡ VLA Real-Time Chunking (VLA-RTC)
VLA 实时推理加速 - Action Chunking 的异步执行与校正

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| [RTC](./VLA-RTC/%5BNeurIPS%202025%5D%20RTC/) | NeurIPS 2025 | **Real-Time Chunking** - 推理时 inpainting 异步执行，无需重训练，高动态任务 |
| [Training-time RTC](./VLA-RTC/%5BArxiv%202512.05964%5D%20Training-time%20RTC/) | arXiv 2512.05964 | 训练时模拟延迟 + action prefix conditioning，RTC 的 drop-in 替代，更低开销 |
| [VLASH](./VLA-RTC/%5BArxiv%202512.01031%5D%20VLASH/) | arXiv 2512.01031 | MIT Han Lab，Future-State-Aware 异步推理，2.03x 加速 / 17.4x 反应延迟降低 |
| [A2C2](./VLA-RTC/%5BArxiv%202509.23224%5D%20A2C2%20Leave-No-Observation-Behind/) | arXiv 2509.23224 | 轻量校正头，per-step correction，+23% over RTC on Kinetix，plug-in |

---

### 🌍 Economic World Model（经济世界模型与多智能体仿真）
面向社会/人群、宏观政策、金融市场微观结构与制度共演化的多智能体经济世界模型；路线图与 L1–L6 能力阶梯见 [Economic-World-Model/README.md](./Economic-World-Model/README.md)（已建 21 篇重点卡片），57 篇实查全景时间线（含 ⭐ 21 篇代表作精选）见 [TIMELINE.md](./Economic-World-Model/TIMELINE.md)

| 论文 | 发表 / ID | 脉络与核心特点 |
|------|-----------|----------------|
| ⭐ [Generative Agents](./Economic-World-Model/%5BUIST%202023%5D%20Generative-Agents/) | UIST 2023 (`2304.03442`) | 社会仿真（L3 起点）：Smallville 25 人 AI 小镇，记忆流—反思—规划奠基作（仅收录） |
| ⭐ [Concordia](./Economic-World-Model/%5BArxiv%202312.03664%5D%20Concordia/) | arXiv 2312.03664 | 社会仿真（DeepMind）：通用 GABM 开源库，首创 Game Master 仲裁物理/社会/数字规则（仅收录） |
| ⭐ [Generative-Agent-1000](./Economic-World-Model/%5BArxiv%202411.10109%5D%20Generative-Agent-1000/) | arXiv 2411.10109 | 社会仿真校准（Simile 前身）：1,052 真人深访降 GSS 失真 53.5%，**但未消经济博弈超理性**（仅收录） |
| ⭐ [OASIS](./Economic-World-Model/%5BArxiv%202411.11581%5D%20OASIS/) | arXiv 2411.11581 | 社会仿真（CAMEL-AI / Shanghai AI Lab）：百万级开源社交网络仿真器，复现极化与羊群效应（仅收录） |
| ⭐ [AgentSociety](./Economic-World-Model/%5BArxiv%202502.08691%5D%20AgentSociety/) | arXiv 2502.08691 | 社会仿真（清华）：万级主体 × 500 万交互城市社会实验平台，覆盖 UBI 与灾害冲击（仅收录） |
| ⭐ [MatrAIx](./Economic-World-Model/%5BArxiv%202608.04205%5D%20MatrAIx/) | arXiv 2608.04205 | 人口底座（Harvard / MIT / Stanford / Berkeley，收录 + 通读）：83 亿（开源 100 万）× 1,290 维 Persona 库 + 四环境 1,010 任务模拟用户评测；坦承跨模型结论剧烈漂移（极差高达 71.3 pp）且个体一致率 $\kappa \approx 0$ |
| ⭐ [AI Economist](./Economic-World-Model/%5BScience%20Advances%202022%5D%20AI-Economist/) | Science Advances 2022 (`2108.02755`) | 宏观政策（L5 奠基）：双层深度 MARL 税制演化，面对避税套利仍优于 Saez 理论解（仅收录） |
| ⭐ [Homo Silicus](./Economic-World-Model/%5BArxiv%202301.07543%5D%20Homo-Silicus/) | arXiv 2301.07543 | 宏观政策（MIT / NBER）：将 LLM 作为“硅基经济人”低成本复刻行为经济学实验（仅收录） |
| ⭐ [EconAgent](./Economic-World-Model/%5BACL%202024%5D%20EconAgent/) | ACL 2024 (`2310.10436`) | 宏观政策（清华）：LLM 感知与记忆驱动劳动消费决策，涌现菲利普斯曲线等宏观规律（仅收录） |
| ⭐ [EconGym](./Economic-World-Model/%5BArxiv%202506.12110%5D%20EconGym/) | arXiv 2506.12110 | 宏观政策（中科院自动化所 / 北大 / NTU）：11 角色 × 25+ 经济任务 × 万级主体测试床（仅收录） |
| ⭐ [LLM Economist](./Economic-World-Model/%5BArxiv%202507.15815%5D%20LLM-Economist/) | arXiv 2507.15815 | 宏观政策（Princeton，L5）：人口普查采样工人 + 上下文 RL 规划者演化分段税率（仅收录） |
| ⭐ [ABIDES](./Economic-World-Model/%5BArxiv%201904.12066%5D%20ABIDES/) | arXiv 1904.12066 | 金融市场（Georgia Tech / J.P. Morgan，L1/L2）：仿纳斯达克 ITCH/OUCH 的高保真 LOB 市场仿真器（仅收录） |
| [StockAgent](./Economic-World-Model/%5BACM%20TIST%202026%5D%20StockAgent/) | ACM TIST 2026 (`2407.18957`) | 金融市场：去泄漏受控多智能体股市，隔离测试利率、财报与新闻对交易的影响（仅收录） |
| ⭐ [TwinMarket](./Economic-World-Model/%5BArxiv%202502.01506%5D%20TwinMarket/) | arXiv 2502.01506 | 金融市场（港中深）：行为金融偏差与情绪传播耦合模拟股市，涌现泡沫与踩踏（仅收录） |
| ⭐ [LLM-Not-Human-Traders](./Economic-World-Model/%5BArxiv%202502.15800%5D%20LLM-Not-Human-Traders/) | arXiv 2502.15800 | 金融市场祛魅（Caltech / Camerer）：实验金融证实 LLM 过度教科书理性、方差低、难生泡沫（仅收录） |
| [FinEvo](./Economic-World-Model/%5BArxiv%202602.00948%5D%20FinEvo/) | arXiv 2602.00948 | 金融市场（L3/L4）：规则/DL/RL/LLM 生态市场博弈，取代静态孤立回测揭示策略崩溃与结盟（仅收录） |
| ⭐ [Agentic-Economies-Blueprint](./Economic-World-Model/%5BArxiv%202608.06020%5D%20Agentic-Economies-Blueprint/) | arXiv 2608.06020 | **EWM 总纲**（港中深 / NTU / Cornell）：737 篇实证综述、L1–L6 能力阶梯与四层运行时蓝图（仅收录） |
| ⭐ [WonderEcon](./Economic-World-Model/%5BEMNLP%202026%5D%20WonderEcon/) | EMNLP 2026 Best Demo | EWM 前沿（L6 交互）：五大市场宏观闭环 + 四步报价链 + 浏览器人类接管反事实系统（仅收录） |
| ⭐ [S2-MAS](./Economic-World-Model/%5BArxiv%202610.27746%5D%20S2-MAS/) | arXiv 2610.27746 | EWM 规模化（L4）：5 亿家庭画像 + 显式账本 + 专训小模型策略，14 GPU 4 小时跑 2.88 亿账本态（仅收录） |
| ⭐ [JaxMARL-BC](./Economic-World-Model/%5BArxiv%202610.28907%5D%20JaxMARL-BC/) | arXiv 2610.28907 | EWM 加速底座（L2/L4）：JAX 提速 75×–724× 秒级跑 20 万 MARL 家庭并校验 DSGE 极限（仅收录） |
| ⭐ [Economic-World-Model](./Economic-World-Model/%5BArxiv%202611.32663%5D%20Economic-World-Model/) | arXiv 2611.32663 | EWM 同名新作（L5/L6）：微数据学家庭策略 + 宏观校准结构转移，消费分布重合 94.9%（仅收录） |

---

### 🏥 Medical VQA Benchmark
医学视觉问答基准

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| *待添加* | | |

---

### 🏥 Medical AI (未分组)

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| [MedFrameQA](./%5BICLR%202026%20Rejected%5D%20MedFrameQA/) | ICLR 2026 Rejected | **Benchmark** - 多帧医学 VQA, 2851 QA, MLLM 跨图推理 < 55% |
| [Context Clues](./%5BICLR%202026%5D%20Context-Clues/) | ICLR 2026 | 长上下文 EHR FM, Mamba-16k EHRSHOT 9/14 SOTA, EHR 三属性分析 |
| [EHRSHOT](./%5BNeurIPS%202023%5D%20EHRSHOT/) | NeurIPS 2023 | EHR benchmark + CLMBR-T-base FM, 6739 patients, 15 few-shot tasks |

---

### 🎯 RLHF
强化学习人类反馈

| 论文 | 会议 | 方法特点 |
|------|------|----------|
| [MM-RLHF](./RLHF/%5BICML%202025%5D%20MM-RLHF/) | ICML 2025 | 多模态 RLHF |

---

## 目录结构

```
paper-reading/
├── Agent/                           # 长期主线：所有 Agent 相关论文
│   ├── README.md                    # 主线地图：子方向怎么分、新论文放哪
│   ├── Memory/                      # Agent 记忆机制
│   ├── Parametric-Memory/           # 参数化记忆
│   ├── Latent-Memory/               # Latent 空间隐式记忆/推理
│   ├── Harness/                     # 上下文工程与 Agent 运行框架
│   ├── Skill-Evolution/             # 技能库演化与 Agent/Harness 自改进
│   ├── Research-Agent/              # 自主科研与科学发现智能体
│   ├── Evaluation-Benchmark/        # Agent 任务基准（Benchmark）与评测归因（Evaluation）
│   └── Finance-Agent/               # 金融与交易 Agent
│
├── VLA-WM/                          # VLA + 世界模型
├── VLA-RTC/                         # VLA 实时推理加速
├── Economic-World-Model/            # 经济世界模型与多智能体社会/宏观/市场仿真
├── MLLM-Token-Compression/          # 多模态大模型视觉 Token 压缩
├── Video-Chaptering/                # 视频章节生成
├── RLHF/                            # 强化学习人类反馈
├── Medical VQA Benchmark/           # 医学视觉问答基准（待添加）
├── [ICLR 2026 Rejected] MedFrameQA/ # Medical AI，未分组，散在根目录
├── [ICLR 2026] Context-Clues/
├── [NeurIPS 2023] EHRSHOT/
│
├── zotero/                          # 和 Zotero 的分工、插件清单、目录↔条目对照
├── zotero-export/                   # Zotero 笔记和批注的 Markdown 镜像（zot.py export 生成，不手改）
├── docs/batch-reading-format.md     # 批读格式与 MinerU 解析参考
├── scripts/                         # check_repository.py、repo_status.py、verify_bibtex.sh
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
[会议 年份] 论文名/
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
- 例: `[NeurIPS 2025] CDPruner`
- 例: `[Arxiv 2507.20198] Survey-Token-Compression`

## 仓库维护

提交前运行本地结构检查，验证 Markdown 本地链接、论文目录 README 和大文件：

```bash
python3 scripts/check_repository.py
```

验证单篇论文的 BibTeX 元数据：

```bash
scripts/verify_bibtex.sh "Agent/Memory/[ICLR 2026] MemGen"
```

不传目录时会检查仓库内所有包含 `README.md` 的目录。可通过
`REQUEST_DELAY=2` 调整 Semantic Scholar API 请求间隔。

---

## 相关资源

- 📖 [葵花宝典](https://github.com/EasonAI-5589/openclaw-baodian) - OpenClaw 配置文档

---

---

## 📋 待读清单

### Video Generation / World Model 基座

| 论文 | arXiv | 日期 | 关键词 | 课题 |
|------|-------|------|--------|------|
| **Wan** | [2503.20314](https://arxiv.org/abs/2503.20314) | 2025-03 | 阿里通义，1.3B/14B DiT 视频基座，开源 SOTA | VLA-WM |
| **VACE** | [2503.07598](https://arxiv.org/abs/2503.07598) | 2025-03 | All-in-One 视频创作与编辑，Video Condition Unit | VLA-WM |
| **Wan-S2V** | [2508.18621](https://arxiv.org/abs/2508.18621) | 2025-08 | 音频驱动电影级视频生成 (Wan2.2) | VLA-WM |
| **Wan-Move** | [2512.08765](https://arxiv.org/abs/2512.08765) | 2025-12 | 运动可控，Latent Trajectory Guidance | VLA-WM |
| **Open-Sora** | [2412.20404](https://arxiv.org/abs/2412.20404) | 2024-12 | HPC-AI Tech，STDiT 架构，15s/720p 开源 | VLA-WM |
| **Open-Sora 2.0** | [2503.09642](https://arxiv.org/abs/2503.09642) | 2025-03 | $200k 训练成本，对标 HunyuanVideo / Runway Gen-3 | VLA-WM |
| **Open-Sora Plan** | [2412.00131](https://arxiv.org/abs/2412.00131) | 2024-11 | 北大，Wavelet-Flow VAE + Skiparse Denoiser | VLA-WM |
| **LDA-1B** | [2602.12215](https://arxiv.org/abs/2602.12215) | 2026-02 | 北大 EPIC，DINO latent space 建模 dynamics+action，3万小时异构数据，跨本体 scale up | VLA-WM |
| **Interactive World Sim** | [2603.08546](https://arxiv.org/abs/2603.08546) | 2026-03 | Columbia+TRI，action-conditioned video WM，10min@15FPS 单卡4090，policy训练+评估 | VLA-WM |
| **ConRFT** | [2502.05450](https://arxiv.org/abs/2502.05450) | 2025-02 | VLA 一致性策略强化微调，8个真实任务 96.3% SR，比 SFT +144% | VLA-WM |
| **OpenVLA-OFT** | [2502.19645](https://arxiv.org/abs/2502.19645) | 2025-02 | VLA 微调最佳实践（并行解码+action chunking+L1），LIBERO 76.5%→97.1%，26x 加速 | VLA-WM |

### VLA 新方向

| 论文 | arXiv | 日期 | 关键词 | 课题 |
|------|-------|------|--------|------|
| **BagelVLA** | [2602.09849](https://arxiv.org/abs/2602.09849) | 2026-02 | Interleaved VL-Action Generation，Residual Flow Guidance，长程操作 | VLA-WM |
| **DreamZero** | [2602.15922](https://arxiv.org/abs/2602.15922) | 2026-02 | NVIDIA，14B World Action Model，Video Diffusion → Policy，零样本泛化 39.5%，7Hz 实时 | VLA-WM |
| **GigaBrain-0.5M\*** | 待确认 | 2026-02 | RAMP（World Model-conditioned RL），Laundry/Box/Espresso +30%，自进化闭环 | VLA-WM |

---

*更新: 2026-12-03 | 篇数以各课题目录和 [zotero/INDEX.md](./zotero/INDEX.md) 为准*
