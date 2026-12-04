# 重点学者与顶级实验室追踪清单（Watchlist）

采用 **「大厂前沿实验室技术掌门人 × 顶级高校实验室 PI」双轨追踪**，按 **前沿大厂掌门人（国内 / 全球 + 2026 异动避坑）** 与 **Agent / Infra / Model / Post-Training** 四大学术脉络组织，对标「MIT 韩松级」产研合一标准；与 [`agent-skills/H-research-writing/xiaohongshu/references/scholars-watchlist.md`](https://github.com/EasonAI-5589/agent-skills/blob/main/H-research-writing/xiaohongshu/references/scholars-watchlist.md) 保持同步。

---

## 0. 大厂前沿实验室技术掌门人与核心带头人（Industry Frontier Labs · 2026-12 核验）

> 核心逻辑：**学术 PI 决定方法谱系，而大厂技术掌门人手中的组织、算力与科研议程往往直接定义下一个主方向**（例如 2026 下半年由大厂主导的 Context Learning、Harness 极简主义、长程终端自进化、环境 Scaling Law 与模型-Harness 协同训练）。

### 0.1 国内前沿大厂（腾讯混元、字节跳动 Seed、阿里 Qwen、DeepSeek、Kimi、智谱、MiniMax）

| 掌门人 / 核心负责人 | 机构与部门（2026-12 在任） | 引领的下一代核心方向与代表工作 | 本仓库对应目录 |
|---|---|---|---|
| **姚顺雨（Shunyu Yao / Vinces Yao）** | **腾讯** 首席 AI 科学家，兼任**基础模型部 + AI Infra 部 + AI Data 部**负责人（2025-12 加盟直报总裁办；2026-03 收编 AI Lab、07 合并大语言与多模态成立基础模型部、09 兼管 AI Data） | **Context Learning（从上下文即时学习新规则）**、Hy3/Hy4 全模态基座、Agentic Infra 与前沿安全阈值；代表作 `CL-bench`（`2602.03587`）、`CL-bench Life`（`2604.27043`） | [Foundation-Models](./Agent/Foundation-Models/)、[Evaluation-Benchmark](./Agent/Evaluation-Benchmark/)、[Harness](./Agent/Harness/) |
| **田永龙（Yonglong Tian）** | **腾讯混元** 多模态负责人（前 OpenAI 研究员 / GDM / MIT，2026 中加盟进总裁办，直报姚顺雨） | 全模态理解与 VLM 底层架构重构 | [Foundation-Models](./Agent/Foundation-Models/) |
| **密海涛（Haitao Mi）& Leowei Liang** | **`Tencent HY LLM Frontier`**（腾讯混元前沿探索组，联手 NUS 颜水成 / UMD / IU） | **长程终端 Harness 自进化与轨迹自重写 6 连发**：`LHTB 2.0`（`2610.14146`）、`Terminal-RSI`（`2610.22192`）、`RiseHarness`（`2610.27435`）、`Recursive Self-Rewrite`（`2610.02826`）、`More Memory, Worse Agents`（`2610.27406`）、`Recursive Task Synthesis`（`2608.05466`） | [RSI](./Agent/RSI/)、[Evaluation-Benchmark](./Agent/Evaluation-Benchmark/) |
| **冯佳时（Jiashi Feng）& 混元 Agent/Memory 工程线** | **腾讯 AGI 研究中心** 多模态负责人（前字节 Seed 视觉基础研究负责人，2025 底加盟腾讯）；兼追混元主线 & TEG | 混元环境演化与混合动作/认知记忆代表作：`Environment Evolution`（`2609.04128`）、`PhoneHarness`（`2606.14832`）、`Hy-Memory-30B-A3B`（`2610.22196`）、`SKILLTIDE`（`2612.04441`）、`LifeSearch`（`2610.18092`） | [Harness](./Agent/Harness/)、[Memory](./Agent/Memory/)、[RSI](./Agent/RSI/) |
| **吴永辉（Yonghui Wu）** | **字节跳动 Seed 绝对一号位**（前 Google Fellow / GDM VP，2025-02 加盟，2025 下半年起全面统筹 Seed 与前沿计划 **Seed Edge**，取消前沿组季度 OKR 冲智能上限） | **环境学习 Scaling Law、LLM 自建/演化 Harness、超越 NTP 的记忆巩固**：`EdgeBench`（`2607.05155`）、`HarnessDev`（`2609.01437`）、`Context-Folding`（`2510.11967`）、`Cortex`（`2610.20399`）、`MemAgent`（`2507.02259`）、`Seed2.0`（`2607.00248`） | [Foundation-Models](./Agent/Foundation-Models/)、[RSI](./Agent/RSI/)、[Harness](./Agent/Harness/)、[Memory](./Agent/Memory/) |
| **朱文佳（Wenjia Zhu）** | **字节跳动 Seed** 后训练与 C 端对话模型（`Product Posttrain-Chat`，向吴永辉汇报） | 坚持全栈自研不依赖蒸馏、全力押注 Scaling Law 与大模型后训练应用落地 | [Foundation-Models](./Agent/Foundation-Models/) |
| **郭达雅（Daya Guo）** | **字节跳动 Seed** Agent / 代码与强化学习方向（原 DeepSeek-V3/R1 与 GRPO 核心作者，2026-04 加盟字节 Seed） | 代码智能、大规模 RL 与自主 Agent 范式 | [RSI](./Agent/RSI/)、[Foundation-Models](./Agent/Foundation-Models/) |
| **唐晟宇（Shengyu Tang）& 秦禹嘉（Yujia Qin）** | **字节跳动 Seed**（2026-08 重组新设一级部门）：**Horizon RL**（唐晟宇）与 **Product Posttrain-Work**（秦禹嘉） | 统一后训练/推理/视觉理解 RL 冲基础智能上限（Horizon RL）；B 端与办公场景 Agentic 模型整合（Work） | [RSI](./Agent/RSI/)、[Harness](./Agent/Harness/) |
| **严林（Lin Yan）& 项亮（Liang Xiang）& 王明轩（Mingxuan Wang）** | **字节跳动 Seed / AML**：**Model-Alignment & Preparedness**（严林，2026-10 独立直报吴永辉）、Foundation Infra（项亮）、LLM 基础研究（王明轩） | 自主 Agent 防失控与前沿安全对齐、大规模分布式训练底座与基础语言模型迭代 | [Foundation-Models](./Agent/Foundation-Models/)、[Evaluation-Benchmark](./Agent/Evaluation-Benchmark/) |
| **刘大一恒（Dayiheng Liu）& 周靖人（Jingren Zhou）** | **阿里通义千问（Qwen / Token Foundry）**：刘大一恒（2026-09 任 Qwen LLM 项目负责人）；周靖人（2026-06 任阿里集团首席科学家，牵头「AI 未来研究院」） | Qwen 基座架构与 Agentic 协同进化：`HarnessRL`（`2610.26426`）、`DeepPlanning`（`2601.18137`）、`FinEvo-Bench`（`2608.06144`） | [Foundation-Models](./Agent/Foundation-Models/)、[RSI](./Agent/RSI/)、[Evaluation-Benchmark](./Agent/Evaluation-Benchmark/) |
| **梁文锋（Wenfeng Liang）** | **DeepSeek（深度求索）** 创始人兼总掌门人 | MLA / 极稀疏 MoE 底层架构、极低成本推理与深度思考范式（V3/R1/V4） | [Foundation-Models](./Agent/Foundation-Models/) |
| **杨植麟（Zhilin Yang）& 周昕宇 & 吴育昕** | **月之暗面（Kimi / Moonshot AI）** 创始人兼核心技术班底 | K3/K3.1 Pro 超长上下文、Swarm 多智能体集群与 Hosted Agent 沙箱 Harness | [Foundation-Models](./Agent/Foundation-Models/)、[Harness](./Agent/Harness/) |
| **唐杰（Jie Tang）& 张鹏 / 刘知远** | **智谱（Zhipu / Z.AI）** 首席科学家 / 创始人团队 | 2026 定调「Chat 范式结束、走向自主 Scaling 与长程做事」；GLM-5/5.3 长周期任务、Coding Plan 与 `AgentIF`（`2505.16944`） | [Foundation-Models](./Agent/Foundation-Models/)、[Evaluation-Benchmark](./Agent/Evaluation-Benchmark/) |
| **闫俊杰（Junjie Yan）& 赵鹏宇（Pengyu Zhao）** | **MiniMax** 创始人 / 大语言模型研究与工程负责人 | 极致稀疏 MoE、超高速工具调用与跨 SaaS 长程 Agent 性价比路线 | [Foundation-Models](./Agent/Foundation-Models/) |

### 0.2 全球前沿大厂与独立实验室（Google、OpenAI、Anthropic、Sakana AI、Microsoft Research）

| 掌门人 / 核心负责人 | 机构与部门（2026-12 在任） | 引领的下一代核心方向与代表工作 | 本仓库对应目录 |
|---|---|---|---|
| **Demis Hassabis & Koray Kavukcuoglu** *(含 Noam Shazeer / Oriol Vinyals / Pushmeet Kohli)* | **Google DeepMind**：Hassabis（2026-08 转 Alphabet 首席科学家 & GDM 主席）→ **Kavukcuoglu**（SVP 全面接管 GDM 日常前沿研发、Gemini 与产品）；Shazeer / Vinyals（Gemini 掌舵）；Kohli（VP of Research） | Gemini 前沿基座、递归自改进与 Coding Agent 追赶；科学算法与代码演化谱系（`FunSearch`、`AlphaEvolve`、`Google-ERA`、`AutoHarness`） | [Foundation-Models](./Agent/Foundation-Models/)、[RSI](./Agent/RSI/) |
| **Tomas Pfister & Chen-Yu Lee** | **Google Cloud AI Research**（Head of AI Research / Principal Scientist & Director） | **全球 Agent Harness RSI 最高产团队**：体系化推进 `ReasoningBank`（`2509.25140`）、`RRSI`（`2609.24972`）、`Harness²`（`2610.14224`）、`Harmony Harness`（`2610.15150`）、`SIM`（`2611.18856`）、`GUARD`（`2611.23476`） | [RSI](./Agent/RSI/)、[Harness](./Agent/Harness/) |
| **Jakub Pachocki & Mark Chen** | **OpenAI**：Chief Scientist（Pachocki）& Chief Research Officer（Mark Chen） | 前沿能力阈值（*Perplexity and Intelligence*）、自主科研实习生（Research Interns）与 Codex 加速研发 | [Foundation-Models](./Agent/Foundation-Models/)、[Evaluation-Benchmark](./Agent/Evaluation-Benchmark/) |
| **Jared Kaplan & Sam McCandlish & Boris Cherny & Barry Zhang** | **Anthropic**：CSO（Kaplan）、Chief Architect（McCandlish）、Interpretability（Chris Olah）、Claude Code 负责人（**Boris Cherny**）、Agent Skills 推动者（**Barry Zhang**） | 极简原生 Coding Harness（`Claude Code` 万级子代理与自我改进工作流）、`Agent Skills` 开放标准、可解释性与安全扩展门控 | [Harness](./Agent/Harness/)、[Foundation-Models](./Agent/Foundation-Models/) |
| **David Ha & Jeff Clune & Robert Tjarko Lange** | **Sakana AI**（& UBC / Vector 开放式演化谱系） | 自修改代码代理与开源程序演化：`ADAS`、`DGM`、`ShinkaEvolve`、`Hyperagents`、`RHI`、`MASS` | [RSI](./Agent/RSI/) |
| **Chong Luo & Yuqing Yang** | **Microsoft Research（AgentOpt / MSRA 极简 Harness 线）** | **把 Bitter Lesson 贯彻到 Agent Harness**：`Freehand`（`2612.02442`，200 词 + 单 Bash + 自编记忆 + Meter 击败三大原生 CLI）、`AGL-SKILL`（`2611.31794`）、`EnvOpt`（`2611.41901`）、`Self-HPO`（`2610.22791`） | [Harness](./Agent/Harness/)、[RSI](./Agent/RSI/) |

### 0.3 2026 关键人事异动避坑备忘（截至 2026-12-04）

| 时间 | 人物 | 实际去向 / 职务变化 | 检索与标记避坑 |
|---|---|---|---|
| **2025-08** | 冯佳时（Jiashi Feng） | 离开字节 Seed 视觉基础研究 → 2025 底加盟**腾讯 AGI 研究中心**任多模态负责人 | 2026 新论文不再归入字节 Seed |
| **2026-03** | 林俊旸（Junyang Lin） | 卸任阿里 **Qwen** 技术负责人（周靖人短暂代管后，2026-09 由**刘大一恒**接任 Qwen LLM 负责人） | 追踪当前 Qwen 路线优先看**刘大一恒**与**周靖人**（AI 未来研究院） |
| **2026-04** | 郭达雅（Daya Guo） | 离开 DeepSeek（V3/R1 核心作者）→ 加盟**字节跳动 Seed**（Agent / 代码 / RL 方向） | 新一代字节 Seed Agent/RL 工作需重点关注其团队署名 |
| **2026 中** | 胡瀚（Han Hu） | 离开腾讯混元多模态 → 投身**具身智能**创业（`PhoneHarness` `2606.14832` 为其在混元主导的代表收官作之一）；混元多模态由**田永龙**接棒 | 具身方向可顺带追踪其新动态，混元多模态主线看田永龙 |
| **2026-08** | Demis Hassabis / Koray Kavukcuoglu | Hassabis 转任 Alphabet 首席科学家 & GDM 主席 → **Koray Kavukcuoglu** 接管 GDM 日常前沿研发与 Gemini | 追踪 Gemini/GDM 战术风向标看 Kavukcuoglu 与 Shazeer/Vinyals |
| **2026 下半年** | 周畅（Chang Zhou / 花名时光） | 离开字节 Seed 多模态生成线 → 转向 **Physical AI** 方向创业 | 字节 Seed 视觉/世界模型工作需核查作者署名时间点 |
| **2026-10** | 黄文灏（Wenhao Huang） | 离开字节 Seed（原评测 Evals 与规划负责人）→ 离职创业 | 评测路线已随 Seed 2026-08/10 架构重组调整 |

---

## 1. Agent 领域（Harness、自进化、工具安全与评测）

| 学者 / 团队 | 机构与实验室 | 代表方向与生态 | 与本仓库对应目录 |
|---|---|---|---|
| **Graham Neubig** | CMU · **NeuLab** | `OpenHands` 开源 Coding Agent、SWE/真实环境评测与轨迹归因 | [Agent/Harness](./Agent/Harness/)、[Agent/Evaluation](./Agent/Evaluation-Benchmark/) |
| **Omar Khattab** | MIT · **OASYS Lab** | `DSPy`、`ColBERT`、程序化编译优化 Agent 工作流（`GEPA` 一系） | [Agent/RSI](./Agent/RSI/) |
| **Dawn Song（宋晓冬）** | UC Berkeley · **BAIR / RDI** | Agent 沙盒防逃逸、Reward Hacking 防护与 Agentic RL 验证 | [Agent/Evaluation](./Agent/Evaluation-Benchmark/)、[Agent/RSI](./Agent/RSI/) |
| **Joseph Gonzalez** | UC Berkeley · **BAIR / Sky** | 可扩展工具调用 Agent 与函数调用基准 | [Agent/](./Agent/) |

## 2. Infra 领域（算法-系统-硬件协同与推理加速）

| 学者 / 团队 | 机构与实验室 | 代表方向与生态 | 与本仓库对应目录 |
|---|---|---|---|
| **韩松（Song Han，锚点）** | MIT · **HAN Lab** / NVIDIA | `AWQ`、`SVDQuant`、`StreamingLLM`、高效多模态与视觉推理加速 | [MLLM-Token-Compression](./MLLM-Token-Compression/)、[Agent/Harness](./Agent/Harness/) |
| **Ion Stoica & Matei Zaharia & Joseph Gonzalez** | UC Berkeley · **Sky Computing Lab** *(与 BAIR 打通)* | 推理/Agentic RL 调度、**ADRS（AI 自动优化系统）**、跨硬件算子加速 | [Agent/RSI](./Agent/RSI/)、[Agent/Evaluation](./Agent/Evaluation-Benchmark/) |
| **Tri Dao** | Princeton · **Dao AI Lab** / Together AI | `FlashAttention`、`Mamba` 状态空间架构与 GPU 低延迟内核 | [MLLM-Token-Compression](./MLLM-Token-Compression/) |
| **Christopher Ré** | Stanford · **Hazy Research** | `ThunderKittens` GPU 内核原语、后自回归新架构 | [Agent/Harness](./Agent/Harness/) |
| **Tianqi Chen（陈天奇）** | CMU · **Catalyst Group** / NVIDIA | `TVM`、`MLC-LLM`、量化编译与异构后端部署 | [MLLM-Token-Compression](./MLLM-Token-Compression/) |

## 3. Model 领域（World Model、4D 空间智能、具身 VLA 与底层表征）

| 学者 / 团队 | 机构与实验室 | 代表方向与生态 | 与本仓库对应目录 |
|---|---|---|---|
| **Fei-Fei Li（李飞飞）& Jiajun Wu（吴佳俊）** *(含 Guibas / Wetzstein 等)* | Stanford · **SVL** *(& World Labs)* | 空间智能、3D 物理推理、场景生成与具身仿真 | [Robotic/VLA-WM](./Robotic/VLA-WM/)、[Robotic/VLA-RTC](./Robotic/VLA-RTC/) |
| **Sergey Levine & Pieter Abbeel** | UC Berkeley · **BAIR / RAIL** *(& Physical Intelligence)* | 具身基础模型、深度强化学习与真机控制 | [Robotic/VLA-WM](./Robotic/VLA-WM/)、[Agent/Foundation-Models](./Agent/Foundation-Models/) |
| **Angjoo Kanazawa & Alexei Efros & Trevor Darrell** | UC Berkeley · **BAIR** | 4D 动态重建、视觉自监督与 Test-Time Training 源头 | [Robotic/VLA-WM](./Robotic/VLA-WM/)、[Agent/Memory](./Agent/Memory/) |
| **Chelsea Finn & Shuran Song（宋舒然）** | Stanford · **IRIS Lab** *(PI)* / **REALab** | 真机多模态 VLA、`Diffusion Policy` 与操作泛化 | [Robotic/VLA-WM](./Robotic/VLA-WM/)、[Robotic/VLA-RTC](./Robotic/VLA-RTC/) |
| **Yilun Du（杜一伦）** | Harvard · **Embodied Minds Lab / Kempner** | 可组合生成、`UniPi` 视频世界模型与规划决策 | [Robotic/VLA-WM](./Robotic/VLA-WM/) |
| **Kaiming He（何恺明）& Saining Xie（谢赛宁）** | MIT **CSAIL** *(GDM)* & NYU *(**AMI Labs**)* | 基础视觉表征、扩散/自监督架构风向标 | [Robotic/VLA-WM](./Robotic/VLA-WM/) |
| **Qianqian Wang（王倩倩）** *(新锐 PI)* | Harvard · **SEAS / Kempner** *(出自 BAIR)* | 动态 **4D 场景重建**（*Shape of Motion* 一系） | [Robotic/VLA-WM](./Robotic/VLA-WM/) |
| **Paul Pu Liang（梁朴）** *(新锐 PI)* | MIT · **Media Lab / EECS** *(Multisensory Intelligence)* | 多感官与多模态融合理论 | [MLLM-Token-Compression](./MLLM-Token-Compression/) |

## 4. Post-Training / RL 配方补盲

| 学者 / 团队 | 机构与实验室 | 代表方向与生态 | 与本仓库对应目录 |
|---|---|---|---|
| **Aviral Kumar** | CMU | 离线/在线 RL 理论、测试时自我纠错（`SCoRe` 一系） | [Agent/Foundation-Models](./Agent/Foundation-Models/)、[Agent/Evaluation](./Agent/Evaluation-Benchmark/) |
| **Danqi Chen（陈丹琪）** | Princeton · **Princeton NLP** *(Thinking Machines Lab)* | 长上下文检索、推理数据配比 | [Agent/Memory](./Agent/Memory/) |
