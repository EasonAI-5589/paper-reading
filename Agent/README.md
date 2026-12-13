# Agent 主线地图

Agent 是本仓库的核心长期主线之一，与顶层的 [Foundation-Models](../Foundation-Models/)（5 子方向：大厂 LLM/Agentic 底座与架构、视频、物理世界模型、Infra 与底座 Evaluation）和 [Embodied-AI](../Embodied-AI/) 并列，按 8 个清晰子方向归类。各子方向的篇数和批读深度跑 `python3 scripts/repo_status.py` 现查。

## 子方向（8 个）

| 子方向 | 收什么 | 不收什么 |
|---|---|---|
| [Multi-Agent](./Multi-Agent/) | 通用多智能体编排、任务派发、动态拓扑、异构路由、多轮协同与上下文/跨会话/记忆管理 | 以 `SKILL.md` 为主角的工作进 `Skills/`；单代理 Harness 与全仓 RSI 进 `Harness-RSI/`；纯记忆系统进 `Memory/`；社会经济市场仿真进 `Economic-World-Model/` |
| [Skills](./Skills/) | Agent Skills（`SKILL.md` / 过程知识包）的文本优化、RL 协同演化、生命周期退化治理、超图/分组检索、Subagent 执行对比、组合编排及消费实证审计 | 以“记忆写入/检索”为主体的认知记忆技能进 `Memory/`；纯评测基准本体与审计（`SkillsBench` / 审计）进 `Evaluation-Benchmark/`；跨全仓源码级自改进与运行时框架进 `Harness-RSI/` |
| [Harness-RSI](./Harness-RSI/) | **Harness & RSI** 全谱系：静态/运行时 Harness 设计、上下文工程（折叠/压缩、KV 复用，含 `InsightPro`）、组件解剖与执行期防静默错误校验；以及递归自我改进（RSI）综述与元审计、代码/算法演化（AlphaEvolve 系）、自指元改进、冻结权重 Harness 自改进、Harness×权重协同演化与验证器共演化/防退化门控 | 以 `SKILL.md` 等外部可组合技能包为主角的工作进 `Skills/`；CUA/浏览器/Shadow API 动作接口专题进 `Tool-Use/`；纯记忆存取进 `Memory/` |
| [Memory](./Memory/) | Agent 记忆系统全谱系：外置/架构记忆（含将记忆读写操作技能化的 `MemSkill`、`AutoMem`）、参数化记忆与 TTT（Fast Weights）、隐式空间（Latent）记忆与推理 | 大厂通用底座架构技术报告进顶层 [Foundation-Models](../Foundation-Models/)；通用工作流/可执行技能包进化与检索进 `Skills/` |
| [Tool-Use](./Tool-Use/) | Computer-Use Agent（CUA）、Browser Agent、GUI vs CLI / Shadow API 接口选型、混合接口协同与写边界事务/投机加速 | 通用 Web/CUA 排行榜与混合任务评测进 `Evaluation-Benchmark/`；通用终端/移动端运行时控制流与 Harness 自演化进 `Harness-RSI/` |
| [Evaluation-Benchmark](./Evaluation-Benchmark/) | 通用 Agent 任务与模拟环境基准（Benchmark，含 `SkillsBench`、`SkillsBench-Audit`、`Skill-Uptake-Audit` 与网页/GUI+CLI 混合长程）、评测协议、失败归因与 Harness Tax 审计 | 垂直生医/金融专属基准进 `Domain-Agent/` 对应子目录；上下文工程、运行时框架与自演化系统进 `Harness-RSI/`；技能演化/优化/检索系统进 `Skills/` |
| [Domain-Agent](./Domain-Agent/) | 垂直专业领域 Agent 系统及其专属评测基准，按 `./Bio-Science/`（生医与自然科学发现，含 `NatureBench`）与 `./Finance/`（金融投研决策、Web3 与金融专属基准）二级组织 | 通用 AI 科研文献压缩/工作流进 `Harness-RSI/`；通用 Agent 基准进 `Evaluation-Benchmark/`；多智能体市场仿真进 `Economic-World-Model/` |
| [Economic-World-Model](./Economic-World-Model/) | 经济世界模型（EWM）、多智能体社会/宏观/金融市场仿真、机制共演化与 Sim-to-Real 经济数字孪生 | 单 Agent 金融决策与交易进 `Domain-Agent/`；具身物理世界模型进 [Embodied-AI/VLA-WM](../Embodied-AI/VLA-WM/) 与顶层 [Foundation-Models/World-Model](../Foundation-Models/World-Model/) |

一篇论文跨两个子方向时，放进它主要贡献所在的那个，在另一个子方向相关论文的笔记里互相链接。

## 迁移记录

### 2026-12-14 正式启用 `Agent/Multi-Agent/`

- 经 Eason 确认正式启用第 8 个 Agent 子方向 [Agent/Multi-Agent/](./Multi-Agent/)，系统收录多智能体编排、派发、动态拓扑、异构路由、Worktree 并发与跨会话交接相关文献（首批 `23 篇`，并同步补充 `Harness-RSI/` 2 篇、`Evaluation-Benchmark/` 4 篇、`Memory/` 2 篇周边文献）。
- 补充接手、派发与证据更新方向的 24 篇基础卡片。多智能体新增 8 篇，评测与基准新增 10 篇，记忆新增 6 篇。此次补录后分目录分别有 31、65、33 篇。多智能体方向的 MAS-Orchestra、AOrchestra 和 Scaling-Agent-Systems 已做全文精读。
- 补录缓存与复核相关的 6 篇基础卡片。运行框架和上下文工程方向新增 4 篇，Harness 与 RSI 共 77 篇。记忆方向新增 2 篇，共 35 篇。

### 2026-12-12 合并 `Agent/Harness/` 与 `Agent/RSI/` → `Agent/Harness-RSI/`（展示名 `Harness & RSI`）

- 将 `Agent/Harness/`（7 篇静态/运行时 Harness 与上下文工程基线）与 `Agent/RSI/`（63 篇 RSI 与自演化，含 `TIMELINE.md`）平铺合并至 [Agent/Harness-RSI/](./Harness-RSI/)（共 70 篇），在总览 `README.md` 按分节组织，让极简对照底线、组件解剖与动态自改进闭环同处对读；`Agent/` 顶层子方向收紧为 7 个。

### 2026-12-10 三层架构理顺（合并底座 `Agent/`、增设基模 `Infra/` & `Evaluation/`、`Robotic/` → `Embodied-AI/`）

- [Foundation-Models/](../Foundation-Models/) 内合并 `Foundation-Models/Agent/`（6 篇旗舰 TR）→ `LLM/`（20 篇）；新增 `Infra/`（`FlashQLA`、`DSpark` + 原顶层 `MLLM-Token-Compression/` 迁入的 `Token-Compression/`，共 21 篇）与 `Evaluation/`（从 `Evaluation-Benchmark/` 边界切分迁入无工具循环底座基准 `CL-bench`、`WildTrace`，`Evaluation-Benchmark/` 瘦身为 41 篇纯 Agent 闭环基准与审计）。
- 顶层 `Robotic/` 重命名为 [Embodied-AI/](../Embodied-AI/)（含 `VLA-WM/`、`VLA-RTC/`、`Embodied-Agent/`）。

### 2026-12-10 顶层拆分 `Foundation-Models/` 与新建 `Agent/Skills/`

- 将原 `Agent/Foundation-Models/` 升格至仓库顶层 [Foundation-Models/](../Foundation-Models/)，并细分为 `LLM/`（16 篇）、`Agent/`（6 篇，含 `Seed2.0`、`Seed1.8`、`Kimi K3`、`Kimi K2.5`、`GLM-5`、`MiniMax-M2`）、`Video-Generation/`（9 篇）与 `World-Model/`（5 篇，`Cosmos 3`、`Cosmos Interactive Sim`、`Lyra 2.0`、`Qwen-RobotWorld`、`VideoWorld 2`）。
- 新建第 8 个 Agent 子方向 [Skills/](./Skills/)（共 16 篇）：从 `RSI/` 迁出 5 篇纯 Skill 论文（`SkillGen ✅`、`Skill-Infinity`、`AGL-SKILL ⭐`、`SKILLTIDE ⭐`、`When-Skills-Fail-to-Compose`），并批量入库 8 篇 NeurIPS 2026 / arXiv 基础卡片 + 3 篇全景精读（`SkillOpt ✅`、`HyperSkill ✅`、`Subagents-vs-Agent-Skills ✅`）；`SkillsBench` 与 Skill 审计留存 `Evaluation-Benchmark/`、`MemSkill` / `AutoMem` 留存 `Memory/` 并建立双向互链。

### 2026-12-05（下午）`Foundation-Models` 二级拆分与 `Tool-Use` 正式启用

- `Agent/Foundation-Models/` 拆分为 `./LLM/`（22 篇：旗舰语言与全模态底座 + 底层架构）与 `./Video-Generation/`（14 篇：迁入 `Seedance 2.0`/`1.5 Pro`，并新收 NVIDIA `Cosmos 3`/`Cosmos Interactive Sim`/`Lyra 2.0`/`Causal-rCM`、阿里 `Qwen-RobotWorld`/`Wan-Streamer`/`Wan-Move`/`Wan-Weaver` 等过去一年代表作）。
- 从预留位正式启用第 8 个子方向 `Agent/Tool-Use/`（8 篇 CUA/Browser/GUI+CLI 混合工具与写边界系统）；配套在 `Evaluation-Benchmark/` 增收 `WebArena-Pro`、`WeaveBench`、`GUI-Harness-Tax` 及 Qwen 基准 3 篇（总 40 篇），在 `RSI/` 增收 Qwen 环境/轨迹/经验 RL 3 篇（总 60 篇）。

### 2026-12-05（上午）垂直领域（Bio-Science / Finance）二级归拢

- `Agent/Domain-Agent/` 下新建二级子目录 `./Bio-Science/`（4 篇）与 `./Finance/`（8 篇），将垂直领域的 Agent 系统与专属领域评测基准（`NatureBench`、`FinEvo-Bench`、`BigFinanceBench`、`ATLAS-Finance`、`FrontierFinance`）合拢；`Agent/Evaluation-Benchmark/` 瘦身为 34 篇纯通用基准与归因审计。
- 面向通用 AI 科研文献上下文压缩的 `InsightPro` 从 `Agent/Domain-Agent/` 迁入 `Agent/Harness/`（与 `Context-Folding` 等上下文工程并列）。

### 2026-12-03 结构收紧与大类重整（论文目录名均未变）

| 原路径 | 现路径 |
|---|---|
| `Agent/Parametric-Memory/*`、`Agent/Latent-Memory/*` | 合并入 `Agent/Memory/` |
| `Agent/Research-Agent/*`、`Agent/Bio-Agent/*`、`Agent/Finance-Agent/*` | 合并入 `Agent/Domain-Agent/` |
| `Economic-World-Model/` | `Agent/Economic-World-Model/` |
| `Agent/Skill-Evolution/`（拆分重整） | 升级为 `Agent/RSI/`（45 篇，含 4 篇综述/元审计 + 5 大 RSI 方向）；静态组件解剖 `Demystifying-Autoresearch-Harness` 迁入 `Agent/Harness/` |
| *(新建)* | `Agent/Foundation-Models/`（大厂架构级论文与技术报告） |
| `VLA-WM/`、`VLA-RTC/` | 迁入顶层 `Robotic/`（`Robotic/VLA-WM/`、`Robotic/VLA-RTC/`，现 `Embodied-AI/`） |

### 2026-12-02 首批迁入

| 原路径 | 现路径（2026-12-03 最终落位） |
|---|---|
| `Agent-Memory/` | `Agent/Memory/` |
| `Agent-Memory/[Arxiv 2611.34147] Letting Models Manage Their Own Context/` | `Agent/Harness/` |
| `Parametric Memory/`、`Latent Memory/` | `Agent/Memory/` |
| `AI Finance/` 下 FinMem、FinAgent、Eliza、Web3Agent | `Agent/Domain-Agent/` |

Zotero 那边还没跟着改，待办见 [zotero/README.md](../zotero/README.md)。
