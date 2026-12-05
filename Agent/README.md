# Agent 主线地图

Agent 是本仓库与 [Robotic](../Robotic/) 并列的两大长期主线之一：凡是和 Agent 及底层大模型架构相关的论文都收在这里，按 8 个清晰子方向归类。各子方向的篇数和批读深度跑 `python3 scripts/repo_status.py` 现查。

## 子方向（8 个）

| 子方向 | 收什么 | 不收什么 |
|---|---|---|
| [Foundation-Models](./Foundation-Models/) | 近一年大厂旗舰底座的技术报告与底层架构，二级分为 `./LLM/`（语言/全模态底座与注意力/MoE/残差组件）与 `./Video-Generation/`（NVIDIA Cosmos/Lyra/Causal-rCM、阿里 Qwen-RobotWorld/Wan、Seedance、Kling、Vidu 等原生视频与物理世界生成底座） | 纯外置记忆或测试时权重记忆进 Memory；纯运行时框架进 Harness；真机机械臂 VLA 策略进 [Robotic/VLA-WM](../Robotic/VLA-WM/)；具身大脑、具身 Harness / Robot-Use Agent、具身 RSI 与具身 Agent 评测进 [Robotic/Embodied-Agent](../Robotic/Embodied-Agent/) |
| [RSI](./RSI/) | 递归自我改进（RSI）全谱系：综述与元审计、代码/算法演化（AlphaEvolve 系）、自指元改进、冻结权重 Harness/Skill 自改进、Harness×权重协同演化（含可验证环境/轨迹重建）、验证器共演化与防退化门控 | 静态/运行时 Harness 设计与上下文工程进 Harness；纯记忆存取进 Memory |
| [Harness](./Harness/) | Agent 静态/运行时框架、上下文工程（压缩、KV 复用，含通用 AI 科研文献压缩 `InsightPro`）、组件解剖与执行期防静默错误校验 | 动态闭环改写 Harness/Skill/权重的递归自改进进 RSI；CUA/浏览器/Shadow API 动作接口专题进 Tool-Use；纯记忆存储检索进 Memory |
| [Memory](./Memory/) | Agent 记忆系统全谱系：外置/架构记忆、参数化记忆与 TTT（Fast Weights）、隐式空间（Latent）记忆与推理 | 大厂通用底座架构技术报告进 Foundation-Models |
| [Tool-Use](./Tool-Use/) | Computer-Use Agent（CUA）、Browser Agent、GUI vs CLI / Shadow API 接口选型、混合接口协同与写边界事务/投机加速 | 通用 Web/CUA 排行榜与混合任务评测进 Evaluation-Benchmark；通用终端/移动端运行时控制流进 Harness |
| [Evaluation-Benchmark](./Evaluation-Benchmark/) | 通用 Agent 任务与模拟环境基准（Benchmark，含网页/GUI+CLI 混合长程）、评测协议、失败归因与技能转化/Harness Tax 审计（Evaluation） | 垂直生医/金融专属基准进 Domain-Agent 对应子目录；纯上下文与运行时框架进 Harness；纯技能自改进进 RSI |
| [Domain-Agent](./Domain-Agent/) | 垂直专业领域 Agent 系统及其专属评测基准，按 `./Bio-Science/`（生医与自然科学发现，含 `NatureBench`）与 `./Finance/`（金融投研决策、Web3 与金融专属基准）二级组织 | 通用 AI 科研文献压缩/工作流进 Harness；通用 Agent 基准进 Evaluation-Benchmark；多智能体市场仿真进 Economic-World-Model |
| [Economic-World-Model](./Economic-World-Model/) | 经济世界模型（EWM）、多智能体社会/宏观/金融市场仿真、机制共演化与 Sim-to-Real 经济数字孪生 | 单 Agent 金融决策与交易进 Domain-Agent；具身物理世界模型进 [Robotic/VLA-WM](../Robotic/VLA-WM/) |

一篇论文跨两个子方向时，放进它主要贡献所在的那个，在另一个子方向相关论文的笔记里互相链接。

## 还没建的子方向

有了第一篇论文再建目录，建之前先问 Eason：

| 预留名字 | 收什么 |
|---|---|
| `Multi-Agent/` | 通用多智能体协作、分工和通信（面向经济与社会仿真的在 [Economic-World-Model](./Economic-World-Model/)） |

## 迁移记录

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
| `VLA-WM/`、`VLA-RTC/` | 迁入顶层 `Robotic/`（`Robotic/VLA-WM/`、`Robotic/VLA-RTC/`） |

### 2026-12-02 首批迁入

| 原路径 | 现路径（2026-12-03 最终落位） |
|---|---|
| `Agent-Memory/` | `Agent/Memory/` |
| `Agent-Memory/[Arxiv 2611.34147] Letting Models Manage Their Own Context/` | `Agent/Harness/` |
| `Parametric Memory/`、`Latent Memory/` | `Agent/Memory/` |
| `AI Finance/` 下 FinMem、FinAgent、Eliza、Web3Agent | `Agent/Domain-Agent/` |

Zotero 那边还没跟着改，待办见 [zotero/README.md](../zotero/README.md)。
