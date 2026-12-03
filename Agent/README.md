# Agent 主线地图

Agent 是本仓库与 [Robotic](../Robotic/) 并列的两大长期主线之一：凡是和 Agent 及底层大模型架构相关的论文都收在这里，按 7 个清晰子方向归类。各子方向的篇数和批读深度跑 `python3 scripts/repo_status.py` 现查。

## 子方向（7 个）

| 子方向 | 收什么 | 不收什么 |
|---|---|---|
| [Foundation-Models](./Foundation-Models/) | 大厂旗舰底座模型的架构级论文与系统技术报告（如 Kimi、DeepSeek、Qwen、Claude、Gemini 的注意力/MoE/长上下文/Agentic 后训练） | 纯外置记忆或测试时权重记忆进 Memory；纯运行时框架进 Harness |
| [RSI](./RSI/) | 递归自我改进（RSI）全谱系：综述与元审计、代码/算法演化（AlphaEvolve 系）、自指元改进、冻结权重 Harness/Skill 自改进、Harness×权重协同演化、验证器共演化与防退化门控 | 静态/运行时 Harness 设计与上下文工程进 Harness；纯记忆存取进 Memory |
| [Harness](./Harness/) | Agent 静态/运行时框架、上下文工程（压缩、KV 复用）、组件解剖与执行期防静默错误校验 | 动态闭环改写 Harness/Skill/权重的递归自改进进 RSI；纯记忆存储检索进 Memory |
| [Memory](./Memory/) | Agent 记忆系统全谱系：外置/架构记忆、参数化记忆与 TTT（Fast Weights）、隐式空间（Latent）记忆与推理 | 大厂通用底座架构技术报告进 Foundation-Models |
| [Evaluation-Benchmark](./Evaluation-Benchmark/) | Agent 任务与模拟环境基准（Benchmark）、评测协议、失败归因与技能转化审计（Evaluation） | 纯上下文与运行时框架进 Harness；纯技能自改进进 Skill-Evolution |
| [Domain-Agent](./Domain-Agent/) | 垂直专业领域 Agent 系统：自主科研（Research）、生物医学（Bio）、金融决策与链上操作（Finance & Web3） | 通用/金融评测基准进 Evaluation-Benchmark；多智能体市场仿真进 Economic-World-Model |
| [Economic-World-Model](./Economic-World-Model/) | 经济世界模型（EWM）、多智能体社会/宏观/金融市场仿真、机制共演化与 Sim-to-Real 经济数字孪生 | 单 Agent 金融决策与交易进 Domain-Agent；具身物理世界模型进 [Robotic/VLA-WM](../Robotic/VLA-WM/) |

一篇论文跨两个子方向时，放进它主要贡献所在的那个，在另一个子方向相关论文的笔记里互相链接。

## 还没建的子方向

有了第一篇论文再建目录，建之前先问 Eason：

| 预留名字 | 收什么 |
|---|---|
| `Tool-Use/` | 工具调用、函数调用、计算机操作 |
| `Multi-Agent/` | 通用多智能体协作、分工和通信（面向经济与社会仿真的在 [Economic-World-Model](./Economic-World-Model/)） |

## 迁移记录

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
