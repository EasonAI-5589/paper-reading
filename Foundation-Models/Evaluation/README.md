# Foundation-Models / Evaluation（底座能力、上下文学习与长上下文评测）

本目录收录**面向基础模型本身（Foundation Models）的核心能力评测基准、防污染测试方法论与 Rubric 设计**，刻意将**「不带工具循环的底座原生能力评测」**与上层 Agent / 具身系统评测解耦（共 **2 篇**）：

- **Pretrain-Free 上下文即时学习（Context Learning）**：以 `CL-bench`（及 `CL-bench Life`）为代表，剥离预训练记忆检查模型从陌生/杂乱上下文现场习得新规则与新知识的上限；
- **反人工插针真实长文推理与证据追踪**：以 `WildTrace` 为代表，用 Source-First 文档内生因果链替代传统 Needle-in-a-Haystack，消除分布伪像与记忆污染。

## 三层评测边界对照表

为避免所有 benchmark 堆在同一目录，本仓库按**被测对象与闭环层级**严格拆分评测归属：

| 层级 | 目录 | 测什么 / 收录标准 | 不收什么 |
|---|---|---|---|
| **1. 基础模型层评测** | **本目录** [`Foundation-Models/Evaluation/`](./) | 单轮 / 上下文内底座原生能力：**长上下文真实推理、Context Learning（预训练外新规则即时学习）、模态能力、防污染与统计效度审计** | 需要外接工具循环、环境状态变更或持久记忆库的系统评测 |
| **2. Agent 系统层评测** | [`Agent/Evaluation-Benchmark/`](../../Agent/Evaluation-Benchmark/) | **通用 Agent 闭环基准与审计**：代码仓库/终端/Web/CUA 交互、Skills 净收益（`SkillsBench`）、长程工作流及 `Harness Tax` 归因审计 | 纯底座长文本/ICL 基准（进本目录）；垂直生医/金融专属基准（进 [Agent/Domain-Agent](../../Agent/Domain-Agent/)） |
| **3. 具身智能层评测** | [`Embodied-AI/`](../../Embodied-AI/) | 物理世界交互与机器人闭环基准：`RoboDojo`、`Embodied Arena`、`EmbodiedCLBench`、`EmbodiedMemory-Bench` 及 `RSIJudge` / `Embodied-Progress-Meta-Analysis` 等具身裁判审计 | 纯数字网页/桌面 CUA 与通用编码基准 |

## 已收录论文（2 篇）

| 标题 | 发布 | 机构 | 核心评测机制与关键发现 | 状态 |
|---|---|---|---|---|
| ⭐ [CL-bench](./%5BArxiv%202602.03587%5D%20CL-bench%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E5%A4%8D%E6%97%A6%29%20%E2%AD%90/) | arXiv 2602.03587 / `2604.27043` | **Tencent Hunyuan** / 复旦 NLP | **剥离预训练记忆测上下文现场学习**（500 上下文 / 1,899 题 / 31,607 Rubric；含杂乱日常场景 `CL-bench Life`）：10 个前沿模型均分仅 **17.2%**（生活版 **13.8%**），揭示纯粹“读懂新规则”仍是底座硬伤 | 基础收录 |
| ⭐ [WildTrace](./%5BArxiv%202607.09328%5D%20WildTrace%20%28%E9%98%BF%E9%87%8CQwen-%E6%B8%AF%E7%A7%91%E5%A4%A7%29%20%E2%AD%90/) | arXiv 2607.09328 (2026-07) | **Alibaba Qwen** / HKUST | **反人工插针自然长文证据追踪**：在 214 篇真实长文档上用 **Source-First** 构造 7 类因果证据几何链与线索必要性消融门控（481 任务），消除 NIAH 分布伪像 | 基础收录 |

## 跨层关联

- `CL-bench` 测出的底座现场学习上限（~14%–24%）解释了为什么上层必须配合 [Agent/Skills](../../Agent/Skills/)、[Agent/Harness](../../Agent/Harness-RSI/) 与 [AgentIF](../../Agent/Evaluation-Benchmark/%5BNeurIPS%202025%20Spotlight%5D%20AgentIF%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/) 的硬契约校验；
- `WildTrace` 为 [Qwen3.8-Next-Arch](../LLM/%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/)、[DeepSeek-V4](../LLM/%5BArxiv%202606.19348%20TR%5D%20DeepSeek-V4%20%28DeepSeek%29%20%E2%AD%90/) 等百万窗底座及 [Agent/Memory](../../Agent/Memory/) 提供真实阅读能力标尺。
