# 垂直领域智能体（Domain Agent）

本目录统一收录 **面向特定专业垂直领域的 Agent 系统**（2026-12-03 由原 `Research-Agent`、`Bio-Agent`、`Finance-Agent` 合并归拢，论文目录名保持不变）：

- **自主科研与科学发现（Research）**：科研构想、领域文献知识压缩与端到端科研闭环；
- **生物医学（Bio）**：通用生物医学 Agent、工具/数据库/软件环境与生物图像分析助手；
- **金融决策与链上操作（Finance & Web3）**：金融交易决策 Agent 与链上端到端操作框架。

> 跨领域评测基准见 [Evaluation-Benchmark](../Evaluation-Benchmark/)；多智能体社会/宏观/金融市场仿真见 [Economic-World-Model](../Economic-World-Model/)；通用运行框架与上下文工程见 [Harness](../Harness/)。

## 1. 自主科研与科学发现（1 篇）

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| [InsightPro](./%5BArxiv%202611.40962%5D%20InsightPro%20%28%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) | arXiv 2611.40962 (2026-11) | Navers Lab, Einsia.AI / Tsinghua | 将 256,227 篇十年 AI 论文离线压缩为 856 域的 `insights`（53,301）与 `problems`（51,858），单域 ~116k tokens（约 137× 体积压缩），使 1M 窗口容 ~8 完整域；38 域×5 模型领先 9 基线，37 域历史重建机制命中率近翻倍 | 已通读（含红框图解） |

## 2. 生物医学（3 篇）

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| ⭐ [Biomni](./%5BScience%202026%5D%20Biomni%20%28Stanford-Harvard%29%20%E2%9C%85%E2%AD%90/) | Science 2026（bioRxiv 2025-06，88 页手稿） | **Stanford** / **Harvard** / Arc Institute 等 | 通用生物医学 Agent：`Biomni-E1`（`150` 工具、`105` 软件、`59` 库［附表实列 `31` 库查询 + `63` 数据湖］）+ `Biomni-A1`（LLM 索引检索 + `[ ]` 清单规划 + Python/R/Bash `CodeAct`）；LAB-Bench DbQA `74.4%`、SeqQA `81.9%`、HLE `17.3%`，含湿实验 `B2M` 克隆验证及附表口径审计 | 已通读（含全图与红框图解） |
| [Agentic-J](./%5BArxiv%202606.02080%5D%20Agentic-J/) | arXiv 2606.02080 (2026-06) | ISAS Dortmund (AMBIOM) 等 | 面向 ImageJ/Fiji 的容器化多智能体助手，子智能体分管插件、代码、调试、质检和统计，产出可复现的项目结构 | 基础收录（只读摘要） |
| [CopilotJ](./%5BNature%20Methods%202026%5D%20CopilotJ%20%28%E6%B8%AF%E7%90%86%E5%B7%A5%29/) | Nature Methods 2026 | PolyU / GDIIST 等 | 对话式多智能体生物图像分析系统，代码 `neurogeom/CopilotJ` | 基础收录（只有元数据） |

## 3. 金融与链上操作（4 篇）

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| [FinMem](./%5BarXiv%202311.13743%5D%20FinMem/) | arXiv 2311.13743 | Stevens Institute of Technology | 分层记忆与角色设计的 LLM 交易 Agent | 基础收录 |
| [FinAgent](./%5BarXiv%202402.18485%5D%20FinAgent%20%28NTU-NUS-%E6%B5%99%E5%A4%A7%29/) | arXiv 2402.18485 | NTU / NUS / ZJU / SMU | 多模态、工具增强的金融交易 Agent，双层反思 + 多样化记忆检索 | 基础收录 |
| ⭐ [Eliza](./%5BarXiv%202501.06781%5D%20Eliza%20%28MIT%29%20%E2%9C%85%E2%AD%90/) | arXiv 2501.06781 | Eliza Labs / **MIT** 等 | Web3 友好的 AI Agent 操作系统 | 已批读 |
| [Web3Agent](./%5BACM%20TWEB%202026%5D%20Web3Agent%20%E2%9C%85/) | ACM TWEB 2026 | 对外经贸 / 庆应义塾大学 | LLM Agent 端到端链上操作，六模块流水线 + 领域专用 RAG，94.1% Query SR / 80.3% Op SR | 已批读 |

## 跨子方向关联

- 与 [Memory](../Memory/) 相关：InsightPro 的「按研究对象跨论文归并、保留适用/失败边界与冲突双方、源论文降级为溯源指针」本质是面向科研推理的离线结构化外部记忆。
- 与 [Harness](../Harness/) 相关：Biomni 的资源清单、大模型检索与代码执行是一套典型领域 Harness；InsightPro 聚焦 1M 窗口下的知识密度优化。
- 与 [RSI](../RSI/) 相关：[Google-ERA](../RSI/%5BNature%202026%5D%20Google-ERA%20%28DeepMind-Harvard-MIT%29%20%E2%9C%85%E2%AD%90/)（*Nature* 2026）与 [TTT-Discover](../RSI/%5BArxiv%202601.16175%5D%20TTT-Discover%20%28Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/)（`arXiv:2601.16175`）将“自动写科研代码 + 文献思路重组 / 单题测试时强化学习”落地到单细胞批整合/去噪、流行病学预测、全脑神经建模、GPU 算子等垂直科学问题，和本目录偏重“文献梳理/工作流编排”的 `InsightPro` / `Biomni` 形成互补。
