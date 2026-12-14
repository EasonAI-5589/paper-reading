# 垂直领域智能体（Domain Agent）

本目录统一收录 **面向特定专业垂直领域的 Agent 系统及其专属领域评测基准**（2026-12-05 按垂直领域拆分为 `./Bio-Science/` 与 `./Finance/` 两个二级子目录；通用 AI 科研文献上下文浓缩工作流 `InsightPro` 已迁入 [Harness](../Harness-RSI/)）：

- **[Bio-Science](./Bio-Science/)（生物医学与自然科学，5 篇）**：通用生物医学 Agent、生物图像助手，以及自然科学科研评测基准 `NatureBench` 与 `Terminal-Bench-Science 0.1`；
- **[Finance](./Finance/)（金融投研与链上操作，9 篇）**：金融交易决策 Agent、链上 Web3 操作框架与投研/金融自进化专属评测基准。

> 通用跨领域评测基准与归因审计见 [Evaluation-Benchmark](../Evaluation-Benchmark/)；多智能体社会/宏观/金融市场仿真见 [Economic-World-Model](../Economic-World-Model/)；通用运行框架与上下文工程（含 `InsightPro`）见 [Harness](../Harness-RSI/)。

## 1. Bio-Science：生物医学与自然科学（5 篇，目录 `./Bio-Science/`）

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| ⭐ [Biomni](./Bio-Science/%5BScience%202026%5D%20Biomni%20%28Stanford-Harvard%29%20%E2%9C%85%E2%AD%90/) | Science 2026（bioRxiv 2025-06，88 页手稿） | **Stanford** / **Harvard** / Arc Institute 等 | 通用生物医学 Agent：`Biomni-E1`（`150` 工具、`105` 软件、`59` 库［附表实列 `31` 库查询 + `63` 数据湖］）+ `Biomni-A1`（LLM 索引检索 + `[ ]` 清单规划 + Python/R/Bash `CodeAct`）；LAB-Bench DbQA `74.4%`、SeqQA `81.9%`、HLE `17.3%`，含湿实验 `B2M` 克隆验证及附表口径审计 | 已通读（含全图与红框图解） |
| ⭐ [NatureBench](./Bio-Science/%5BArxiv%202606.24530%5D%20NatureBench%20%28%E6%B8%85%E5%8D%8E-Harvard%29%20%E2%9C%85%E2%AD%90/) | arXiv 2606.24530 | 清华 / Frontis.AI / PKU / **Harvard** | **自然科学与生医发现基准**：`NatureGym` 从 ~5,500 篇 *Nature* 子刊提炼 90 道容器化 SOTA 超越题（333 实例：80% 为生医+分子、20% 物理/关系推理；去源方法防火墙 + `Reproduce` 双模校准）；最强 `Claude Opus 4.7` 仅 `17.8%` Surpass-SOTA、`47.8%` Match-SOTA | 已通读（含全图与红框图解） |
| ⭐ [Terminal-Bench-Science 0.1](./Bio-Science/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Science-0.1%20%28Stanford-Laude%29%20%E2%AD%90/) | Harbor TR 2026-08 (`v0.1.0`) | **Stanford** / Laude / Allen Institute / Ai2 等 | **【官方衍生 · 自然科学科研工作流基准】**：从 920 提案严选 70 题（生/物/地/数/工 5 域）；`Claude Opus 5` `30.0%`、`GPT-5.6 Sol` `22.4%`、`Claude Fable 5` `21.4%`、开源最强 `GLM 5.3` `8.1%` | 基础收录 |
| [Agentic-J](./Bio-Science/%5BArxiv%202606.02080%5D%20Agentic-J/) | arXiv 2606.02080 (2026-06) | ISAS Dortmund (AMBIOM) 等 | 面向 ImageJ/Fiji 的容器化多智能体助手，子智能体分管插件、代码、调试、质检和统计，产出可复现的项目结构 | 基础收录（只读摘要） |
| [CopilotJ](./Bio-Science/%5BNature%20Methods%202026%5D%20CopilotJ%20%28%E6%B8%AF%E7%90%86%E5%B7%A5%29/) | Nature Methods 2026 | PolyU / GDIIST 等 | 对话式多智能体生物图像分析系统，代码 `neurogeom/CopilotJ` | 基础收录（只有元数据） |

## 2. Finance：金融投研与链上操作（9 篇，目录 `./Finance/`）

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| [FinMem](./Finance/%5BarXiv%202311.13743%5D%20FinMem/) | arXiv 2311.13743 | Stevens Institute of Technology | 分层记忆与角色设计的 LLM 交易 Agent | 基础收录 |
| [FinAgent](./Finance/%5BarXiv%202402.18485%5D%20FinAgent%20%28NTU-NUS-%E6%B5%99%E5%A4%A7%29/) | arXiv 2402.18485 | NTU / NUS / ZJU / SMU | 多模态、工具增强的金融交易 Agent，双层反思 + 多样化记忆检索 | 基础收录 |
| ⭐ [Eliza](./Finance/%5BarXiv%202501.06781%5D%20Eliza%20%28MIT%29%20%E2%9C%85%E2%AD%90/) | arXiv 2501.06781 | Eliza Labs / **MIT** 等 | Web3 友好的 AI Agent 操作系统 | 已批读 |
| [Web3Agent](./Finance/%5BACM%20TWEB%202026%5D%20Web3Agent%20%E2%9C%85/) | ACM TWEB 2026 | 对外经贸 / 庆应义塾大学 | LLM Agent 端到端链上操作，六模块流水线 + 领域专用 RAG，94.1% Query SR / 80.3% Op SR | 已批读 |
| ⭐ [FinEvo-Bench](./Finance/%5BArxiv%202608.06144%5D%20FinEvo-Bench%20%28%E5%8C%97%E8%88%AA-%E9%98%BF%E9%87%8CQwen%29%20%E2%9C%85%E2%AD%90/) | arXiv 2608.06144 | 北航 / **Alibaba Qwen** DianJin | **金融纵向自进化基准**：6 金融领域 × 20 场景 × 120 开放式多文件题；Skill-only 胜无约束 Memory+Skills，诊断反馈胜完整参考答案 | 已通读（含红框图解） |
| ⭐ [BigFinanceBench](./Finance/%5BArxiv%202606.03829%5D%20BigFinanceBench%20%28OpenAI%29%20%E2%AD%90/) | arXiv 2606.03829 | Rogo / **OpenAI** | **从业者金融研究基准**：928 道投行/买方研究题（15,656 条 Rubric）；榜首仅 `58.8%`，差距主要在检索与口径定义 | 基础收录 |
| [ATLAS-Finance](./Finance/%5BArxiv%202611.22085%5D%20ATLAS-Finance%20%E2%9C%85/) | arXiv 2611.22085 | Handshake AI | **模拟投行长程建模基准**：13 模拟投行工作区 100 道长程建模题 + 14,280 条 Rubric；最强 `Pass@1` 仅 `10.7%`，`53.8%` 为金融逻辑错误；信息一次给全可涨 +7.5～+11.8 分，Python 影子模型与 Excel 同错致 13/13 自检全过 | 已通读 |
| [FrontierFinance](./Finance/%5BArxiv%202608.11683%20TR%5D%20FrontierFinance/) | arXiv 2608.11683 | Samaya AI | **公开开放域投研基准**：220 题 / 11,543 条溯源 Rubric 的全公开开放域投研工作流基准 | 基础收录 |
| [Finance-Last-Exam](./Finance/%5BArxiv%202612.10511%20TR%5D%20Finance-Last-Exam%20%28MiniMax%29%20%E2%9C%85/) | arXiv 2612.10511 (TR) | **MiniMax** | **MD 级硬门禁长程金融工作流基准**：5 垂类 28 题（至多 587 污染文件）+ 1,346 细则含 89 条硬红线门禁；Brief 无门禁 `49.8` → 硬门禁 `27.6`（`0/8 ≥ 40`），Mechanical vs. Judgment 剪刀差 `+10.5 pp`；三家族裁判净自偏好压至 `≤ 0.41 pp` | 已通读（含全图与红框图解） |

## 跨子方向关联

- 与 [Harness](../Harness-RSI/) 相关：Biomni 的资源清单、大模型检索与代码执行是一套典型垂直领域 Harness；通用 AI 科研文献上下文浓缩与构想框架 [InsightPro](../Harness-RSI/%5BArxiv%202611.40962%5D%20InsightPro%20%28%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) 已归入 `Harness/`。
- 与 [Evaluation-Benchmark](../Evaluation-Benchmark/) 相关：通用软件工程、终端命令与技能/记忆评测基准留在 `Evaluation-Benchmark/`，本目录则将垂直领域专属的 `NatureBench`、Terminal-Bench 官方科研分支 [Terminal-Bench-Science 0.1](./Bio-Science/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Science-0.1%20%28Stanford-Laude%29%20%E2%AD%90/)（归属 [Terminal-Bench 官方家族](../Evaluation-Benchmark/README.md)）与 5 篇金融基准同系统并置对照。
- 与 [RSI](../Harness-RSI/) 相关：[Google-ERA](../Harness-RSI/%5BNature%202026%5D%20Google-ERA%20%28DeepMind-Harvard-MIT%29%20%E2%9C%85%E2%AD%90/)（*Nature* 2026）与 [TTT-Discover](../Harness-RSI/%5BArxiv%202601.16175%5D%20TTT-Discover%20%28Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/)（`arXiv:2601.16175`）将“自动写科研代码 + 文献思路重组 / 单题测试时强化学习”落地到单细胞批整合/去噪、流行病学预测、全脑神经建模、GPU 算子等垂直科学问题，与 `Bio-Science/` 的 `Biomni` / `NatureBench` 形成互补。
