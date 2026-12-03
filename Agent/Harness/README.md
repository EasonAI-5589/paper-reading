# 上下文工程与 Agent 运行框架（Agent Harness）

本目录收录 **Agent 运行时架构、上下文工程与可执行反馈控制（Agent Harness）** 的代表性研究，重点关注「如何不改大模型权重，通过运行时上下文管理、类型化算子与执行期校验拦截静态/静默失效并优化算力–精度前沿」。

## 已收录论文

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| [RADAR](./%5BArxiv%202609.32528%5D%20RADAR/) | arXiv 2609.32528 (2026-09) | Independent / Purdue | **可审计数据分析运行时**：审计 `DS-STAR` 580 条零分运行发现 **405 例（69.8%）** 为“代码跑通却交出看似合理错数”的静默错误；以保真证据探索 + 8 类类型化算子 + 运行时冲突校验/有界修复，在 1,054 题上将静默错误降至 `289` 例（`-28.6%`）、未交付降至 `24` 例（`-71.4%`） | 已通读（含红框图解） |
| [Letting Models Manage Their Own Context](./%5BArxiv%202611.34147%5D%20Letting%20Models%20Manage%20Their%20Own%20Context/) | arXiv 2611.34147 (2026-11) | NVIDIA | **自主上下文压缩实证**：在 NOOA 框架内对照「框架固定规则 vs 模型自己调 `collapse` API」在 `8K–512K` 预算下的表现；`GPT-6.1 Sol` 在 32K 预算从 `21% → 56%`，`Claude Opus 5.5` 几乎不用 API 在紧预算反降，后缀 KV 复用每次请求再省 `4–15%` prefill | 已通读（含红框图解） |

## 跨子方向关联

- 与 [Evaluation-Benchmark](../Evaluation-Benchmark/) 强相关：`AgenticRL-Bench` 对比 `Terminus-2` 与 `mini-swe-agent` 在开放式 RL 任务上的单步效率剪刀差（`743s` vs `223s`）；`Harbor-Index` 定量拆分模型与 Harness 方差占比（`0.451` vs `0.087`，`5.2×`）并揭示开源权重模型在统一 `Terminus-2` 下反而打败高定价 `Claude Code`。
- 与 [Skill-Evolution](../Skill-Evolution/) 强相关：`RADAR` 通过运行时硬校验让错误“响亮失败”，对应了无机械门控的自进化/记忆环容易因未报错或误报完成而吸收坏改动的痛点（对照 [GUARD](../Skill-Evolution/%5BArxiv%202611.23476%5D%20GUARD/)、[RRSI](../Skill-Evolution/%5BArxiv%202609.24972%5D%20RRSI/)）。
