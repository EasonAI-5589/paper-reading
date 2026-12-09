# 上下文工程与 Agent 运行框架（Agent Harness）

本目录收录 **Agent 静态/运行时架构、上下文工程、组件解剖与可执行反馈控制（Agent Harness）** 的代表性研究，重点关注「如何不改大模型权重，通过运行时上下文管理、类型化算子、组件设计与执行期校验拦截静默失效并优化算力–精度前沿」。

> 边界说明：凡是通过闭环迭代、反思或演化**自动改写** Harness/权重的递归自改进工作统一归入 [Agent/RSI](../RSI/)；围绕 `SKILL.md` / 可复用过程知识包的优化、检索与 Subagent 隔离对比归入 [Agent/Skills](../Skills/)；本目录聚焦**运行框架本身的设计、上下文管理与受控组件解剖**。

## 已收录论文（7 篇）

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| ⭐ [Context-Folding (FoldAgent)](./%5BArxiv%202510.11967%5D%20Context-Folding%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2510.11967 (2025-10) | **ByteDance Seed** 等 | **主动分支折叠上下文 + FoldGRPO**：允许 Agent 程序化派生子轨迹并在完成后 `fold` 折叠过程步骤、仅留结果摘要；在活跃上下文 **缩小 10×** 下打平或超越 ReAct 基线，显著胜静态滚动摘要 | 基础收录 |
| ⭐ [PhoneHarness](./%5BArxiv%202606.14832%5D%20PhoneHarness%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2606.14832 (2026-06) | **Tencent Hunyuan** | **移动端混合动作执行框架与基准**：统一路由 GUI 点击、设备 CLI 与宿主机结构化工具动作（确定性路由 + 有界 GUI 委派 + 可审计轨迹），并按可观测副作用验真，标注集达 `75.0%`（`+12.9 pp`） | 基础收录 |
| [RADAR](./%5BArxiv%202609.32528%5D%20RADAR%20%E2%9C%85/) | arXiv 2609.32528 (2026-09) | Independent / Purdue | **可审计数据分析运行时**：审计 `DS-STAR` 580 条零分运行发现 **405 例（69.8%）** 为“代码跑通却交出看似合理错数”的静默错误；以保真证据探索 + 8 类类型化算子 + 运行时冲突校验/有界修复，在 1,054 题上将静默错误降至 `289` 例（`-28.6%`）、未交付降至 `24` 例（`-71.4%`） | 已通读（含红框图解） |
| [InsightPro](./%5BArxiv%202611.40962%5D%20InsightPro%20%28%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) | arXiv 2611.40962 (2026-11) | Navers Lab, Einsia.AI / Tsinghua | **科研文献上下文浓缩与构想工作流**：离线将 256,227 篇十年 AI 论文压缩为 856 域的 `insights`（53,301）与 `problems`（51,858）（单域 ~116k tokens，约 137× 压缩，1M 窗口容 ~8 域）；38 域×5 模型领先 9 基线，历史重建机制命中率近翻倍 | 已通读（含红框图解） |
| [Demystifying Autoresearch Harness](./%5BArxiv%202611.28244%5D%20Demystifying-Autoresearch-Harness%20%28%E6%B8%AF%E7%A7%91%E5%A4%A7-NTU-NVIDIA%29/) | arXiv 2611.28244 (2026-11) | HKUST / UTokyo / NTU / NVIDIA | **科研 Harness 组件受控解剖**：量化上下文与技能管理组件的独立作用，证明独立实验记录 + Context Folding 胜过摘要，选择性删旧技能（Skill Deletion）胜过合并 | 基础收录 |
| ⭐ [Letting Models Manage Their Own Context](./%5BArxiv%202611.34147%20TR%5D%20Letting%20Models%20Manage%20Their%20Own%20Context%20%28NVIDIA%29%20%E2%9C%85%E2%AD%90/) | arXiv 2611.34147 (2026-11) | NVIDIA | **自主上下文压缩实证**：在 NOOA 框架内对照「框架固定规则 vs 模型自己调 `collapse` API」在 `8K–512K` 预算下的表现；`GPT-6.1 Sol` 在 32K 预算从 `21% → 56%`，`Claude Opus 5.5` 几乎不用 API 在紧预算反降，后缀 KV 复用每次请求再省 `4–15%` prefill | 已通读（含红框图解） |
| ⭐ [Freehand](./%5BArxiv%202612.02442%5D%20Freehand%20%28Microsoft%29%20%E2%AD%90/) | arXiv 2612.02442 (2026-12) | **Microsoft Research Asia** × XJTU / ZJU / Fudan | **Bitter Lesson 极简 Harness**：仅提供 Shell + 自管理记忆 + 用量计量器（Meter），其余决策全交模型；5 域 × 3 前沿家族 11 设置全胜各自官方 CLI（`+5.1` 分、成本 `-49%`、提速 17–62%），而在弱模型上原生预设反胜 | 基础收录 |

## 跨子方向关联

- 与 [Evaluation-Benchmark](../Evaluation-Benchmark/) 强相关：`AgenticRL-Bench` 对比 `Terminus-2` 与 `mini-swe-agent` 在开放式 RL 任务上的单步效率剪刀差（`743s` vs `223s`）；`Harbor-Index` 定量拆分模型与 Harness 方差占比（`0.451` vs `0.087`，`5.2×`）并揭示开源权重模型在统一 `Terminus-2` 下反而打败高定价 `Claude Code`。
- 与 [RSI](../RSI/) 强相关：`RADAR` 通过运行时硬校验让错误“响亮失败”，对应了无机械门控的自进化/记忆环容易因未报错或误报完成而吸收坏改动的痛点（对照 [GUARD](../RSI/%5BArxiv%202611.23476%5D%20GUARD%20%28Google%20Cloud%29%20%E2%AD%90/)、[RRSI](../RSI/%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/)、[UCoE](../RSI/%5BArxiv%202610.17609%5D%20UCoE/)）。
- 与 [Skills](../Skills/) 强相关：[Subagents vs Agent Skills](../Skills/%5BNeurIPS%202026%5D%20Subagents-vs-Agent-Skills%20%28Microsoft-Cornell%29%20%E2%9C%85/) 定量对比了同套技能放在主上下文还是独立子代理窗口执行时的峰值上下文、总 Token 与层级导航崩溃机制，并与 [MetaSkill](../Skills/%5BNeurIPS%202026%5D%20MetaSkill%20%28TokenRhythm-%E8%A5%BF%E7%94%B5%29/) 的运行时形式化 DAG 形成互补。
