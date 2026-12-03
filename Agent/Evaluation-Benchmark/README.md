# Agent 评测与基准（Evaluation & Benchmark）

本目录收录两类紧耦合的核心工作（纯运行时控制/上下文工程归入 [Harness](../Harness/)，纯动态指令/技能生成与自进化方法归入 [Skill-Evolution](../Skill-Evolution/)）：
1. **Agent Benchmarks（任务、工作流与统一环境基准，5 篇）**：真实金融/研发/系统环境下的多文件交付、长程建模与跨 Harness 基础设施基准；
2. **Agent Evaluation（评测协议、失败归因与技能转化审计，3 篇）**：反事实轨迹归因、`Causal Repair` + `Placebo` 干预协议、以及技能发现率与读后转化失败审计。

---

## 已收录论文与报告

### 1. Agent Benchmarks（任务、工作流与统一环境基准）

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| [AgenticRL-Bench](./%5BEigentAI%202026%5D%20AgenticRL-Bench/) | Tech Report 2026-11 | Eigent AI (Env-Lab) | 跨越 Agentic RL 全栈 8 领域（22 任务：19 可验证 + 3 开放 `4×H200`）；最高 `pass@1` 仅 14%，揭露“未通过却报完成（326/357 = 91%）”与自进化闭环验收失真 | 已通读（含全栈图解） |
| [FinEvo-Bench](./%5BArxiv%202608.06144%5D%20FinEvo-Bench/) | arXiv 2608.06144 (v2 2026-10) | Beihang / Alibaba Qwen DianJin | 金融高频重复工作流纵向自进化基准（6 领域 × 20 场景 × 120 开放式多文件题，配对 state-reset 对照）；四框架全线 +9.33~19.37 分，揭示 Skill-only 胜 Memory+Skills、诊断反馈胜参考答案、场景隔离提分但混排促合规迁移 | 已通读（含红框图解） |
| [Harbor-Index](./%5BNeurIPS%202026%5D%20Harbor-Index/) | NeurIPS 2026 Poster (`arXiv 2609.04298`) | Harbor Team (Cornell / PKU 等) | 统一集成 93 套基准适配器并在 54 基准（6,627 题、~30 万轨迹）横评 8 模型 × `Terminus-2` 与原生 Harness；揭示模型效应（`0.451`）是 Harness（`0.087`）的 `5.2×`、最难候选题约 `1/3` 存在环境/判定缺陷；精炼 82 题 / 29 基准 **Harbor-Index 1.0**（最强 `GPT-5.5 + Codex` 仅 **28.0%**） | 已通读（含双红框图解） |
| [ATLAS-Finance](./%5BArxiv%202611.22085%5D%20ATLAS-Finance/) | arXiv 2611.22085 (2026-11) | Handshake AI | 跨 13 个模拟企业工作区（含 Outlook/Slack/Drive/动态更新）的 100 道端到端投行财务建模任务与 14,280 条专家 Rubric；最强模型 `Pass@1` 仅 **10.7%**（Claude Opus 5），揭示“错误金融假设同时写入 Python 自检与 Excel 导致 100% 通过自建校验却核心门槛零分”的静默失效与 `53.8%` 金融逻辑错误 | 基础收录 |
| [BigFinanceBench](./%5BArxiv%202606.03829%5D%20BigFinanceBench/) | arXiv 2606.03829 / ICLR 2027 在审 | Rogo / OpenAI | 52 位从业者撰写、12 位独立复算的 928 道开放式金融研究任务（15,656 条原子 Rubric / 36,241 分）；并列榜首 `Claude Opus 4.7` 与 `GPT-5.5` 加权 Rubric 均仅 **58.8%**，阶段拆解证明主要差距在「数据源与口径全对」之前，进入干净设定后模型间残余计算差异仅 `5.1 pp` | 基础收录 |

### 2. Agent Evaluation（评测协议、失败归因与技能转化审计）

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| [Skill-Uptake-Audit](./%5BArxiv%202612.01715%5D%20Skill-Uptake-Audit/) | arXiv 2612.01715 (2026-12) | UNSW / Macquarie | 跨 87 题 × 4 模型的 348 对洁净 `NS/WS` 配对实验（2,088 主运行 + 1,044 诊断控制）：技能使通过率从 `32.2% → 42.0%`（`+9.8 pp`，仅 Claude 4.6 显著 `+21.8 pp`）；自然仅 `43.4%` 读 `SKILL.md`，显式阅读提示比只给包高 `+18.4 pp`，读后恢复中 `84.6%` 来自仅读 L2 文档，读后失败 `90.7%` 为语义/产物/输出契约错配 | 已通读（含红框图解） |
| [AgenTracer](./%5BICLR%202026%5D%20AgenTracer/) | ICLR 2026 Poster (`arXiv 2509.03312`) | NUS / CUHK / OPPO / NTU | 「反事实动作替换重跑 + 程序化故障注入」自动生成 `TracerTraj-2.5K`，并用动态裁剪 GRPO + 多粒度奖励训练 `AgenTracer-8B`；`Who&When` Handcraft 达 `69.10%` Agent 级 / `20.68%` Step 级，归因反馈可助多智能体闭环再提分（`+4.8% ~ +14.21%`），并发现“暴露真值 $G$ 有时反而降准” | 基础收录 |
| [ReplayRCA](./%5BArxiv%202610.41025%5D%20ReplayRCA/) | arXiv 2610.41025 (2026-10) | Canale & Soulis | 在可复原运营环境 OpsWorld（62 系统性稳定失败 + 25 成功对照）提出扣除同位置原动作重放（**Paired Placebo**）的 **Causal Repair** 协议；揭示随机步原样重放裸修回率达 **`27.7%`**、强迫选最后一步让 `GPT-6.1 Sol` 暴跌 **`-17.1 pp`**、且“事后归因强”不等于“实时拦截强”（实时监督骤降 `-14.5 pp`, $p=0.002$） | 基础收录 |

---

## 跨子方向关联

- 与 [Harness](../Harness/) 强相关（含原在此列出的运行时框架代表作）：
  - [RADAR](../Harness/%5BArxiv%202609.32528%5D%20RADAR/) 审计 `DS-STAR` 580 条零分运行发现 `69.8%` 为静默错误，并以保真探索 + 8 类类型化算子 + 运行时冲突校验把总静默错误压低 `-28.6%`（转换错降 `-70.2%`），但 `Scope/selection` 仍占残余 `55.7%`；`AgenticRL-Bench` 对比 `Terminus-2` 与 `mini-swe-agent` 的单步耗时（`743s` vs `223s`），`Harbor-Index` 则首次在 54 基准上定量拆分模型与 Harness 的方差贡献（`0.451` vs `0.087`）。
- 与 [Skill-Evolution](../Skill-Evolution/) 强相关（含动态建议蒸馏代表作）：
  - [HSAD](../Skill-Evolution/%5BArxiv%202610.13000%5D%20HSAD/)（后见之明结构化建议蒸馏，FrontierFinance `52.9% → 56.6%` 降本 `37%`，但 BIRD 出现 `72` 例“本对反错”回归）与 `Skill-Uptake-Audit` 从正反两面揭示了经验/指令注入的脆弱性；叠加 `AgenticRL-Bench` 的 `91%` 未解报完成率，直接解释了为什么自进化环路需要带触发门控与正负契约验证（对照 [RRSI](../Skill-Evolution/%5BArxiv%202609.24972%5D%20RRSI/)、[GUARD](../Skill-Evolution/%5BArxiv%202611.23476%5D%20GUARD/)、[When Skills Fail to Compose](../Skill-Evolution/%5BArxiv%202611.34398%5D%20When-Skills-Fail-to-Compose/)）。
