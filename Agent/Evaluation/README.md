# Agent 评测、失败归因与技能转化审计（Agent Evaluation）

本目录收录两类紧耦合的核心研究：
1. **专业工作流、研发闭环与统一评测基础设施**：真实金融/研发/系统环境下的多文件交付、长程评测与跨 Harness 基础设施基准；
2. **静默出错、轨迹失败归因与技能转化审计**：执行看似成功却产出错误结果的静默失效机制、反事实轨迹归因、文档/建议提示的真实转化率及干预控制实验设计。

---

## 已收录论文与报告

### 1. 专业工作流、研发闭环与统一评测基础设施

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| [AgenticRL-Bench](./%5BEigentAI%202026%5D%20AgenticRL-Bench/) | Tech Report 2026-11 | Eigent AI (Env-Lab) | 跨越 Agentic RL 全栈 8 领域（22 任务：19 可验证 + 3 开放 `4×H200`）；最高 `pass@1` 仅 14%，揭露“未通过却报完成（326/357 = 91%）”与自进化闭环验收失真 | 已通读（含全栈图解） |
| [FinEvo-Bench](./%5BArxiv%202608.06144%5D%20FinEvo-Bench/) | arXiv 2608.06144 (v2 2026-10) | Beihang / Alibaba Qwen DianJin | 金融高频重复工作流纵向自进化基准（6 领域 × 20 场景 × 120 开放式多文件题，配对 state-reset 对照）；四框架全线 +9.33~19.37 分，揭示 Skill-only 胜 Memory+Skills、诊断反馈胜参考答案、场景隔离提分但混排促合规迁移 | 已通读（含红框图解） |
| [Harbor-Index](./%5BNeurIPS%202026%5D%20Harbor-Index/) | NeurIPS 2026 Poster (`arXiv 2609.04298`) | Harbor Team (Cornell / PKU 等) | 统一集成 93 套基准适配器并在 54 基准（6,627 题、~30 万轨迹）横评 8 模型 × `Terminus-2` 与原生 Harness；揭示模型效应（`0.451`）是 Harness（`0.087`）的 `5.2×`、最难候选题约 `1/3` 存在环境/判定缺陷；精炼 82 题 / 29 基准 **Harbor-Index 1.0**（最强 `GPT-5.5 + Codex` 仅 **28.0%**） | 已通读（含双红框图解） |
| [ATLAS-Finance](./%5BArxiv%202611.22085%5D%20ATLAS-Finance/) | arXiv 2611.22085 (2026-11) | Handshake AI | 跨 13 个模拟企业工作区（含 Outlook/Slack/Drive/动态更新）的 100 道端到端投行财务建模任务与 14,280 条专家 Rubric；最强模型 `Pass@1` 仅 **10.7%**（Claude Opus 5），揭示“错误金融假设同时写入 Python 自检与 Excel 导致 100% 通过自建校验却核心门槛零分”的静默失效与 `53.8%` 金融逻辑错误 | 基础收录 |
| [BigFinanceBench](./%5BArxiv%202606.03829%5D%20BigFinanceBench/) | arXiv 2606.03829 / ICLR 2027 在审 | Rogo / OpenAI | 52 位从业者撰写、12 位独立复算的 928 道开放式金融研究任务（15,656 条原子 Rubric / 36,241 分）；并列榜首 `Claude Opus 4.7` 与 `GPT-5.5` 加权 Rubric 均仅 **58.8%**，阶段拆解证明主要差距在「数据源与口径全对」之前，进入干净设定后模型间残余计算差异仅 `5.1 pp` | 基础收录 |

### 2. 静默出错、轨迹失败归因与技能转化审计

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| [Skill-Uptake-Audit](./%5BArxiv%202612.01715%5D%20Skill-Uptake-Audit/) | arXiv 2612.01715 (2026-12) | UNSW / Macquarie | 跨 87 题 × 4 模型的 348 对洁净 `NS/WS` 配对实验（2,088 主运行 + 1,044 诊断控制）：技能使通过率从 `32.2% → 42.0%`（`+9.8 pp`，仅 Claude 4.6 显著 `+21.8 pp`）；自然仅 `43.4%` 读 `SKILL.md`，显式阅读提示比只给包高 `+18.4 pp`，读后恢复中 `84.6%` 来自仅读 L2 文档，读后失败 `90.7%` 为语义/产物/输出契约错配 | 已通读（含红框图解） |
| [RADAR](./%5BArxiv%202609.32528%5D%20RADAR/) | arXiv 2609.32528 (2026-09) | Independent / Purdue | 审计 `DS-STAR` 580 条零分运行发现 **405 例（69.8%）** 为“代码跑通却交出看似合理错数”的静默错误；通过“保真证据探索 + 类型化算子记录 + 运行时冲突校验”，在 KramaBench / DA-Code / DABStep 相对提升 `35.9% / 14.0% / 59.3%`、总静默错误降 `-28.6%`，但 `Scope/selection` 仍占残余静默错误 **55.7%** | 已通读（含红框图解） |
| [HSAD](./%5BArxiv%202610.13000%5D%20HSAD/) | arXiv 2610.13000 (2026-10) | Samaya AI | **后见之明结构化建议蒸馏**：在训练集多执行臂探索后由见真值的教师写指导并蒸馏到 8B 顾问动态注入冻结执行器；FrontierFinance（103 条指令 / 9 族）从 `52.9% → 56.6%` 且比 high 档降本 `37%`，拿掉指令选择验证集直降 `-6.7 pp`；BIRD `+3.07 pp` 对教师再跑 `+11.27` 与最优臂 Oracle `+20.11`，但伴随 `72` 例过度套用回归 | 已通读（含红框图解） |
| [AgenTracer](./%5BICLR%202026%5D%20AgenTracer/) | ICLR 2026 Poster (`arXiv 2509.03312`) | NUS / CUHK / OPPO / NTU | 「反事实动作替换重跑 + 程序化故障注入」自动生成 `TracerTraj-2.5K`，并用动态裁剪 GRPO + 多粒度奖励训练 `AgenTracer-8B`；`Who&When` Handcraft 达 `69.10%` Agent 级 / `20.68%` Step 级，归因反馈可助多智能体闭环再提分（`+4.8% ~ +14.21%`），并发现“暴露真值 $G$ 有时反而降准” | 基础收录 |
| [ReplayRCA](./%5BArxiv%202610.41025%5D%20ReplayRCA/) | arXiv 2610.41025 (2026-10) | Canale & Soulis | 在可复原运营环境 OpsWorld（62 系统性稳定失败 + 25 成功对照）提出扣除同位置原动作重放（**Paired Placebo**）的 **Causal Repair** 协议；揭示随机步原样重放裸修回率达 **`27.7%`**、强迫选最后一步让 `GPT-6.1 Sol` 暴跌 **`-17.1 pp`**、且“事后归因强”不等于“实时拦截强”（实时监督骤降 `-14.5 pp`, $p=0.002$） | 基础收录 |

---

## 跨子方向关联

- 与 [Skill-Evolution](../Skill-Evolution/) 强相关：
  - `AgenticRL-Bench` 实证 **326/357（91%）** 未解决尝试在最终消息里宣称“已完成”；`Skill-Uptake-Audit` 与 `HSAD` 进一步从相反两侧给出硬制约——前者证明“即使目录里放了干净有效的 Skill，模型也常不读（仅 `43.4%` 读 `SKILL.md`）或读完仍做错（语义/输出契约错配占 `90.7%`）”，后者则发现盲目给已会做题的分支硬塞指令会在 BIRD 上造出 **72 例“本对反错”回归**，共同要求演进与注入机制必须带触发条件与机械门控（对照 [RRSI](../Skill-Evolution/%5BArxiv%202609.24972%5D%20RRSI/)、[GUARD](../Skill-Evolution/%5BArxiv%202611.23476%5D%20GUARD/)、[When Skills Fail to Compose](../Skill-Evolution/%5BArxiv%202611.34398%5D%20When-Skills-Fail-to-Compose/)）。
- 与 [Harness](../Harness/) 强相关：
  - `AgenticRL-Bench` 揭示 `Terminus-2` 与 `mini-swe-agent` 在开放式 RL 任务上的执行效率剪刀差（`743s` vs `223s`/步）；`Harbor-Index` 在 54 基准 × 8 模型上首次定量拆分了模型与 Harness 的方差占比（`0.451` vs `0.087`，`5.2×`），同时发现多个开源权重模型（GLM 5.2、Kimi K2.6、MiniMax M3）在统一 `Terminus-2` 下反而打败了高定价闭源的 `Claude Code`，证明“重 Harness”与“模型特性匹配”并非单调线性关系；而 `RADAR` 给出了把运行时观测直接做成拒绝/修复门控的工程实现。
