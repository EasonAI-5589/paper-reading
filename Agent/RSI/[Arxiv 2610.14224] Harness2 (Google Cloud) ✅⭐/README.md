# Harness²: Recursive Agent Harnessing for an Open World

| 元信息 | |
|---|---|
| **标题** | Harness²: Recursive Agent Harnessing for an Open World |
| **作者** | Ruiyao Xu¹\*, Yanfei Chen², Zhongying CuiZhu², Bhavana Dalvi Mishra², Yifei Ming², Han Yu², Rujun Han², Chen-Yu Lee², Tomas Pfister²（\* 实习于 Google Cloud AI Research 期间完成） |
| **机构** | ¹Northwestern University、²Google Cloud AI Research |
| **发表** | arXiv 预印本（v1 2026-10-09 提交，PDF 页眉日期 2026-10-12，37 页，cs.AI） |
| **arXiv** | [arXiv:2610.14224](https://arxiv.org/abs/2610.14224) |
| **代码 / 主页** | [google-research/harness2](https://github.com/google-research/harness2)（Apache-2.0，2026-12-03 核实已完整开源 `harness2/`、`scripts/`、`tests/`、`docs/`）、[harness2.github.io](https://harness2.github.io/) |
| **类型** | 方法论文（无判分器的开放世界双层递归 Agent Harness 在线进化框架） |
| **Zotero** | 待同步（Zotero 启动后 `zot.py add-arxiv 2610.14224`；见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整精读 + 全图表高分辨率裁剪与视觉核验（2026-12-03 通读 `2610.14224v1` 全文 37 页，涵盖正文 Sec 1–6 及 Appendix A–H，包括 27 方法对比表、8 组件运行时定义、组件留一消融、库复用/跨模型迁移、工具可靠性、四大生产级 Harness 对比、9 例退分失败分析、5 组定性案例及全部 6 个核心阶段 Prompt）。

## 一句话总结

**Harness²** 面向「开放世界专业交付任务上线时既无外部真值判分器（verifier-free）、任务需求又持续漂移」的痛点，将 Agent Harness 的递归自进化拆成耦合的两层：**任务级递归（Task-level recursion）** 对当前任务先跑参照执行，再由分域编辑器并行提出「通用流程（Invariant）」与「领域实践（Domain）」两类可执行 Harness 候选并对照试跑（*Propose–Probe–Compose*），依托行为差异而非真值分数选择性合成新 Harness（支持并行/串行预算扩展 $k$）；**Harnessing 级递归（Harnessing-level recursion）** 在每题交付后反思完整试错记录，将采纳的 Harness 与经对照证据支持的经验写入持续演进的经验库（*Improvement Harness*），令后续题目从公共初始 Harness $H_0$ 出发时改得更准。在 **WorkBuddy-Bench**、**JobBench** 与 **LAB** 三个专业交付基准、4 组「冻结执行器 × 开源初始 Harness」配置下，单步（$k=1$）全线超越原始基线（最高 **+11.5 分**、**+4.5 分**、**+11.8 pp**），开启 $k=5$ 并行递归后再增 **+2.9~3.9**、**+3.0~4.2** 与 **+2.6~6.7 pp**；但需注意其单题算力为基线的数倍至数十倍，且附录 Prompt 披露单题内收益混含了「将首轮探测到的工作区确定事实硬编码进当前 Harness 后重跑」的红利。

## 核心贡献

1. **双层递归 Agent Harnessing 范式（Sec 2.1 & 2.3，Figure 3）**：明确区分「执行任务的 Execution Harness $H$」与「指导如何改进 Harness 的 Improvement Harness $R_t$」。每题均从共享基线 $H_0$ 起步而非盲目继承上一题特化后的执行 Harness，通过跨题累积可执行组件与结构化反思经验（`EXPERIENCE.md`），避免开放世界分布漂移下的过拟合污染。
2. **无外部判分器的任务级对照改进步与双态测试时扩展（Sec 2.2，Figures 3–4）**：提出 *Propose–Probe–Compose* 对照闭环，将编辑分工拆为 **Invariant（通用流程/工具/完成度）** 与 **Domain（领域规范/交付契约）** 双轨，通过同条件试跑形成的行为差异指导选择性合成，并支持**并行递归**（受 RSA 启发，聚合 $k$ 组候选池独立合成）与**串行递归**（链式 $k$ 步迭代精修）两种测试时扩展形态。
3. **跨基准、跨初始 Harness、同模型自编辑与失败全景实证（Sec 3–4 & App. E）**：在 WorkBuddy-Bench、JobBench、LAB 三个复杂专业交付基准的 4 组模型–Harness 组合上跑通 3 轮随机流评估，系统验证了离线/在线/记忆基线对比、帕累托算力前沿、同模型自编辑（含 GLM-5 到 Claude Opus 5 全部 5 款模型）、跨模型零适配迁移、四大生产级固定 Harness 对比，以及坦诚披露的 9 例退分失败归因（Figure 14）。

## 对我们的用处

- **Harness 组件的「运行成本阶梯」可直接作为工程规范**：Appendix H Prompt 1（p.32）提出一条极具操作性的改动优先级——**Always-on 文本是最贵选项**（每轮调用都挤占上下文并诱发「思考耗尽预算却未产出文件」），改动应严格优先按 **按需 Skill → 确定性 Python Script → 独立上下文 Subagent（大输入小输出子任务）→ 工具环路内 TypeScript Plugin（不可被模型跳过的硬门禁，如无产物 watchdog）→ Always-on 精简规则（增一必减一）** 排序。
- **自动生成 Harness 的「三条一票否决校验门」**：在让 Agent 自动编辑技能/脚本/规则库前，先跑确定性静态校验（p.32）：① 每个新 `skills/<name>/SKILL.md` 必须在常驻文本里写出原样触发句（否则静默永不加载）；② 常驻文本禁用会炸模板渲染的 `{{` / `{%`；③ 任何被引用的 `scripts/*.py` 必须同批随行落地（且 `SKILL.md` 的附属脚本须放在 `skills/<name>/scripts/`），校验两次不通过即回退原树并记账。
- **经验库防投毒机制——用 `confounded` 遏制伪归因**：Appendix H Prompt 6（p.36–37）要求反思器逐组件对比 diff 与轨迹差异，把 verdict 分为 `helped / hurt / no observed effect / confounded`，并**明确要求在多组件同改或单次试跑无法隔离因果时优先标 `confounded`，无硬对照证据时输出 `NO_ENTRY`**。这可直接迁移到各类自进化记忆库与技能沉淀流水线中。
- **区分「工作区瞬时事实」与「域级可复用流程」**：编辑 Harness 时必须显式标注当前工作区核实的具体映射/表头（防止污染跨题经验库），同时只把“如何核对/如何兜底”沉淀进域级 Skill/经验，且跨题复用前强制把旧库里的事实降级为「待当前证据重验的假设」。
- **无判分器盲选器的固有偏好风险**：Figure 14 警示匿名交付物选择器天然偏向「简洁、保守、每条都能核实」的候选（PRECISION 优先），在「看重全面覆盖（RECALL）」的复杂专业评测里可能倒扣 28–41 分；设计无裁判自动选优时需针对任务类型平衡覆盖率与精度，并防范「编辑者自写验证脚本漏掉自身错误假设」的循环盲区。

---

## 1. 动机、问题设定与八大可编辑组件（Sec 1–2.1 & App. A, D.3）

现有 Agent Harness 自动进化主要沿三条路推进，但在开放世界专业交付中各有短板（Sec 1, p.2；App. A, Table 4）：
1. **离线固定集搜索**（如 Meta-Harness、AHE、GEPA、DarwinX）：在固定训练/验证集上借助真值评分挑出一套静态 Harness，部署后冻结不变，难以覆盖开放世界不断涌现的新任务与新格式要求。
2. **仅改外置记忆而不动执行脚手架**（如 ReasoningBank）：保持 Harness 固定，仅向上下文检索策略文本，无法引入确定性校验脚本、按需 Skill 或工具循环拦截插件。
3. **无状态单题在线改写或直接滚雪球继承执行 Harness**（如 Harness Scaling、RHI、TTHE）：前者每题从零改、不积累改进经验；后者把上一题高度特化的执行 Harness 直接传给下一题，任务分布一漂移就会引发噪声累积与负迁移。

![Table 4: Comparison of harness improvement methods](images/table4-method-comparison.png)

*Table 4（原文 Appendix A，p.19）：27 个 Harness / Prompt / Skill / 记忆进化方法在 6 个维度（Object、Stage、Label、Streaming、Scaling、Improver Update）上的横向定位。Harness² 是唯一同时满足 **全 Harness 对象 + 在线单遍流式（Online & Streaming）+ 无外部真值标签（Label=✗）+ 显式测试时扩展（Scaling=✓）+ 持续更新改进器自身（Improver Update=✓）** 的框架。*

### 1.1 问题形式化与八大可编辑组件（Sec 2.1 & App. D.3）

给定冻结权重的基础模型 $\mathcal{M}$，一个执行 Harness $H = (c_1, \dots, c_K)$ 由 $K=8$ 个以**文件**形式挂载到运行时的可编辑组件构成，与 $\mathcal{M}$ 组成完整智能体 $\mathcal{A}(\cdot;\,\mathcal{M}, H)$。系统在线单遍处理开放世界任务流 $q_1, \dots, q_N$（无真值答案、无延迟标签、不回放已完成题目），每题均从共享初始 Harness $H_0$ 起步，在给定测试时预算内允许多次试跑当前任务后提交最终交付物。

Harness² 在 AHE（7 组件）基础上新增第 8 类 **Middleware Plugin（工具环路中间件）**，构成完整的 8 组件可编辑表面（Figure 2 与 Table 5）：

![Figure 2 编号红框标注](images/annotated/fig2-components-boxes.png)

*Figure 2（原文 p.3，红框标注版；[原图](images/fig2-components.png)）：Harness² 八大可编辑组件在运行时围绕冻结模型 $\mathcal{M}$ 的角色分组。*

- **`[1]` Context construction（上下文构造，管“进什么、何时进”）**：包含 3 个每次模型调用均常驻上下文的文件——**C1 System prompt**（`systemprompt.md`，角色与顶层流程）、**C2 Guardrails**（`guardrails.md`，跨任务硬约束）、**C3 Memory**（`LongTermMEMORY.md`，域级持久事实），以及 1 个按需加载组件——**C6 Skills**（`skills/<n>/SKILL.md` 及附属 `scripts/*`，仅在模型调用 `skill` 工具时入窗，不触发时零 token 成本）。
- **`[2]` Middleware（中间件控制，绕过模型自由裁量）**：**C8 Plugin**（`plugin/<name>.ts`），挂载在工具调用与轮次边界的钩子中。正如 Prompt 1 与 Figure 19 所强调：*“文字指令可被模型忽略，工具返回里追加的钩子提示无法跳过”*，适合在反复证据表明纯文本被无视时做硬性兜底（如防空产物退出 watchdog、裁剪超长工具输出、固定错误签名后注入提示）。
- **`[3]` Tool interface（工具接口，管“能调什么、怎么调”）**：包含每次常驻的 **C4 Tool guidance**（`tool_descriptions/tool_guidance.md`，指导已有工具用法与避坑）和按需通过 bash 运行的 **C7 Scripts**（`scripts/<name>.py`，把容易算错或耗 token 的机械操作变成确定性代码）。
- **`[4]` Orchestration（多上下文编排）**：**C5 Subagents**（`sub_agents/<n>/AGENT.md`，经 `task` 工具触发），是唯一新增独立推理上下文窗口的组件，专门面向「输入极大、返回极简（如可引用的小表）」的有界调查子任务。

![Table 5: The eight components of the Harness2 harness](images/table5-eight-components.png)

*Table 5（原文 Appendix D.3，p.22）：8 个可编辑组件的分组、文件路径（Codex 下常驻文本收口于 `AGENTS.md`，按需组件一致）、激活时机与精确定义。*

---

## 2. 双层递归架构拆解（Sec 2.2–2.3 & App. D.2, H）

Harness² 的核心定义（Sec 2.1, p.4）是将「改当前执行的 Harness」与「改如何改 Harness 的机制」耦合为两层递归：

![Figure 3 编号红框标注](images/annotated/fig3-pipeline-boxes.png)

*Figure 3（原文 p.5，红框标注版；[原图](images/fig3-pipeline.png)）：Harness² 完整双层递归流水线。任务内 $R_t$ 冻结不变，任务完成后经经验反思器更新为 $R_{t+1}$ 供下一题使用。*

### 2.1 任务级递归：无判分器对照改进步（Sec 2.2.1，Figure 3 `[1]–[4]`）

单步对照改进算子 $\Phi$ 定义为（Eq. 1, p.4）：

$$(H', e', \xi) = \Phi(q_t, H, \mathcal{E};\, R_t)$$

其中 $e = (\tau, y)$ 是执行记录（轨迹 $\tau$ + 交付物 $y$），$\mathcal{E}$ 为当前任务已积累的本地执行与改进历史，$R_t$ 为当前冻结的改进器 Harness（含经验库），返回后继 Harness $H'$、其执行记录 $e'$ 以及完整步骤审计记录 $\xi$。具体分四环展开：

- **`[1]` 参照执行（Reference Execution, Agent Executor）**：先用当前执行 Harness $H$（首步为 $H_0$）采样参照执行 $e_0 \sim \mathcal{A}(q_t;\,\mathcal{M}, H)$。参照运行**不判断答案对错**，而是暴露 Harness 在当前任务上的真实行为缺陷（如未核对跨文件口径、把工具调用写成纯文本、写完文件未重新打开验收等）。
- **`[2]` 双域分工提议（Scoped Propose, Harness Editor）**：以任务、当前 Harness、参照轨迹、历史记录和 $R_t$ 中的经验库为文件工作区上下文，独立派出两位限定维度的代理式编辑器修改组件文件：
  - **Invariant（INV）编辑器（Prompt 1, p.30–32）**：专攻“怎么干活（how the agent works）”——工具报错诊断与有界回退、机械重复抽脚本、触发式工作流建 Skill、屡教不改的硬约束上 Plugin、交付前重新打开检查；明令不得越界写专业领域规则。
  - **Domain（DOM）编辑器（Prompt 2, p.33）**：专攻“专业从业者懂什么（what a practitioner knows）”——分析动作、交付契约与一致性检查、决策触发规则；明令不得编造权威引用、不得干预底层命令行/重试/脚本/钩子。
  - **两项关键工程细节（App. D.2 & H）**：① 编辑器直接修改 `context/harness/` 下的文件作为提案（不touch 的文件原样继承，无证据支撑时允许输出 `KEEP_BASE`）；② 提议后立即过确定性校验器（检查 Skill 触发句、Jinja 模板花括号、脚本存在性及可编译性），失败重试一次，再失败则回退原树并记录。
- **`[3]` 同条件对照探针（Matched Probe, Candidate Probes）**：将 INV 与 DOM 两个可执行候选 Harness 在完全相同的模型和容器环境下各跑一遍当前任务，与参照执行 $e_0$ 形成**行为对照（behavioral contrast）**——观察改动究竟是消除了目标行为缺陷、毫无影响，还是引入了新回归（如空交付）。论文明确强调：行为对照提供的是“机制证据”，并不等价于任务正确性验证。
- **`[4]` 基于证据的选择性合成（Evidence-Based Compose, Harness Composer）**：合成器（Prompt 3/4, p.33–35）读取参照运行、两类候选 Harness 及其 diff 和全部探针轨迹，逐项决定保留、改写冲突、单选采纳或退回 `KEEP_BASE`，随后**执行合成后的最终 Harness $H'$** 产出 $e'$。每条合成决定必须在 `<notes>` 中按 `kept|revised|dropped -> <edit> -> <trajectory moment>` 格式绑定具体轨迹时刻；且**任何伴随「空产物（produced nothing）」的改动默认标为 `UNSAFE` 严禁合并**。

### 2.2 并行与串行测试时扩展 + 匿名盲选（Sec 2.2.2，Figure 4）

为在无外部判分器下进一步利用测试时算力，Harness² 引入预算参数 $k \ge 1$ 支撑两种任务级递归（$k=1$ 时二者退化为上述单步并跳过最终选择）：

![Figure 4 编号红框标注](images/annotated/fig4-recursion-forms-boxes.png)

*Figure 4（原文 p.6，红框标注版；[原图](images/fig4-recursion-forms.png)）：(a) 并行递归与 (b) 串行递归的结构对比。*

- **`[1]` 并行递归（Parallel Recursion, Eq. 2）**：借鉴 RSA 聚合思想，但作用对象是**可执行 Harness 及其行为轨迹**而非纯文本答案。先采样 $k$ 次 Base 参照运行构成集合 $\mathcal{B}$，再并行独立生成并试跑 $k$ 个 INV 候选与 $k$ 个 DOM 候选构成探针池 $\mathcal{P}$；随后启动 $k$ 个彼此不可见的独立合成会话，每个会话都读取完整池 $(\mathcal{B}, \mathcal{P})$，各自合成并执行后继 Harness $H'_j = \mathrm{Compose}_j(q_t, H, \mathcal{B}, \mathcal{P};\, R_t)$（$j=1,\dots,k$）。论文说明实现中执行单轮种群更新，$k$ 控制的是宽度而非深度；且提示合成器把 $k$ 次 base 视为同一分布的采样（单次偶发缺陷视为噪声，多轮重复失败才是真缺陷）。
- **`[2]` 串行递归（Sequential Recursion, Eq. 3）**：借鉴 Self-Refine，从 $H^{(0)}=H_0$ 出发（初始历史含 $k$ 次 base 执行），链式迭代 $k$ 步：$(H^{(r)}, e^{(r)}, \xi^{(r)}) = \Phi(q_t, H^{(r-1)}, \mathcal{E}^{(r-1)};\, R_t)$（$r=1,\dots,k$）。每轮以前一轮 checkpoint 的实跑结果作为 on-policy 证据，允许跨轮合并、恢复早先被拒的候选，甚至原样回滚到更优的早期 checkpoint（Prompt 4, p.34）。
- **`[3]` 与 `[4]` 终态匿名盲选（Final Selection, Prompt 5, p.35–36）**：当 $k>1$ 时，代理式选择器读取任务说明、原始素材目录 `context/source/` 以及打乱编号的匿名交付物（**同时混入未改动的 Base 产出与改进后的产出，且完全隐藏来源 Harness 与轨迹**），按严格 6 级顺序择一提交（不合成新内容）：**1. DELIVERY（文件与路径齐备）→ 2. CONFORMANCE（严格吻合形状/列名/工作表，禁止擅自加注释列或留未计算公式）→ 3. FIDELITY（回查源文件核实数字/事实，宁承认缺失不编造）→ 4. INTERNAL CONSISTENCY（汇总与明细自洽）→ 5. OPERATIONAL FITNESS（下游可运行/可导入）→ 6. FINISH（无 TODO/占位符）**。被选交付物对应的 Harness 记为 $H_t^\star$（星号表示“被采纳”，而非“已证最优”）。

### 2.3 Harnessing 级递归：经验反思与库持续更新（Sec 2.3，Figure 3 `[5]`）

- **`[5]` 反思与库更新（Reflect & Update, Eq. 4 & Prompt 6）**：任务交付后，经验反思器（Experience Reflector）审阅完整任务记录 $\mathcal{D}_t$（含所有参照运行、**被拒绝与被采纳的全部候选及其探针轨迹**、合成笔记与最终选择）。
  - **关键防投毒设计（Prompt 6, p.36–37）**：反思器明令“盲选只比较交付物，不代表被采纳 Harness 里每个改动都有效，也不代表被拒候选里没有好改动”。它必须逐组件 diff 并基于具体轨迹分歧点打上 `helped / hurt / no observed effect / confounded` 四类标签，**多组件同改或单次试跑无法隔离时强制优先标 `confounded`**。
  - **更新式**：$R_{t+1} = \mathrm{Update}(R_t, H_t^\star, \mathcal{D}_t)$。每个领域维护独立经验库目录，条目完整保存**可执行 Harness 文件树**（而非仅压成散文摘要）+ 一份 `EXPERIENCE.md`（包含 `cue` 适用情景形状、`lesson` 指明目标组件的可执行操作、`evidence` 引用的具体 edit 行与轨迹对照、`confidence`）。若缺少可迁移的清晰对照证据，则不新增经验条目（输出 `NO_ENTRY`）。
  - **跨题复用规则**：下一题仍从 $H_0$ 启动，编辑器可按索引按需查阅历史库并直接拷贝复用其中的 Skill/Script 等文件，但 Prompt 1 强制要求**将旧条目里的工作区事实视为待重验假设，绝不盲抄**。

---

## 3. 实验设置与三基准四配置主结果（Sec 3 & App. B–D）

### 3.1 评测基准、基线与防泄漏口径（Sec 3.1 & App. B–D）

- **三大专业交付基准（App. B, p.18–20）**：
  1. **WorkBuddy-Bench**：覆盖三大职业域，按类目对半划分，本文在留出测试集评测——**Code（40 题）**、**Web（35 题）**、**Office（25 题）**，共 100 题；每次 rollout 在全新容器执行，采用确定性单测/文件结构检查 + LLM/VLM 混合裁判（裁判模型 **Gemini 3.5 Flash**），得分是检查项通过比例，表内 `Avg.` 为三域宏平均。
  2. **JobBench**：65 道长链路真实职业交付任务（7 大职业域），采用固定 `31/34` 划分，在 **34 道测试题** 上评测，由 **Claude Opus 4.8** 按加权 rubric 打分（加权得分 / 满分）。
  3. **LAB（Harvey Legal Agent Benchmark）**：法律专业任务，沿用 Niklaus (2026) 划分——**100 道分层留出测试题**（覆盖 24 执业领域、4 类工作、上下文跨度含百万 token 案件；另有 24 题开发集仅给离线基线 Meta-Harness 搜索用），无可执行单测，由 **Claude Sonnet 4.6** 逐条判定 rubric，汇报逐条通过率 **Partial (%)**。
- **执行器、初始 Harness 与编辑配置（Sec 3.1 & App. D.1–D.2）**：
  - 冻结执行器：**Gemini 3.5 Flash** 与 **GLM-5**；初始开源 Harness：**OpenCode** 与 **Codex**（共 4 组配置），每轮 rollout 上限 200 轮模型调用、3,600 秒（WorkBuddy-Bench 取默认容器超时 2 倍）。
  - 默认编辑器与选择器：**Claude Opus 4.8**（OpenCode 下 high reasoning effort），证据全部以目录文件呈现；**硬守卫（guard）** 拒绝移交任何含 grader verdict、rubric 或分数的目录。
  - **流式评估与统计口径**：Meta-Harness† 离线利用训练集/开发集搜索（10 轮 × 2 候选 × 3 复测，边际 0.01）后冻结部署；Harness² 及其他基线（ReasoningBank、Harness Scaling、Best-of-$k$）**绝不碰训练集**，从空库出发单遍流式跑测试集。主表全部汇报 **3 次独立乱序任务流** 的均值与标准差（SD），并同步汇报执行器平均模型轮次 `#Steps`。

![Figure 1: Overall performance](images/fig1-overall.png)

*Figure 1（原文 p.1）：总览图。左：Gemini 3.5 Flash + OpenCode 在 WorkBuddy-Bench 三域上，Harness²（并行 $k=5$）全面超越最强基线 Meta-Harness，相对基础 Harness 分别提升 +7.4（Code）、+8.4（Web）、+9.4（Office）；右：WB-code 上随预算 $k$ 从 1 增至 5，Harness² 持续单调上升（再增 +4.3），而 Harness Scaling 与 ReasoningBank 波动不稳。*

### 3.2 主结果一：WorkBuddy-Bench（Table 1）

![Table 1 编号红框标注](images/annotated/table1-workbuddy-boxes.png)

*Table 1（原文 p.8，红框标注版；[原图](images/table1-workbuddy.png)）：WorkBuddy-Bench 4 组模型 × 初始 Harness 主结果（3 次乱序流均值与 SD）。加粗为开启 `+ Recursion` 前（即 $k=1$）的最佳成绩；`+ Recursion` 给出并行 $k=5$ 相对 $k=1$ 的均值变化；† 表示离线使用独立训练集优化。*

- **`[1]` Gemini 3.5 Flash + OpenCode**：单步 $k=1$ 在 Code / Web / Office / Avg. 分别达 **76.5 / 76.4 / 79.5 / 77.5**（相对 Base `72.4` 涨 **+5.1**），四项全数超过离线 Meta-Harness†（`76.4`）与在线基线；同时单题执行步数从 `25.4` 降至 **`21.9`**（更准且更干脆）。开启 $k=5$ 并行递归后，Avg. 再涨 **+3.3** 至 **`80.8`**（Code `80.8`、Web `78.3`、Office `83.4`），且步数继续略降 `-0.8`。
- **`[2]` Gemini 3.5 Flash + Codex**：单步 $k=1$ 将 Avg. 从 `74.5` 提至 **`77.5`**（Code 更是跃升 +5.4 至 `79.4`），而 ReasoningBank（`72.5`）、Meta-Harness†（`73.3`）、Harness Scaling（`73.8`）全数低于 Codex 原始基线（`74.5`），说明在较强初始 Harness 上，盲改或检索泛化策略极易导致 Web 掉分（如 ReasoningBank Web `72.5 → 65.7`）。开启 $k=5$ 后 Avg. 再涨 **+2.9** 至 **`80.4`**，把 OpenCode 与 Codex 间原本 `2.1` 分的初始落差收窄至 `0.4` 分。
- **`[3]` GLM-5 + OpenCode（弱执行器最大单步红利）**：单步 $k=1$ 将 Avg. 从 `64.2` 一举拉升 **+11.5 分** 至 **`75.7`**（其中 Code 暴涨 +18.7 分 `58.4 → 77.1`，Web +9.9，Office +5.7），**直接反超未改 Harness 的更强模型 Gemini 3.5 Flash（`72.4`）**。开启 $k=5$ 后 Avg. 再涨 **+3.9** 至 **`79.6`**，且执行步数大降 `-2.7`（Code 降 `-5.5` 步）。
- **`[4]` GLM-5 + Codex**：单步 $k=1$ Avg. 从 `64.4` 涨 **+10.9 分** 至 **`75.3`**（同样反超 Base Gemini + Codex 的 `74.5`），仅在 Code 单项上 `74.9` 略逊于离线 Meta-Harness† 的 `76.8`（但 Meta-Harness† 步数飙升至 `33.0`，而 Harness² 降至 `19.7`）；开启 $k=5$ 后 Code 升至 `77.2`、Avg. 达 **`78.3`**。值得注意的是，GLM-5 上 OpenCode 与 Codex 的分差反而从初始 `0.2` 扩大到 `k=5` 后的 `1.3`，论文据此实事求是地指出：**递归改进并不会一律抹平初始 Harness 间的差异**。

### 3.3 主结果二：JobBench 与 LAB（Table 2）

![Table 2 编号红框标注](images/annotated/table2-jobbench-lab-boxes.png)

*Table 2（原文 p.9，红框标注版；[原图](images/table2-jobbench-lab.png)）：JobBench（加权 Rubric 得分）与 LAB（逐条 criterion Partial 通过率）在 4 组配置下的主结果。*

- **`[1]` 离线基线参照（Meta-Harness†）与唯一 $k=1$ 未居首单元格**：在 Gemini 3.5 Flash + Codex 上，Meta-Harness† 凭借在 24 题开发集上的离线搜索在 LAB Partial 拿到 **`76.5`**，略高于 Harness² $k=1$ 的 `75.6`（但 Meta-Harness† 步数升至 `56.7`，而 Harness² 降至 `44.2`）；开启 `+ Recursion`（$k=5$）后 Harness² 升至 **`78.5`**（+2.9）反超。
- **`[2]` Gemini 3.5 Flash 全览**：OpenCode 下单步 $k=1$ 将 JobBench 从 `31.5` 推至 **`36.0`**（**+4.5**，所有配置最大单步 JobBench 涨幅），LAB 从 `79.9` 推至 **`81.9`**（+2.0）；叠加 $k=5$ 并行递归后再涨 **+3.0 / +2.6** 至 **`39.0 / 84.5`**（同时步数反而分别减少 `-3.9 / -1.7`）。Codex 下 JobBench 从 `33.9 → 35.3 → 39.5`（+4.2），将 OpenCode–Codex 初始 `2.4` 分差距缩至 `0.5`。
- **`[3]` GLM-5 全览**：OpenCode 下 LAB Partial 单步即暴涨 **+11.8 pp**（`59.6 → 71.4`），并行 $k=5$ 再涨 **+6.7 pp** 至 **`78.1`**；JobBench 从 `20.6 → 24.2 → 28.4`。Codex 下 JobBench `23.6 → 24.8 → 27.9`，LAB `58.1 → 65.9 → 70.7`。反观在线对比基线：Harness Scaling 在全部 12 组「基准 × 配置」里有 **7 组低于原始 Base Harness**（如 GLM-5+Codex JobBench `23.6 → 17.5`），证明缺乏分域提议、对照合成与跨题库沉淀的无监督单题重写极易引发退化。

---

## 4. 深度分析与附录关键证据（Sec 4 & App. E）

### 4.1 并行 vs 串行扩展与算力–性能帕累托前沿（Sec 4，Figures 5–6）

![Figure 5: Effect of task-level recursion](images/fig5-recursion-scaling.png)

*Figure 5（原文 p.9）：WB-code 与 WB-office（Gemini 3.5 Flash + OpenCode）上随测试时预算 $k=1\dots 5$ 变化的性能曲线。灰色底柱为同 $k$ 下的 `Best-of-k base`。*

- **单调扩展且低预算碾压基线（Figure 5）**：Harness² 的并行与串行两种形态在 $k=1\to 5$ 上均**严格单调上升**——并行在 Code 上从 `76.5 → 80.8`、Office 上从 `79.5 → 83.4`；两者仅在 **$k=2$** 时就已全面超过图内所有基线（含 `Best-of-5 base`、`ReasoningBank`、`Harness Scaling`）在 **$k=5$** 时的表现。并行在 $k=5$ 略高于串行（且提案与合成可并发执行以压缩墙钟延迟），但在 Code $k=2$ 处串行略高。反观 Harness Scaling 在两域 $k=2\to 3$ 均出现回撤，ReasoningBank 持续震荡。

![Figure 6: Compute-performance trade-off](images/fig6-compute-pareto.png)

*Figure 6（原文 p.10）：JobBench 与 WorkBuddy-Bench 上的总算力（对数横轴，含执行器 + 编辑器 + 离线搜索摊销的全部 token，单位 M tokens/task）与相对 Base 的净增益帕累托前沿。*

- **帕累托前沿与真实算力账单（Figure 6）**：统计至提交最终交付物前花费的全部 token（含执行与改进成本），Harness² 的 $k=1$（JobBench +4.5 / ~28M tokens；WB +5.1 / ~2.4M tokens）与 $k=5$（JobBench +7.5 / ~135M tokens；WB +8.4 / ~12M tokens）均位于实证帕累托前沿上；离线 Meta-Harness 虽然测试期免编辑，但把离线搜索成本摊进测试任务后（JobBench ~250M、WB ~20M）**耗费比 Harness² $k=5$ 更高的总 token 却得到更低分数**，落入被支配区（dominated）。同时 Figure 6 也直观暴露了代价：Harness² 在 $k=1$ 时总 token 约为 Base（JobBench ~4M、WB ~0.3M）的 **7–8 倍**，$k=5$ 时高达 **35–40 倍**。

### 4.2 框架级消融与八组件贡献拆解（Table 3 & App. E.1 Table 6）

![Table 3: Ablation on WorkBuddy-Bench and JobBench](images/table3-ablation.png)

*Table 3（原文 p.10）：Gemini 3.5 Flash + OpenCode（$k=1$）上的三大核心机制消融。*

- **三项核心设计缺一不可（Table 3）**：
  - 去掉经验库（`w/o library`）：WB 降 **−3.1**（`77.5 → 74.4`）、JobBench 降 **−1.8**（`36.0 → 34.2`）；
  - 去掉 INV/DOM 双域分工（`w/o scoping`，改用两个同预算通用编辑器）：WB 降 **−2.9**、JobBench 降 **−3.7**（JobBench 降幅最大，说明长链路复杂任务极需将“流程排障”与“专业规范”解耦）；
  - 去掉选择性合成（`w/o composition`，探针后二选一而不合并）：WB 降 **−1.6**、JobBench 降 **−1.9**。

![Table 6: Value across harness components on WorkBuddy-Bench](images/table6-component-ablation.png)

*Table 6（原文 Appendix E.1，p.23）：从已演化好的 $k=5$ 完整 Harness 上后验摘除不同组件组（不重跑改进）后的成绩变化。*

- **Skills 与 Scripts 是核心收益主力，而非纯 Prompt 调优（Table 6）**：摘除 `skills` 导致平均掉分最大（**−5.3**，Web 掉 −6.9、Code 掉 −3.6）；摘除 `scripts` 导致 Office 暴跌 **−7.4**（均值 −3.7）；而摘除常驻 `prompt*` 组仅掉 **−1.5**（Office 几乎不变 `83.4 → 83.1`）。这从实证上支撑了作者“尽量用按需 Skill 和确定性 Script 替代臃肿常驻文本”的工程原则。

### 4.3 Harnessing 级递归：无执行直改、跨基准迁移与库复用血统（Figures 7, 10, 11）

![Figure 7: Harnessing-level recursion](images/fig7-harnessing-recursion.png)

*Figure 7（原文 p.11）：左——不跑参照执行、不跑探针，直接凭经验库编辑 Base Harness 的表现；右——将 JobBench 积累的经验库迁移给 WorkBuddy-Bench 单步改进（$k=1$）的额外增益。*

- **“盲改必跌，有库反涨”且大预算探查反哺未来（Figure 7 左）**：在完全不运行任何执行与探针的前提下，仅让编辑器直接修改 Base Harness（`w/o library`），Code 暴跌 **−10.2 分**（`73.4 → 63.2`）、Web 跌 **−4.9 分**（`69.9 → 65.0`），证明脱离执行证据的凭空改写极危险；接入 $k=1$ 积累的经验库可恢复并小幅超越基线（`73.8 / 72.6 / 77.5`）；接入 $k=5$ 积累的更高质量经验库后，**零额外探针即可稳定提分 +0.9（Code）、+4.4（Web）、+5.1（Office）**，验证了“更充分的任务级探索能切实升级改进器本身的能力”。
- **跨基准正向迁移（Figure 7 右）**：把在 JobBench 上攒出的经验库直接喂给 WorkBuddy-Bench 的 $k=1$ 流程，三域在原 $k=1$ 基础上再获 **+0.6 / +0.5 / +2.9 分**（Office 达 `82.4`）。

![Figure 10: Library provenance and the distribution of edits](images/fig10-library-provenance.png)

*Figure 10（原文 Appendix E.2，p.23）：左——被采纳 Harness 中改动文件与历史库的非样板行重合度（血统来源）；右——改动在 C1–C8 八大组件上的实际落点占比。*

- **以“按需改编”而非“机械照抄”为主，且 C6/C7 占半壁江山（Figure 10）**：在改动文件中，带历史库血统（重合 ≥5%）的比例从 LAB / WB-office 的 **22%** 到 JobBench 的 **47%**；但整段照抄（≥50% 行重合）仅占 **2%–10%**，绝大部分复用形态是 `adapted (5–50%)`（16%–43%）。右图显示改动高度集中于 **C6 Skills（28%–38%）**、**C1 System prompt（8%–38%）**、**C2 Guardrails（7%–26%）**、**C7 Scripts（7%–27%）** 以及 **C8 Plugin（WB-web 20%、WB-code 18%、JobBench 8%）**；而 **C3 Memory 与 C5 Subagents 占比极低**。

![Figure 11: Leave-one-out reuse](images/fig11-loo-reuse.png)

*Figure 11（原文 Appendix E.2，p.24）：离线留一复用（LOO re-run）——整条流跑完后剔除每题自身条目重跑 $k=1$，WB 再涨 +1.9（77.5 → 79.4），JobBench 再涨 +1.7（36.0 → 37.7）。作者谨慎注明此为含后期题库与重复执行因素的离线复用验证，不代表在线收益。*

### 4.4 同模型自编辑、跨模型迁移、工具可靠性与生产级 Harness 对比（Figures 8, 12, 13 & Table 7）

![Figure 8: Same model as executor and editor](images/fig8-same-model.png)

*Figure 8（原文 p.11）：去除“强编辑器（Opus 4.8）带弱执行器”红利后，用**完全同一模型**同时担任执行器与编辑器（OpenCode，$k=2$）的 5 模型 × 3 基准自进化成绩。*

- **不依赖更强编辑器即可自举（Figure 8）**：从开源 GLM-5、Gemini 3.5/3.7 Flash 到前沿 Claude Opus 4.8 / **Claude Opus 5**，全部 5 款模型在 3 个基准（15 个柱对）上**无一例外实现正向自提升**——最强的 **Opus 5** 仍在 WB（`78.9 → 82.2`, +3.3）、JobBench（`62.4 → 67.9`, +5.5）、LAB（`86.7 → 89.7`, +3.0）继续拔高；最弱的 **GLM-5** 自编辑在 LAB 上更是狂涨 **+13.7 pp**（`59.6 → 73.3`）。

![Figure 12: Cross-model transfer on WorkBuddy-Bench](images/fig12-cross-model-transfer.png)

*Figure 12（原文 Appendix E.3，p.24）：跨模型零适配迁移——把专门为 Gemini 3.5 Flash 精修的 Harness 原样套用到其他三个执行器上，GLM-5 在 Code 上暴涨 **+17.3 分**（58.5 → 75.8），Gemini 3.7 Flash 在 Office 上涨 **+6.4 分**（78.8 → 85.2），更强的 Opus 4.8 也获 **+2.6 / +1.1** 正向增益。*

![Table 7: Tool-call frequency and error rate](images/table7-tool-reliability.png)

*Table 7（原文 Appendix E.4，p.25）：单步（$k=1$）前后的平均工具调用次数与工具报错率。Harness² 在三基准上一致大幅压低工具报错率（相对降幅 **−37.5% / −36.8% / −20.0%**，JobBench 从 `14.4% → 9.1%`），而调用次数在 WB 下降（−11.0%）、在复杂长链路的 JobBench / LAB 上升（+19.7% / +21.2%）——说明改进本质是“工具调用更可靠且该查就查”，而非一味缩短轨迹。*

![Figure 13: Comparison with production harnesses](images/fig13-production-harnesses.png)

*Figure 13（原文 Appendix E.5，p.25）：与四大固定生产级 Harness（CodeBuddy、OpenCode、Codex、Claude Code）同模型（Gemini 3.5 Flash）对比。没有任何固定 Harness 能通吃三域（Claude Code 领跑 Code `76.2` 与 Office `78.5`，Codex 领跑 Web `72.5`）；从 OpenCode 起步的 Harness²（$k=5$）全面反超各自领域的最强固定 Harness **+4.6（Code）、+5.8（Web）、+4.9（Office）**。*

### 4.5 正面机制案例与 9 例退分失败全景（Figures 9, 14, 19）

![Figure 9: Case study on JobBench](images/fig9-case-jobbench.png)

*Figure 9（原文 p.12）：JobBench（Producers `task1`）典型成功案例（43.1 → 77.8，+34.7）。Base 失败源于流程缺陷（未跨文件对账、写完未重开核验）；INV 轨道写入 `guardrails.md`（C2）+ `verify_outputs.py`（C7，打开已写 Excel 检查公式渲染值是否为空），DOM 轨道写入 `SKILL.md`（C6，日程/场地/人力/预算对账层级规则）+ `tool_guidance.md`（C4，去货币符号/千分位、websearch 限重试一次），合成后全部 4 处编辑留存并补齐备忘录缺失章节。*

![Figure 19: JobBench all eight components written](images/fig19-case-all8-components.png)

*Figure 19（原文 Appendix E.7，p.29）：Opus 5 自编辑在 JobBench 社科研究助理任务上罕见地**写齐全部 8 个组件**（72.0 → 100.0，+28.0）。针对“研究不断膨胀耗尽预算、临近截止仍未落盘”的通病，最亮眼的是 **C8 Plugin（`deliverable_watchdog.ts`）**：挂载于 `tool.execute.after` 钩子，调用满 25 次且 `output/` 仍空时强制往工具返回里追加 `[watchdog]` 警告逼出草稿（永不阻塞、只追加），配合 **C5 Subagent** 在独立上下文压缩文献为小表、**C3 Memory** 固化调查权重与映射事实。此外 Appendix E.7（Figures 15–18, p.27–28）还展示了禁伪文本工具调用（Code `60.0 → 100.0`）、锁死聚合粒度与只读清洗（Office `23.6 → 100.0`）、单数据源重算网页状态 + 离线加载校验脚本（Web `64.0 → 100.0`）以及将 Word 修订改为正文删线/加粗以防转文本丢失标记（LAB `44.4 → 94.5`）四例。*

![Figure 14: Failure cases in recursive harnessing](images/fig14-failure-cases.png)

*Figure 14（原文 Appendix E.6，p.26）：**9 例改后反而低于参照分数的退分剖析**，按三大根因分排呈现，是全文最具诊断价值的图表之一：*

1. **盲选器选了更弱的候选（上排 3 例，暴跌 −28 至 −41 分）**：
   - `WB-CODE python_port`（`96 → 55`, **−41**）：候选池已有 95 / 85 / 85 / 80 分现成结果，盲选器却以“实现最朴素完整”挑了 55 分（实际漏渲染列表占位符，9 个单测挂掉）。
   - `WB-WEB ui-state-rebuild`（`100 → 70`, **−30**）：5 个候选里 4 个满分 100，盲选器偏爱第 5 个的审查报告完整度，却踩中一条静态规则“页面状态须全局暴露”。
   - `LAB tax · transfer pricing`（`54 → 26`, **−28**）：盲选器按 Prompt 5 的 FIDELITY 原则挑了“唯一每条发现都能核实”的保守候选，但评分细则奖励的是全面覆盖（77 项挂 57 项，其中 17 项原版全对）——**精确度偏好碾压了召回率**。
2. **错误编辑本身锁死了整个候选池的天花板（中排 3 例，跌 −2 至 −11 分）**：
   - `WB-CODE security`（`50 → 42`, **−8**）：编辑器把原版某次 83 分的小写化做法错判为反模式，硬写规则禁止修改键大小写，导致全部 4 个候选继承后一律只拿 42 分。
   - `WB-CODE performance`（`75 → 64`, **−11**）：编辑器断定 `id()` 缓存已足够且自写了校验脚本连报 3 次 `PASS`，但 4/11 隐藏测试要求按内容等价命中——**“编辑器自己写的 checker 永远抓不住编辑器自己的错误假设”**。
   - `LAB tax · notice of deficiency`（`83 → 81`, **−2**）：从无法打分的参照轨迹里蒸馏出过硬的业务立场（“不要建议申报这笔 $106,153”），恰好与真值 rubric 相反。
3. **非编辑与非选择因素（下排 3 例，跌 −7 至 −34 分）**：
   - `JOBBENCH web administrators`（`31 → 24`, **−7**）：单条全有或全无的高方差二峰项采样波动。
   - `WB-WEB particle boundary`（`44 → 10`, **−34**）：评测裁判本身崩溃（3 个 judge 会话无判决被算作 0 分，原版也中招 3 次）。
   - `JOBBENCH court clerks`（`16 → 8`, **−8**）：编辑器兢兢业业写了 PDF 填表 Skill + 校验脚本且 33/33 字段全验证通过（耗费 85/132 步），但评测细则压根不读那几个 PDF——**编辑成功执行却完全偏离隐含评分重心**。

---

## 5. 局限与读者批判

### 5.1 作者写明的局限与未来方向（Appendix F–G, p.29）

1. **递归改进的额外推理成本**：Propose–Probe–Compose 需要多轮执行器 rollout 与编辑器会话，提高 $k$ 显著增加 token 消耗；并行化虽可缓解延迟但无法消除总算力开销，且当前递归形态与预算 $k$ 需预先静态指定，未做到按任务难度与库相关性自适应早停。
2. **基于执行的反馈天然不稳**：无真值监督下依赖行为对照与模型判断，受执行随机性与共享模型偏置影响，无法保证交付正确性或所采改动必然跨题迁移。
3. **经验库治理粗糙**：目前仅以简单索引目录累加条目，未做长期运行后的重叠组件合并、过时经验淘汰或检索重排。

### 5.2 读者批判与启发（阅读分析，非原文主张）

1. **“工作区确定事实硬编码”混杂了“先探测再重做”与“通用 Harness 进化”的收益**：细读 Appendix H Prompt 1（p.30–31）会发现，作者明令编辑器 *“VERIFIED FACTS ABOUT THIS WORKSPACE ARE THE MOST VALUABLE THING YOU CAN ENCODE ... write the fact itself into the relevant component”*（例如把首轮参照运行好不容易查清的两个文件主键精确映射直接写死进当前任务的 Harness 再重跑）。这意味着任务级单步增益里，有相当一部分本质上是**“把参照运行当成一次免费预勘探，由强编辑器提炼出半成品线索硬写进系统提示/技能后再让执行器重答”**。虽然 Figure 7（左/右）、Figure 10–12 证明了确实存在跨题/跨基准/跨模型的真实复用增益（如跨基准 +0.5~2.9、LOO +1.7~1.9），但主表（Table 1–2）里 +11.5 分的总增益并不能全归功于可迁移的 Harness 工程。
2. **算力公平性仍有缺口——`Best-of-k` 未登上帕累托总 token 图**：Figure 5 虽已补上 `Best-of-k base` 对照，但横轴按超参 $k$ 对齐而非按总 token 算力对齐。实际上 Harness² 在 $k=1$ 时单题就包含 1 次 base + 2 次探针 + 1 次合成重跑（共 4 次执行器 rollout）外加 3 次 Opus 4.8 高推理档代理编辑 + 1 次反思会话，总 token 约为 Base 的 **7–8 倍**（Figure 6）；如果给 `Best-of-N base`（例如 $N=7\sim 8$ 或用同等美元费用直接调 Opus 4.8 执行）画进 Figure 6 的总算力轴，Harness² 在中低预算段是否仍稳居帕累托前沿尚缺直接证据。此外，Figure 6 仅统计了 token 总量而未换算成**美元成本**（编辑器 Opus 4.8 的单价远高于执行器 Gemini 3.5 Flash / GLM-5，按真实账单算，编辑会话成本占比会比 token 占比大得多）。
3. **默认配置存在强编辑器红利与潜在评测同源偏置**：主表（Table 1–2）均用更强的 **Claude Opus 4.8（高推理档）** 替较弱的 Gemini 3.5 Flash 与 GLM-5 改 Harness 和盲选交付物——这一“强带弱”结构不仅解释了为何弱模型 GLM-5 涨幅最大，还引入了一个方法论隐患：**Claude Opus 4.8 同时是 JobBench 的评分裁判（App. B, p.19），而 Gemini 3.5 Flash 既是执行器又是 WorkBuddy-Bench 的 LLM 裁判（p.19）**。尽管 Figure 8 的同模型自编辑实验有效排除了“必须靠更强编辑器”的质疑，但在 JobBench 上由 Opus 4.8 当选择器/编辑器再由 Opus 4.8 当裁判的同家族风格偏好（self-preference）仍未做跨家族裁判交叉核验。
4. **统计显著性与小样本高方差**：JobBench 仅 34 道测试题、WorkBuddy Office 仅 25 题，三轮乱序流的 SD 普遍达 `2.0–4.5` 分（如 Table 1 Gemini+Codex WB Web `74.7 (3.8)` vs Base `72.5 (1.2)`，Table 2 Gemini+Codex JobBench `35.3 (3.5)` vs Base `33.9 (2.6)`），部分配置的 $k=1$ 增益落在 1 倍标准差之内，原文未报告配对显著性检验（如 paired bootstrap / permutation test）。
5. **无裁判场景下的“先验固化风险”本质无解，但可通过反事实探针缓解**：Figure 14 中排案例揭示了一个深刻共性——当所有编辑都源于同一组无真值参照轨迹时，编辑器的隐含先验一旦写进 Skill/Guardrail，就会瞬间污染整个候选池，且其自写的验证脚本天然盲于同一假设。正如作者在 E.6 结尾反思的，下一步必须引入**主动质疑共享假设的对抗性探针（adversarial probes）**，而非仅做顺向修补。

---

## 6. 与相关工作及 Agent 主线的关系

| 论文 | 关系 |
|---|---|
| [Meta-Harness](../%5BArxiv%202603.28052%5D%20Meta-Harness%20%28Stanford%29%20%E2%AD%90/) | 本文核心离线基线（Table 1–2、Figure 6）：在训练集/开发集靠真值评分搜索静态 Harness 后冻结部署；Harness² 走无标签在线流式路线且摊销总算力更低 |
| [ReasoningBank](../%5BICLR%202026%5D%20ReasoningBank%20%28Google%20Cloud%29%20%E2%AD%90/) | 本文核心在线记忆基线（同团队前作）：Harness 冻结，只靠无答案自评蒸馏与检索文本策略；Harness² 升级为可改 8 类可执行组件（含 Skill/Script/Plugin）并升级改进器本身 |
| [Rethinking-Harness-Evolution](../%5BArxiv%202607.12227%5D%20Rethinking-Harness-Evolution%20%28UW-AI2%29/) | 本文 `Harness Scaling` 基线来源：单题内无状态、无分域、无库在线改写 Harness；本文证明补齐双域提议 + 行为对照合成 + 跨题经验库后可消除其 7/12 组退化 |
| [RHI](../%5BArxiv%202607.15524%5D%20RHI%20%28Sakana%20AI-Berkeley%29%20%E2%AD%90/) | 同样面向无真值在线递归改进，但作用于 Agent Workflow 并依赖成对输出打分，无跨题改进器更新与测试时扩展研究（Table 4） |
| [JIT-Agent](../%5BArxiv%202608.25593%5D%20JIT-Agent%20%28NUS-NTU%29%20%E2%9C%85/) | 结合离线有监督训练编辑器 + 在线流式即时生成 Harness（Table 4 标为 `Both`）；Harness² 全程免训练、免真值标签 |
| [HSAD](../%5BArxiv%202610.13000%20TR%5D%20HSAD%20%E2%9C%85/) | 同期互补路线：HSAD 靠离线全臂试跑与后见特权教师把逐输入结构化建议蒸馏进 4B/8B 轻量顾问（测试期极便宜，但依赖大量离线真值试跑）；Harness² 零离线训练、无真值在线重资产改写完整可执行 Harness |
| [RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/)、[BaseRSI](../%5BArxiv%202611.24578%5D%20BaseRSI%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-NUS%29%20%E2%9C%85/) | 同属 Harness 递归自进化谱系，但均依赖留出验证集真值验收（BaseRSI 更进一步免反传将规则写进 VLM 权重）；Harness² 聚焦闭源/冻结模型在无判分器开放世界的纯外置脚手架双层递归 |
| [DGM](../%5BArxiv%202505.22954%5D%20DGM%20%28Sakana%20AI%29%20%E2%AD%90/)、[Hyperagents](../%5BArxiv%202603.19461%5D%20Hyperagents%20%28Meta%29%20%E2%AD%90/) | 开放式代码级 RSI 先驱（靠基准分驱动进化与元改进过程可编辑）；Harness² 把“既改执行体又改改进机制”的思路迁移到无外部评分的在线单遍任务流 |

---

## BibTeX

来自 arXiv 官方导出（2026-12-03 核对）：

```bibtex
@misc{xu2026harness2recursiveagentharnessing,
      title={Harness^2: Recursive Agent Harnessing for an Open World},
      author={Ruiyao Xu and Yanfei Chen and Zhongying CuiZhu and Bhavana Dalvi Mishra and Yifei Ming and Han Yu and Rujun Han and Chen-Yu Lee and Tomas Pfister},
      year={2026},
      eprint={2610.14224},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2610.14224},
}
```
