# Fail Loudly: An Auditable Runtime for Agentic Data Analysis (RADAR)

| 元信息 | |
|---|---|
| **标题** | Fail Loudly: An Auditable Runtime for Agentic Data Analysis |
| **作者** | Hanxu Yan, Langxuan Deng, Zhengle Wang, Yibo Wang, Chunwei Liu† |
| **机构** | Independent Researchers；Purdue University |
| **发表** | arXiv 预印本（`2609.32528v1`，2026-09-26，12 页，cs.AI，无附录） |
| **arXiv** | [arXiv:2609.32528](https://arxiv.org/abs/2609.32528) |
| **代码 / 数据** | 论文原文及链接均未公开代码/数据仓库 URL |
| **类型** | 系统 / 运行时架构论文（面向多步异质文件数据分析智能体的可审计运行时 + 三基准静默错误审计） |
| **Zotero** | 待补录（本次仅写入本地仓库笔记，未操作 Zotero；见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整通读 + 全图表视觉核验（2026-12-03 通读 `v1` 全文 12 页，含 p.1–9 正文、全部 5 张图与 5 张表及 p.10–12 参考文献，已通过高分辨率裁剪图逐像素核验 Figure 1A–C 与 Figure 3–5 中网页端缺失的完整数字）。

## 一句话总结

针对 LLM 数据分析智能体“代码执行成功但暗中选错数据源、范围、表连接键或解析逻辑”导致**静默错误（silent errors）**的核心痛点，**RADAR** 设计了一套**无需训练的可审计运行时（auditable runtime）**：通过**保留来源位置与观察覆盖度的探索模块**、**显式声明输入与参数的 8 类类型化算子**，以及**基于执行记录与覆盖度证据的预执行校验 / 诊断反馈 / 有界内部修复**，让分析错误在传播前“响亮失败（fail loudly）”并交由 Agent 修正。在 **KramaBench**、**DA-Code** 和 **DABStep** 共 **1,054 题**上（统一 `DeepSeek-V4-Flash` 底座），RADAR 分别取得 **0.723**（Full Input，相对最强基线 `+35.9%`）、**0.747**（Oracle Input，`+28.8%`）、**52.9%**（`+14.0%`）和 **52.4%**（`+59.3%`）的全面最优成绩，同时将 1,054 题上的静默错误从 DS-STAR 的 **405 例降至 289 例（`-28.6%`）**、未交付从 **84 例降至 24 例**，KramaBench API 成本（`$1.16` / `$0.91`）与均值延迟（`89s` / `67s`）亦明显低于各自最强基线。

## 核心贡献

1. **三基准 580 例零分轨迹的静默错误实证审计（Sec 1 & Sec 4.3，Figure 1 & Figures 3–4）**：对主流迭代校验型智能体 DS-STAR 在 1,054 题中的 580 次零分运行审计发现，**405 次（`69.8%`）**在未报任何失败的情况下返回了看似正常的错误结果；论文将其按主因划分为 `Scope / selection`（171，`29.5%`）、`Transformation`（120，`20.7%`）、`Calculation`（78，`13.4%`）、`Output`（26，`4.5%`）、`Unsupported data`（10，`1.7%`）及 `Other failures`（175，`30.2%`），为后续运行时诊断提供了清晰靶点。
2. **保留证据覆盖度与源范围的探索—执行解耦架构（Sec 2–3，Figure 2 & Table 1 & Algorithm 1）**：离线构建含 `Source card`（含观察覆盖度）、`Source group` 与多字段检索索引的 `Source Map`；在线按 evidence needs 做多视野 BM25 秩融合检索，并向执行层同时交付带位置/覆盖度标记的证据 $E_q$ 与保留同组全部文件的完整范围 $X_q$；执行期通过 8 类类型化算子积累 `Shared state`，仅在覆盖度完备条件 $\operatorname{Complete}(T, c)$ 等证据充分时触发硬拒绝，避免局部预览误杀。
3. **跨三基准、三底座的强泛化与机制拆解（Sec 4，Tables 2–5，Figures 3–5）**：在 KramaBench（跨 `DeepSeek-V4-Flash`、`GPT-5.6 Luna`、`GPT-4.1-mini` 及 Full/Oracle 两种输入设定）、DA-Code（500 题）和 DABStep（450 题，Hard 子集从 `22.8%` 跃升至 `47.1%`）上全面领先；将有效交付中的静默错误率从 `41.8%` 降至 `28.1%`（其中 `Transformation` 错误从 `12.4%` 骤降至 `3.7%`）；消融证实探索模块对跨湖寻源（KramaBench `-10.7` pp）最关键，运行时校验对多步复杂推理（DABStep `-10.2` pp）最关键。

## 对我们的用处

- **按「未交付 vs 静默错误五分类」拆解多步 Agent 评测失败**：评测文件型或工具型数据分析 Agent 时，单看端到端得分无法区分“跑挂了/未输出”与“看似正常却算错”。可借鉴论文的两层审计口径：先统计 `Not delivered` 与 `Silent error` 占比，再将静默错误拆为 `Scope / selection`、`Transformation`、`Calculation`、`Output`、`Unsupported data`，直接定位能力瓶颈到底在寻源范围、表关联转换还是输出契约。
- **把“局部预览”与“全量枚举”显式编码进 Agent 状态，避免上下文丢失与误拒**：上游检索/文件摘要常丢失来源页码/表名以及“这是抽样预览还是全量扫描”的元信息，导致后续步骤基于幻觉或残缺假象做连接和过滤。在构建 Agent 上下文时，应同时传递（a）带来源定位与覆盖度标识的可见证据 $E_q$，与（b）保留整组关联文件的可执行范围 $X_q$；并且仅当某列完成无截断枚举（$\operatorname{Complete}(T, c)$）时才允许校验器凭“值不存在”硬拒绝查询。
- **用类型化算子外显隐式决策，低成本拦截高频低级错误**：不微调模型权重，而是要求 Agent 通过带显式 `inputs`、`output` 与参数字段的类型化接口提交操作（尤其是多表 join、列名引用与最终产物提交），就能在执行前拦截无配对键的多行笛卡尔积、无效列名、以及格式化产物违约，将 `Transformation` 类静默错误大幅压低；同时注意，这类运行时校验无法自动修复最初的语义选错或作用域理解偏差（`Scope / selection` 仍是最大残余误差）。

---

## 1. 问题定位与静默错误审计（Sec 1 & Figure 1）

LLM 数据分析智能体在把自然语言问题转译成代码时，必须在**数据源选择、分析范围、字段语义与统计定义**上做出隐式承诺。即使代码执行零报错，错误承诺也会触发**静默错误（silent errors）**——产生表面格式规整、看似合理实则答非所问的输出，并沿着多步计算流水线继续污染下游。

![Figure 1: Silent errors and runtime interventions by RADAR](images/fig1-silent-errors.png)

*Figure 1（原文 p.2）：DS-STAR 在三基准 580 次零分运行中的失败构成（A），以及两类典型静默错误上基线与 RADAR 的对比（B、C）。*

- **Panel A（580 次零分运行构成）**：对具备文件分析与迭代校验机制的 `DS-STAR` 在 KramaBench（104 题）、DA-Code（500 题）、DABStep（450 题）共 1,054 题上的 **580 次零分运行**做主因审计，其中 **405 次（`69.8%`）为静默错误**：
  - `Scope / selection`：**171 次（`29.5%`）**——最主要错误来源（选错文件、时间/条件范围或关联范围）；
  - `Transformation`：**120 次（`20.7%`）**——第二大错误来源（无键笛卡尔合并、类型解析/缺失值清洗出错、inner join 静默丢行）；
  - `Calculation`：**78 次（`13.4%`）**——统计口径或计算公式偏差；
  - `Output`：**26 次（`4.5%`，图例计数 26 / 580）**——输出结构/类型不符合交付要求；
  - `Unsupported data`：**10 次（`1.7%`，图例计数 10 / 580）**——缺乏来源支撑或臆造数据；
  - `Other failures`：**175 次（`30.2%`）**——其余零分失败（含显式报错与未交付等）。
- **Panel B（无配对键合并导致 25 行笛卡尔积伪表）**：任务要求并排给出父母最高学历 Top-5（`Top-5 maternal and paternal qualifications`）。基线分别取 `M=top5(mother)`（5 行）与 `F=top5(father)`（5 行）后直接调用 `merge(M, F)`，产出看似规整的 **25 行 CSV**（把母亲第 1 名 `Secondary... 1069` 与父亲前 5 名全部配对，错配标记 `✗`）。RADAR 在预执行 `VALIDATION` 阶段检测到「两个输入均为多行表且缺少配对键（`no pairing key → reject the merge`）」，拒绝执行并提示修正行对应关系，Agent 随即为两侧附加 `rank 1...5` 并按等秩配对，产出精确匹配金标准的 5 行结果（`✓`）。
- **Panel C（数字解析与年份键不匹配导致隐藏状态腐化）**：任务要求按 `|z-score|` 找出最异常的地区-年份。基线 `read_csv(..., sep="\t")` 顺利读表后，用 `float(value_replace(" " → ""))` 清洗数值却漏掉千分位逗号，导致 `"3,512"` 转成 `NaN`，随后 `fillna(0); sum(...)` 将其静默变成合法的 `0`；更隐蔽的是源数据中 `2018` 年写成了 `"038"`，基线 `int("038") → 38` 后做 `inner_join(year)`，直接丢弃 `2018` 年（年份覆盖从 `24 → 23 years`），最终算出错误的 `Alaska, 2023 ✗`。RADAR 则为每一步保留输入、操作参数与观察状态，在 `EXECUTION RECORD` 中显式记下 `"038" read as 38` 与 `coverage = 23/24, missing_year = {2018}`，驱动 Agent 修复 `38 → 2018` 并重算（`joined: 24 / 24 years → Northwest, 2020 ✓`）。

---

## 2. RADAR 整体架构与方法机制（Sec 2–3, Figure 2, Table 1, Algorithm 1）

RADAR 将智能体数据分析拆解为**离线数据源建模**、**在线查询感知探索**与**可审计类型化执行闭环**三大阶段，在保持「语义解释权留给 LLM」的同时，把「可验证的数据状态与操作约束校验」下沉到运行时。

![Figure 2 编号红框标注](images/annotated/fig2-overview-boxes.png)

*Figure 2（原文 p.3，红框标注版；[原图](images/fig2-overview.png)）：RADAR 端到端系统架构，连接证据保留探索（❶–❷）与可审计运行时执行（❸）。*

- **`[1]` Source Map Construction（离线数据源建图，Sec 2.1）**：针对异质数据湖（CSV / PDF / TXT / HTML / Excel / JSON），按可寻址单元（工作表、表索引、JSON pointer、文档章节）剖析结构与代表性内容，写入含**观察覆盖度**（全量 vs 受剖析预算限制）的 `Source card`，合并同工作簿/路径模式/兼容表为 `Source group`（$\mathcal{G}$），并跨路径/列名/值/描述文本建立检索索引。
- **`[2]` Query-Aware Exploration（查询感知探索，Sec 2.2）**：LLM 将自然语言问题 $q$ 拆解为若干 `Evidence needs`；结合 $q$ 与各需求形成多检索视图，经多字段 BM25 秩融合从 `Source Map` 召回 `Candidate groups`（$K_q$），再由 LLM 筛选出 `Selected groups`（$G_q$）。最后沿两个独立通道交接给执行层：定位精读后附带文件位置与采样覆盖度的 `Evidence`（$E_q$），以及保留所选组**全部成员文件**（含未展示证据的文件）的 `Source scope`（$X_q$）。
- **`[3]` Agent Context & Typed Operator Batch（类型化算子批次提交，Sec 3.1 & Table 1）**：Agent 基于当前 `Query`、`Evidence` 与 `State` 每次可一次提交多个算子组成的 `Operator batch`，涵盖 `Discover / Bash / Scan / UnionScan / Probe / Query / Python / Answer` 共 8 类。关键在于像 `Query` 这样的算子必须显式声明 `inputs`（如 $T_1, T_2$）、操作（`SQL`）与 `output`（$T_3$），使后续操作引用关系与中间依赖完全透明，且批内前序 `Probe` 更新的状态可立即服务于同批后续 `Query`。
- **`[4]` Validation Checks & Optimization（预执行校验与优化，Sec 3.2 & Algorithm 1）**：运行时依据 `Shared state` 中已记录的输入观测，依次运行 `Schema checks`、`Evidence checks` 与 `Submission checks`。只有当 SQL 匹配支持结构且所需证据完备（如 $\operatorname{Complete}(T, c)$）时才执行硬拒绝（`Reject`），不满足条件则跳过规则避免误报；通过校验后可执行查询优化并沿 `Pass` 分支推进。
- **`[5]` Answer / Execute, Bounded Repair & Execution Record（执行、有界修复与记录留存，Sec 3.1 & 3.3）**：`Answer` 算子校验结果类型与产物文件要求后结束任务；`Execute` 阶段执行 SQL 或代码，若遇到 SQL 执行报错或数据加载失败/异常，可触发带**数据源不变约束**的**有界内部修复（Bounded repair）**（若候选修复改变了底层输入数据源集合或无法解析源集合则直接拒绝，且双版本 SQL 均写入记录）。每次调用均产出 `Execution record`（操作、结果表 $T_3$ 及 schema/行数等观测）。
- **`[6]` Diagnostic Feedback & Shared State（诊断反馈与共享状态闭环，Sec 3.3）**：无论是预执行 `Reject` 产生的显式冲突（冲突原因、支撑观测、修改提示），还是执行后发现的可疑状态（如筛选/连接返回 0 行时的连接键与值诊断），均汇总为 `Diagnostic feedback`，与 `Evidence`、`Source scope`、`Data & artifacts`、`Execution history` 一并沉淀到 `Shared state`，再通过 `Feedback` 回流到下一轮 `Agent context`。

### 2.1 保留证据的探索（Sec 2.1–2.2）

- **多视野多字段秩融合（Eq. 1，p.4）**：为避免不同索引字段（路径名、列与值、描述文本等 $f \in \mathcal{F}$）上的 BM25 原始分值量纲不可比，对于每个检索视图 $v$（仅含 $q$，或 $q$ 配对一条 evidence need），RADAR 将各字段上的排名 $\operatorname{rank}_{v,f}(g)$ 转为倒数秩分数后求和（$\kappa > 0$ 为平滑偏置）：
  $$s_v(g) = \sum_{f \in \mathcal{F}} \frac{1}{\kappa + \operatorname{rank}_{v,f}(g)}$$
  随后交错合并各视图排序（保留每个组首次出现位置）得到候选组集 $K_q \subseteq \mathcal{G}$，交由 LLM 结合成员路径、字段/值摘要、Source Card 预览与匹配文档段落选出 $G_q \subseteq K_q$。
- **证据与完整文件范围的双路交付**：表格类数据结合 Source Card 结构与词法/语义匹配抽取原行，文本类按相关性排序段落并保留列表/表格邻接上下文，产出带文件定位与「已检查/已展示/受限省略部分」声明的 $E_q$；同时通过下式保留 $G_q$ 中全部文件（包括初始未被摘录的文件），供后续按需 `Scan` 或 `Probe` 深入核查：
  $$X_q = \bigcup_{g \in G_q} \operatorname{Files}(g)$$

### 2.2 类型化算子、预执行校验与有界修复（Sec 3.1–3.3, Table 1, Algorithm 1）

![Table 1: Typed operators, their main arguments, and runtime observations](images/table1-operators.png)

*Table 1（原文 p.5）：RADAR 定义的 8 类类型化算子及其核心结构参数与运行时留存的观测信息。*

- **字面量覆盖完备性条件（Sec 3.2，p.5）**：面对等值过滤条件 $T.c = v$，运行时并非看到预览里没有 $v$ 就盲目报错。设 $L_{T,c}$ 为 `Probe` 返回的表 $T$ 文本列 $c$ 的非空值列表，$d_{T,c}$ 为去重非空值总数，$\tau$ 为枚举上限，仅当满足下式时才判定观测完备：
  $$\operatorname{Complete}(T, c) \iff 0 < d_{T,c} \le \tau \land |L_{T,c}| = |\operatorname{set}(L_{T,c})| = d_{T,c}$$
  当且仅当 $\operatorname{Complete}(T, c)$ 成立且字面量 $v \notin \operatorname{set}(L_{T,c})$ 时，运行时才 `Reject`（例如完整列枚举只有 `USA` 和 `Canada`，则拒绝 `country = 'United States'` 并把实测值列表回传给 Agent）；若仅来自部分预览，则因证据不足跳过该规则。
- **其他预执行校验（Algorithm 1，p.5）**：按固定循环遍历每条 `Query` 规则 $r$——先验 SQL 结构支持性，再从共享状态 $S$ 提取输入观测 $e$ 并校验证据是否充足，命中拒绝条件则返回 `Reject(conflict, supporting observations, revision hints)`。具体还包括：**字段绑定检查**（拒绝未在已知输入 schema 或查询别名中出现的列名）、**多行隐式连接检查**（多行表之间无配对条件合并时要求显式配对键或明确声明交叉连接，直接阻断 Figure 1B 的 25 行笛卡尔积）、**提交契约检查**（`Answer` 校验声明 `result_type` 与产物文件是否齐备）。
- **后置建议型诊断与受约束修复（Sec 3.3，p.5–6）**：对已通过预检查并执行但出现可疑结果的查询（例如带过滤或连接的 `Query` 返回 0 行），运行时会检查所涉条件值与连接键并将诊断随空结果一并告知 Agent（由于空结果在部分业务下合法，交由 Agent 决定是否接受或改写）；对于 SQL 执行失败或数据加载异常触发的 `Bounded repair`，虽然借助 LLM 结合报错与源观测尝试内部修复，但运行时会校验候选 SQL 的底层数据源集合——**一旦数据源与原查询不一致或无法提取源集合即予拒绝**，防止修复把分析悄然偷换成另一份数据。

---

## 3. 实验设置与核心结果（Sec 4, Tables 2–5, Figures 3–5）

- **基准与总规模（Sec 4.1，1,054 题）**：
  - **KramaBench**（`104` 题，跨 Archaeology、Astronomy、Biomedical、Environment、Legal、Wildfire 6 大数据湖领域）：设 `Full Input`（从完整数据湖寻源）与 `Oracle Input`（直接提供金标准源文件）。
  - **DA-Code**（`500` 题）：涵盖 Data Wrangling、ML、EDA（按题数加权汇总 79 Data Insights + 73 Data Manipulation + 70 Statistical Analysis + 78 Visualization = 300 题）以及 Easy / Medium / Hard 分层。
  - **DABStep**（`450` 题，结构化与非结构化金融数据）：含 `72` 题 Easy 与 `378` 题 Hard（Hard 占比 **84%**）。
- **基线与实现口径**：对比 6 套主流智能体系统（`DS-Guru`、`smolagents DR`、`AutoGen`、`Data Interpreter`、`DA-Agent`、`DS-STAR`）及 KramaBench 人类专家参考（`0.768`）；主实验全部统一采用 **`DeepSeek-V4-Flash (Preview)`**（`temperature = 0`），每个任务最多 **25 轮主智能体决策**；KramaBench Full Input 额外测试 **`GPT-5.6 Luna`**（高推理强度）与 **`GPT-4.1-mini`**（`2025-04-14` 快照，用于排查污染风险）；每题均值延迟已将离线预处理时间按查询数量摊销计入。

### 3.1 主基准成绩、效率与跨底座表现（Tables 2–4）

![Table 2: End-to-end scores and resource use on KramaBench across backbone models](images/table2-kramabench.png)

*Table 2（原文 p.7）：KramaBench 上跨底座模型与两种输入设定（Full Input / Oracle Input）的 6 领域得分、加权 Overall、API 成本（$）与每题均值延迟（s）。*

- **KramaBench 全面领跑且大幅降本提速（Table 2）**：
  - **Full Input + `DeepSeek-V4-Flash`**：RADAR 取得 Overall **`0.723`**，包揽全部 6 个领域第一，比最强基线 `smolagents DR`（`0.532`）高 **+0.191（相对 `+35.9%`）**、比 `DS-STAR`（`0.484`）高 **+0.239**；总 API 费用 **`$1.16`**、均值延迟 **`89s`**，分别仅约为 `smolagents DR`（`$6.38` / `636s`）的 **1/5.5** 和 **1/7.1**，也远省于 `DS-STAR`（`$3.47` / `307s`）。
  - **Oracle Input + `DeepSeek-V4-Flash`**：即便给所有系统直接提供金标准源文件，RADAR 仍以 **`0.747`** 拿下全部 6 域第一，领先最强基线 `DS-STAR`（`0.580`）**+0.167（相对 `+28.8%`）**，逼近专家人类 Full Input 参考（`0.768`）；成本 **`$0.91`**、延迟 **`67s`**（对比 `DS-STAR` `$0.93` / `245s`）。值得注意的是，RADAR 从 Oracle 退到 Full Input 仅掉 `0.024`（`0.747 → 0.723`），而 `DS-STAR` 掉落 `0.096`（`0.580 → 0.484`），表明 RADAR 的优势既来自更准的探索寻源，更来自拿到正确文件后的执行期校验与防错能力。
  - **跨底座鲁棒性**：换用 `GPT-5.6 Luna`（`0.738` vs 次优 `DA-Agent` `0.610`、`$1.24 / 75s`）和更早快照的 `GPT-4.1-mini`（`0.460` vs 次优 `DS-STAR` `0.359`、`$2.29 / 47s`），RADAR 在各自设定下均保持 Overall 第一（`GPT-4.1-mini` 下除 Wildfire `0.406` 低于 `DS-STAR` `0.453` 外，其余 5 域全胜）。

![Table 3: DA-Code mean scores on 500 tasks](images/table3-dacode.png)

*Table 3（原文 p.8）：DA-Code（500 题）各任务类型、难度层级、Overall 均分及结果完成率（%）。*

![Table 4: DABStep accuracy](images/table4-dabstep.png)

*Table 4（原文 p.8）：DABStep（Easy 72 题、Hard 378 题、Overall 450 题）准确率（%）。*

- **DA-Code（Table 3）**：RADAR Overall 达 **`52.9%`**，比最强基线 `DS-STAR`（`46.4%`）高 **+6.5 pp（相对 `+14.0%`）**，且在所有子项全部第一；其中 **Data Wrangling 增幅最大（`42.4%` vs `DS-STAR` `33.6%`，`+8.8 pp`）**，直接呼应 RADAR 对源数据探查和表转换校验的设计重点；Completion 达 **`98.4%`**。
- **DABStep（Table 4）**：RADAR Overall 达 **`52.4%`**，比 `DS-STAR`（`32.9%`）高 **+19.5 pp（相对 `+59.3%`）**。增量高度集中在占基准 **84%** 的 **Hard 子集（378 题）**：RADAR 达到 **`47.1%`**，是 `DS-STAR`（`22.8%`）的 **两倍以上（`+24.3 pp`）**，完全覆盖了在 Easy 子集（72 题）上 **`-5.5 pp`** 的小幅回落（`80.6%` vs `DS-STAR` `86.1%`）。

### 3.2 静默错误与未交付审计（Sec 4.3, Figures 3–4）

![Figure 3: Non-delivery and silent errors across systems on each benchmark](images/fig3-error-rates.png)

*Figure 3（原文 p.7）：7 套系统在三个基准上的未交付（蓝色）与静默错误（橙色）堆叠比例及合并失效率（%）。*

逐一核对 Figure 3 可得各系统在三个基准上的完整比例（合并率 = 未交付率 + 静默错误率；括号内按基准题数折算精确整数题数）：

| 系统 | KramaBench (`n=104`) 未交付 / 静默 / 合计 | DA-Code (`n=500`) 未交付 / 静默 / 合计 | DABStep (`n=450`) 未交付 / 静默 / 合计 |
|---|---|---|---|
| `DS-Guru` | `76.9%` / `5.8%` / **82.7%** | `37.4%` / `37.4%` / **74.8%** | `60.7%` / `31.6%` / **92.2%** |
| `smolagents DR` | `18.3%` / `21.2%` / **39.4%** | `5.6%` / `46.2%` / **51.8%** | `61.8%` / `18.2%` / **80.0%** |
| `AutoGen` | `19.2%` / `37.5%` / **56.7%** | `16.2%` / `39.0%` / **55.2%** | `31.8%` / `43.8%` / **75.6%** |
| `Data Interpreter` | `21.2%` / `46.2%` / **67.3%** | `16.2%` / `48.0%` / **64.2%** | `36.2%` / `52.2%` / **88.4%** |
| `DA-Agent` | `35.6%` / `8.7%` / **44.2%** | `3.0%` / `37.4%` / **40.4%** | `44.2%` / `26.9%` / **71.1%** |
| `DS-STAR` | `15.4%` / `27.9%` / **43.3%** | `6.4%` / `26.8%` / **33.2%** | `8.0%` / `53.8%` / **61.8%** |
| **`RADAR`** | **`0.0%`** / **`10.6%`** / **10.6%** | **`2.4%`** / **`22.2%`** / **24.6%** | **`2.7%`** / **`37.1%`** / **39.8%** |

- **全库 1,054 题总账**：RADAR 将静默错误从 `DS-STAR` 的 **405 例降至 289 例（`-28.6%`）**（`11 + 111 + 167 = 289` vs `29 + 134 + 242 = 405`），未交付从 **84 例降至 24 例（`-71.4%`）**（`0 + 12 + 12 = 24` vs `16 + 32 + 36 = 84`；其中 KramaBench 实现 **0 未交付**）；两项合并占比由各基线的 `46.4%–83.0%` 降至 **`29.7%`**（`313 / 1,054`）。

![Figure 4: Silent-error rates by category among delivered tasks for DS-STAR and RADAR](images/fig4-silent-error-categories.png)

*Figure 4（原文 p.8）：在有效交付任务（substantive deliveries）中，DS-STAR（970 题）与 RADAR（1,030 题）按 5 类错误划分的静默错误率（%）。*

- **按错误类型拆解（Figure 4 & Figure 1A 交叉核验）**：在所有实质性交付任务中，静默错误率由 DS-STAR 的 **`41.8%`**（`405/970`）降至 RADAR 的 **`28.1%`**（`289/1030`）：
  - **`Transformation`（数据转换）降幅最大**：从 **`12.4%`**（`120/970`）降至 **`3.7%`**（`38/1030`，绝对降 `8.7 pp`、相对降 `70.2%`），直接印证运行时对表连接关系与中间执行状态的校验效果；
  - **`Output`（输出格式）相对降 `45.7%`**：从 **`2.7%`**（`26/970`）降至 **`1.5%`**（`15/1030`），与 `Answer` 提交契约校验吻合；
  - **`Calculation`（计算逻辑）**：从 **`8.0%`**（`78/970`）降至 **`6.4%`**（`66/1030`）；
  - **`Scope / selection`（范围 / 数据选择）仍居首位**：仅从 **`17.6%`**（`171/970`）降至 **`15.6%`**（`161/1030`），仍占 RADAR 全部残余静默错误的过半比例（`161 / 289 ≈ 55.7%`）；
  - **`Unsupported data`（无依据数据）**：从 **`1.0%`**（`10/970`）微降至 **`0.9%`**（`9/1030`）。

### 3.3 组件消融分析（Sec 4.4, Table 5 & Figure 5）

![Table 5: Ablation results across the three benchmarks](images/table5-ablation.png)

*Table 5（原文 p.9）：移除保留证据的探索（仅保留文件元数据，不给初始表/文档证据）或移除运行时校验（关闭检查、反馈与内部修复）后的基准得分下降情况。*

![Figure 5: Silent-error rates under component ablations](images/fig5-ablation-silent-errors.png)

*Figure 5（原文 p.9）：两种消融设置下各基准全体任务的静默错误率变化（%）。*

- **两个模块各司其职且不可偏废**：
  - 移除 **evidence-preserving exploration** 对 **KramaBench 打击最大**（`72.3 → 61.6`，`-10.7 pp`），全库静默错误从 **`289` 例暴增至 `409` 例**（KramaBench `10.6% → 25.0%`、DA-Code `22.2% → 34.4%`、DABStep `37.1% → 46.9%`），说明跨异质数据湖的准确寻源与初始证据保真是防止“一开始就看错表/读错段”的前提；
  - 移除 **runtime validation** 对 **DABStep 打击最大**（`52.4 → 42.2`，`-10.2 pp`），全库静默错误从 **`289` 例增至 `377` 例**（KramaBench `10.6% → 22.1%`、DA-Code `22.2% → 31.6%`、DABStep `37.1% → 43.6%`），说明在长链多步分析中，执行期校验、诊断反馈与有界修复对遏制中间错误滚雪球至关重要。

---

## 4. 读者批判与局限分析（分析，非原文主张）

1. **`Scope / selection` 仍是运行时校验难以根治的硬骨头（Figure 4 & Sec 4.3）**：虽然 `Transformation` 静默错误剧降 70.2%（`12.4% → 3.7%`），但 `Scope / selection` 仅从 `17.6%` 降到 `15.6%`，依然占 RADAR 全部 289 例静默错误的约 **55.7%**（`161/289`）。原因在于只要 Agent 选中的文件、时间段或字段在 schema 上确实存在且满足局部非空，运行时无法仅凭观测判断该选择是否违背题目的真实业务语义（如“选了营业收入而非净收入”“漏了一个隐含条件”）。
2. **DABStep Easy 题降分未获解释（Table 4）**：在 DABStep Easy（72 题）上 RADAR 准确率（`80.6%`）比 `DS-STAR`（`86.1%`）低 **`5.5 pp`**。原文只指出 Hard 题的大幅提升抵消了 Easy 题的下降，并未分析简单题掉点的具体案例——可能源自类型化算子批次开销/拒绝重跑消耗了有限的 25 轮决策预算，或探索阶段的多需求拆解在简单单源题上引入了多余文件干扰。
3. **预执行校验覆盖面集中在 SQL 子结构与可枚举列（Sec 3.2 & Table 1 & Sec 6）**：字面量覆盖拒绝严格依赖 `Probe` 对文本列的无截断全量枚举（$\operatorname{Complete}(T, c)$，$d_{T,c} \le \tau$）及特定 SQL 结构；而对于开放灵活的 **`Python` 算子**（常用来做自由 pandas 转换与科学计算，如 Figure 1C 中基线的 `fillna(0)` 问题），原文未说明是否具备与 SQL `Query` 等价的细粒度预执行结构检查，这意味着大量复杂计算若绕道 `Python` 算子执行，仍主要依赖后置输出观测与人工/模型自查。
4. **“未交付”统计口径微差与静默错误审计协议透明度不足（Table 3 vs Figure 3 & Sec 4.3）**：Table 3 给出 DA-Code 上 RADAR 与 DS-STAR 的 `Completion` 分别为 `98.4%` 与 `96.8%`（对应未完成率 `1.6%`、`3.2%`），但 Figure 3 报告两者的 `Not delivered` 分别为 `2.4%` 与 `6.4%`（差约一倍），对应“实质性交付（substantive deliveries）”和文件级“完成”采用了不同判定边界；此外原文未说明 580+ 零分轨迹的 5 类主因标签是由人工专家还是 LLM 标注、是否做过标注员间一致性检验，也未开源具体标注样本与代码仓库。
5. **跨底座实验范围与成本/统计细节有限（Sec 4.1 & Sec 4.5 & Table 2）**：`GPT-5.6 Luna` 与 `GPT-4.1-mini` 仅在 KramaBench Full Input 上验证，未在 DA-Code、DABStep 及 Oracle Input 上展开；Table 2 未单独拆分离线 `Source Map` 构建的预处理开销（仅说明按查询摊销进均值延迟），且全部成绩均为单次确定性（`temperature=0`）点估计，未提供多次重复或显著性检验，也缺乏对 25 轮预算下因 `Reject` 引发额外交互轮次的专门统计。

---

## BibTeX

```bibtex
@article{yan2026radar,
  title={Fail Loudly: An Auditable Runtime for Agentic Data Analysis},
  author={Yan, Hanxu and Deng, Langxuan and Wang, Zhengle and Wang, Yibo and Liu, Chunwei},
  journal={arXiv preprint arXiv:2609.32528},
  year={2026},
  url={https://arxiv.org/abs/2609.32528}
}
```
