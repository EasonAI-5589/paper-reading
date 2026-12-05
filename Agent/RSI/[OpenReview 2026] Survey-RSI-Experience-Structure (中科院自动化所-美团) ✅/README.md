# When, Where, and How Experience Becomes Structure: Mechanisms for Recursive Self-Improvement in LLM Agents

| 元信息 | |
|---|---|
| **标题** | When, Where, and How Experience Becomes Structure: Mechanisms for Recursive Self-Improvement in LLM Agents |
| **作者** | Siqi Dai\*, Jingqing Ruan\*†, Bin Zhang†‡, Zhiwei Xu, Lin Cheng, Ke Zeng, Zhongda Su, Feng Hong, Nan Jia, Wenxuan Shi, Dapeng Li, Chuanchen Luo, Yiqun Chen, Zongyang Ma, Xue Yan, Yang Li, Mingzhe Xing, Hangyu Mao, Bowei Dai, Zhizhao Zeng, Guoliang Fan（\* 共一，† Project Lead，‡ 通讯） |
| **机构** | 中科院自动化所 · 美团 · 山东大学 · 人民大学 · 中科院微电子所 · 上海交大 · NTU · 理想汽车 · 华科 · 中科院计算所 · 清华 |
| **发表** | OpenReview Archive Direct Upload（2026-11-04 公开，非会议录用；截至 2026-12-05 arXiv 未检索到） |
| **链接** | [OpenReview X8epsNeCZk](https://openreview.net/forum?id=X8epsNeCZk)（正文 32 页 + 参考文献，共 42 页，CC BY 4.0） |
| **代码 / 资源** | 原文未列代码仓 |
| **类型** | RSI 综述（冻结权重下 Prompt / Memory / Skill / Harness 四组件的经验沉淀机制） |
| **来源** | 小红书笔记《全新RSI综述》（作者团队自荐，2026-12-05） |
| **Zotero** | 待补录（Zotero 未开；无 arXiv/DOI，需 `add-json` 手建条目） |

> 2026-12-05 通读完成：基于 OpenReview 官方 PDF 逐节通读正文 §1–§11（p.1–32），9 张图与 8 张表全部从原 PDF 裁出按原文顺序嵌入，Figure 2 / Figure 5 / Table 7 配红框图解。本机无 `MINERU_TOKEN`，未做 MinerU 解析，故不含 `sections/` 原文逐段批读。

## 一句话

Agent 跑完任务后，经验应该**何时**（When）触发改动、**落到哪个组件**（Where：Prompt / Memory / Skill / Harness）、**怎样**（How）被构造、验证并保留——本文把「更新循环（update loop）」当比较单位，用 4 组件 × 7 阶段（Collect → Evaluate → Diagnose → Abstract → Update → Verify → Consolidate）框架拆了 20 个代表方法的 20 条循环，核心主张是：**触发修改的反馈 ≠ 支持保留的证据**，且「改出来的东西被后续任务复用」≠「改进过程本身变强（递归）」。

## 四条贡献（原文 §1，p.4）

1. **统一分析框架**：7 个分析功能 × 4 个执行角色，落到 20 篇研究的 20 条更新循环（Figure 5）。
2. **跨组件机制综合**：比较四组件如何形成、修订、验证、维护可复用状态（§5–§8，Table 2–5）。
3. **持续 / 递归改进的刻画**：触发条件、联动更新、修订与退役，以及「保留物 / 改进流程进入下一轮」（§9，Table 6）。
4. **改进过程的评测议程**：受控 + 纵向对照，测组件贡献、更新质量、迁移、干扰、验证开销与维护（§10，Table 7–8）。

---

## 全文结构与原图精讲

### §1 引言：三个问题（p.1–4）

![Figure 1](images/fig1-when-where-how.png)

**Figure 1（原文 p.2）**：三栏分别对应 (a) When——执行证据、验证证据、后续证据分别决定「要不要改 / 留不留 / 要不要改回或退役」；(b) Where——由 LLM agent 的固定执行器 + 四块可编辑外部状态构成，经验可落单个或多个组件；(c) How——评估经验 → 构造候选 → 验证与保留。底栏强调保留状态有两种用途：支撑后续任务执行，以及参与生成下一次更新。**关键信息**：三问相互依赖——选哪个组件决定需要什么证据来检验，验证结果又可能改变干预点或缩小保留范围。

贯穿全文的例子：API schema 改版后请求失败。Prompt 可以告诉模型用新字段；Memory 可存按版本区分的 schema；Skill 可改写请求构造过程；Harness 可在执行前强制参数校验。四种干预的作用域、触发条件和维护成本都不同，验证必须同时看「修好了失败请求」与「没破坏其他版本的合法行为」。

### §1 / §4 核心框架：四组件 + 七阶段（Figure 2）

![Figure 2 红框](images/annotated/fig2-components-lifecycle-boxes.png)

**Figure 2（原文 p.3）**：上半 (a) 是 Agent 系统——固定执行器 + 可编辑外部状态，与外部工具交互；下半 (b) 是七阶段改进循环，经「Accepted updates」写回外部状态。**关键信息**：本文范围限定为任务执行模型权重冻结，改的全是外部状态；七阶段是分析工具，不是必须按序执行的流程。

- **[1] Fixed executor（冻结 LLM 权重）**：§2.2 明确范围——执行器不动，但「更新器」本身可以被训练（如 Harness-R1、SkillOS 训的是编辑器/策展器）。
- **[2] Editable external state**：四组件按「保留内容怎样影响执行」划分，而非按软件模块或存储格式（见 Table 1）。
- **[3] Evaluate**：评估**已发生的执行**，为更新提供证据（如失败的 API 调用帮助定位问题）。
- **[4] Verify**：检验**候选改动本身**的效果与回归（如测试改写后的请求过程是否真的有效）。[3] 与 [4] 的区分是全文最常复用的判据（§4.1，p.10）。
- **[5] Consolidate**：选择并保留内容供后用，**包括供后续更新使用**——这是连接到 RSI 的出口。
- **[6] Retained state for later improvement**：虚线表示保留状态回流进下一轮改进循环；§9.4 专门讨论它是否真让「改进过程」变强。

### §2 背景、范围与已有综述（p.4–6）

§2.1 把相关领域串起来：持续学习（不遗忘）、元学习（用过去学习经验改进学习方式）、RL 管 Memory、RAG、Prompt 优化。并强调**被更新的组件**与**执行更新的过程**是两回事：同一个更新算法可以改不同组件。

![Figure 3](images/fig3-three-persistence-patterns.png)

**Figure 3（原文 p.6）**：按「什么被保留下来」分三种模式——(左) Answer refinement：只改当前答案，无持久变化（如单次修复无效 API 调用）；(中) Persistent experience：组件被保留给后续任务（ExpeL 的洞察与案例、Voyager 的可执行程序）；(右) Improver update：改的是**产生后续改动的过程**（SePO 的 proposer 系统 prompt、MemSkill 的记忆操作）。**关键信息**：三种模式可以共存；检验「递归改进」必须追踪什么进入了后续循环，并评测其产出的更新——仅在后续任务里复用，不足以证明递归依赖（§2.2，p.5）。

§2.3 与已有综述的区别：Gao et al. 2025 的 what/when/how/where 里，when 指测试时 episode 内外的时机；本文的 when 指**更新、保留、修订、移除的证据**。其他 RSI 综述按工程目标、改进决策的自主度、闭环程度组织（库内见 [Two Perspectives](../%5BArxiv%202610.14625%5D%20Survey-RSI-Two-Perspectives%20%28%E5%8C%97%E5%A4%A7%29%20%E2%AD%90/)、[What Improves, Who Drives It](../%5BArxiv%202611.37168%5D%20Survey-RSI-Roadmap%20%E2%AD%90/)、[Trustworthy RSI](../%5BArxiv%202610.35193%5D%20Survey-Trustworthy-RSI%20%28%E4%BA%BA%E5%A4%A7%29/)）；本文跟踪的是**一次更新内部的操作**。

### §3 Where：四组件的操作性定义（p.6–9）

![Table 1](images/tab1-four-components.png)

**Table 1（原文 p.7）**：列为组件 / 保留对象 / 影响方式。Prompt＝指令与示例，直接条件化上下文；Memory＝可寻址的经验记录，选择性召回；Skill＝由 agent 选择并执行的过程，调用与组合；Harness＝运行时结构、接口、配置，负责运行时支撑、编排与治理。**关键信息**：同一段文本按用法归类不同——写进 system prompt 的规则是 Prompt，被条件检索出的案例是 Memory，可被选择执行的过程是 Skill，实现为分发/反馈/校验逻辑的是 Harness。分类步骤：先确定**改了什么内容**，再看**它怎样影响后续执行**。

§3.2 补充四个比较维度：**过程化**（描述经验 vs 给出可复用流程）、**强制性**（靠模型遵从 vs 系统强制）、**可编辑性**（检查、修订、版本化、回滚的难易）、**治理负担**（验证、监督、维护工作量）。注意它们会反转：一条小的声明式护栏可能比一个依赖复杂的大技能库更容易审查。

§3.3–3.5 三组边界：
- **Prompt vs Memory**：直接注入上下文的是 Prompt，按查询/条件被选出来的是 Memory；把指令从无条件注入挪到 Memory 就多了一步检索（例：ExpeL 的洞察进 Prompt，相似成功轨迹作为 Memory 检索）。
- **Memory vs Skill**：当示例用的是 Memory，被组织成可选择执行的过程才是 Skill（MemSkill 让 Skill 去管理 Memory，两者评测方式不同：Memory 测「检索到这条记录能否帮决策」，Skill 测「能否执行该过程且执行后结果变好」）。
- **Skill vs Harness**：改过程步骤是改 Skill；改分发器、上下文管理、追踪、准入机制是改 Harness（SkillHone：Harness 追踪 Skill 的来源与演化）。

![Figure 4](images/fig4-research-landscape.png)

**Figure 4（原文 p.9）**：扇形全景图，四个扇区对应四组件；中环是各组件内被编辑的状态（Prompt：指令、示例、提案器状态 / Memory：记录、关系、召回策略 / Skill：过程、契约、技能库 / Harness：接口、工作流、工具规则），外环标出 40 个代表方法及年份。**关键信息**：每个方法按其**主要强调**的组件归位；同一方法可能编辑多种对象，实际用法取决于部署系统。

### §4 How：七阶段及其在 20 条循环上的映射（p.9–11）

![Figure 5 红框](images/annotated/fig5-seven-stage-20-loops-boxes.png)

**Figure 5（原文 p.11）**：4 列（Prompt / Memory / Skill / Harness）× 每列 5 个方法，每张卡片列出该方法一条指定更新循环的 C/E/D/A/U/V/K 七项操作；`*` 表示该功能嵌在另一个操作中，`NR` 表示**这条循环**没报告该功能（不等于论文没有最终评测）。**关键信息**：同样的七阶段在不同方法里实现差异很大，尤其是 Verify 与 Consolidate。

- **[1] OPRO**：用「指令-分数历史」生成并选择新指令，D、A 都是 NR——只看分数比较，不单独分析指令为什么失败（§5.2）。
- **[2] ReasoningBank**：LLM 判成败后抽取策略写入记忆库，V 是 NR——每条记忆写入前**没有单独检验**（§4.2）。这是「先写后用」的典型。
- **[3] SLIM**：V＝Test skill removal，用 leave-one-skill-out 比较有/无某技能的验证集表现来决定保留或退役（§7.3）；但这个检验用于**已有技能的去留**，不代表新技能入库前也做了同样检验。
- **[4] AHE**：V＝Check next-round effects，K＝Keep or revert——改动先在下一轮用起来，再按结果保留或回滚（§8.2）；与 Self-Harness「先回归检查、通过才合并」形成对照（§9.3）。
- **[5] DGM**：Agent 修改自身代码，以基准 + 编辑测试为 V，归档所有可行 agent——属于改进器本身可编辑的那一类。

### §5 Prompt 演化（p.12–14）

![Figure 6](images/fig6-prompt-api-migration.png)

**Figure 6（原文 p.12）**：API 迁移示例的 Prompt 更新循环——收集失败调用与 schema 报错 → 诊断出指令仍用 v1 字段 → 候选指令「用 old_id 识别账户」→ 候选检查表里「全局替换」在 API v1 上 FAIL，「按 API 版本限定作用域的规则」v1/v2 都 PASS → 保留限定作用域的规则。**关键信息**：验证不只看新失败是否修好，还要看原本合法的调用是否被破坏。

![Table 2](images/tab2-prompt-optimizers.png)

**Table 2（原文 p.13）**：代表性 Prompt 优化器按可编辑状态 / 提案反馈 / 更新机制对比（APE、OPRO、EvoPrompt、PromptAgent、ProTeGi、TextGrad、GEPA、MIPRO、Promptbreeder、SePO、RHI）。**关键信息**：反馈从纯分数（APE/OPRO）→ 错误样例批评（ProTeGi）→ 文本反馈（TextGrad）→ 完整执行轨迹（GEPA），观察到的信息越多，提案越能针对失败机理。

要点：
- **候选生成**：OPRO 只用分数，不分析失败原因；ProTeGi 用错误样例写批评再改写；GEPA 把模块的输入/输出/轨迹/分数/反馈（含编译错误）给反思模型，与父代在同一 minibatch 上比较，进候选池（保留多条修订路径，不只改平均分最高的那版）；MIPRO 跨模块联合搜索指令与示例。
- **测试与保留（§5.3）**：要区分**候选选择**与**最终测试**——GEPA 的 minibatch 比较和候选池分数参与了搜索，报告最终性能必须用没参与选择的测试数据。
- **保留内容如何支撑后续更新（§5.4）**：Promptbreeder 让 mutation prompt 本身演化；SePO 两阶段——先在任务池上演化 Prompt Agent 自己的 system prompt，再固定它去优化目标 agent；RHI 用成对反馈比较相邻版本的 prompt 级循环规范。

### §6 Memory 演化（p.14–17）

![Figure 7](images/fig7-memory-address-correction.png)

**Figure 7（原文 p.15）**：地址更正示例——用户在 t1 更正地址 → reconcile（按用户与地址匹配，关闭旧有效区间、插入新值）→ 版本化记录表 m1（12 Oak St., [t0,t1)）与 m2（8 Pine Rd., [t1,∞)）→ 后续查询按用户与时间过滤：问「现在寄哪」召回 m2，问「t0 时地址」召回 m1。**关键信息**：写操作要保留来源并分开有效期，「过时」不等于「删除」。

![Table 3](images/tab3-memory-systems.png)

**Table 3（原文 p.16）**：代表性记忆系统按保留表示 / 更新操作 / 复用机制对比（MemGPT、ExpeL、Mem0、A-MEM、H-EPM、Zep、ReasoningBank、RSIAgent、Memory-R1、MemRL、MemSkill、Recuris）。

要点：
- **形成（§6.1）**：A-MEM 由新交互触发建笔记并链接、可回改旧笔记（不需要判成败）；H-EPM 把工具调用组织成图，边上存情境摘要与成功权重；ExpeL 对比同任务成败轨迹提炼洞察并计数，计数归零即删除；ReasoningBank 无 ground truth、LLM 判成败后写入；RSIAgent 在新环境里提出-执行-验证循环构建记忆，构建完**冻结**再做下游评测。
- **更新（§6.2）**：Mem0 抽事实后对比相似记忆选 ADD/UPDATE/DELETE/NOOP——判断冗余或冲突只决定写操作，**不检验改后任务表现**；Zep 用时序知识图谱调整旧关系有效期并保留历史。
- **检索与检验（§6.3）**：MemRL 先按相似度过滤，再按每条记录的效用值选，环境奖励更新效用——改的是估计效用而非文本；Proactive Memory Agent 把「更新记忆库」与「下一步是否提醒」分开。系统级结果说明方法整体有用，**不等于每条记录写入前都被检验过**。
- **改进记忆管理本身（§6.4）**：MemSkill 用任务表现改进构建记忆的 Skill；Memory-R1 用 RL 训管理器（ADD/UPDATE/DELETE/NOOP）和回答器；Recuris 让元 agent 定位失败该改 Skill、工作状态规范、选择规则还是状态检查器，**修复失败且通过开发集回归**才接受，外层提案与验证流程固定。

### §7 Skill 演化（p.17–21）

![Figure 8](images/fig8-skill-repo-check.png)

**Figure 8（原文 p.18）**：仓库检查示例——执行轨迹（pytest + git diff --check）→ 抽象成技能（输入、动作顺序、失败分支）→ 准入技能库得到版本化 `skills/repo-check/SKILL.md`（适用条件、输入、过程、输出）→ 后续请求选择并调用 → 定位修复目标：选错技能→改检索或路由；缺步骤→修订技能并测新版；agent 跳步→检查执行完成情况。**关键信息**：任务失败不一定是技能写错，要分清**选错 / 照做错 / 步骤错**三类，对应不同修复对象。

![Table 4](images/tab4-skill-systems.png)

**Table 4（原文 p.19）**：代表性技能系统按证据来源 / 保留过程 / 更新机制对比（Voyager、SkillWeaver、XSkill、AutoSkill、Ctx2Skill、SkillForge、CoEvoSkills、SkillX、SkillOpt、SkillRL、SkillOS、SkillNet、SLIM、Memento-Skills）。

要点：
- **形成（§7.1）**：来源可以是探索（Voyager 在 Minecraft 写可执行程序、SkillWeaver 把网站操作沉淀成 API）、多模态轨迹（XSkill）、成败轨迹合并（Trace2Skill：分析成功找可复用行为、分析失败提修复，去重解冲突后合进一个技能）、文档与示范（Ctx2Skill）、用户请求（AutoSkill：抽候选后决定新增/合并/丢弃）。
- **修订（§7.2）**：SkillForge 用专家回复对照找低一致性案例、聚合反复出现的失败、定位到技能段落再编辑提交新版，按时间批次回放 3 轮，留出批只评最终版；SkillOpt 选择集比较、测试集保留给最终结果；CoEvoSkills 同时修技能和验证它的测试（技能过了自测但没过隐藏任务检查时，修的是测试）；Skills-Coach 自生成练习案例，有效性取决于练习是否贴近真实任务。
- **技能库维护（§7.3）**：SkillNet 建技能关系网；SkillX 合并相似、拆分复杂、探索新任务扩覆盖；Memento-Skills 路由选技能并据交互扩库；SkillReducer 压缩技能正文但保留用于选择的描述；SLIM 用有/无某技能的验证表现决定去留。
- **到持续改进（§7.4）**：反复更新**不等于**更新方法变强。SkillRL 同时训策略，外部技能变化和参数变化要分开看；SkillOS 训一个独立策展器，后续相关任务的结果是学策展策略的信号，不是对每次编辑的独立验证。任务结果变好可能来自技能内容、选择、执行器或其组合，不能全归给技能演化。
- **评测（§7.5）**：有/无技能比较测「能否帮上忙」，版本比较测「修订是否有效」，新任务或换模型测迁移；技能正确但没被选中或没被照做也会无效。SWE-Skills-Bench 中许多技能不改变通过率、部分增加 token；SKILL-INJECT 说明外来技能只测任务效用不足以证明安全。

### §8 Harness 演化（p.21–26）

![Figure 9](images/fig9-harness-completion-gate.png)

**Figure 9（原文 p.22）**：完成门控示例——运行时链路 Agent →（产出补丁与工具动作）→ Completion gate（检查当前补丁的完成证据）→ Delivery；失败证据显示 agent 未跑必需检查就宣布完成 → 候选运行时规则（Python 伪代码：`REQUIRED = {"tests","diff"}`，只有记录了当前 `patch_id` 下全部必需检查都通过才能完成）→ 门控测试四例：缺测试 BLOCK、检查对应旧补丁 BLOCK、必需检查失败 BLOCK、当前补丁两项都过 ALLOW → 保留 h2 版本、h1 用于回滚。**关键信息**：Harness 改动是「系统强制」，回归测试要同时测拒绝与放行。

![Table 5](images/tab5-harness-methods.png)

**Table 5（原文 p.23）**：代表性 Harness 演化方法的经验用法与保留内容（Self-Harness、Meta-Harness、AHE、MemoHarness、JIT-Agent、Harness²、HarnessPro、VERSE、Harness-Zero、ModularRSI、TTHE、Continual Harness、RRSI）。**关键信息**：「保留什么」差异最大——从仅下一版 Harness，到候选历史与 Pareto 前沿，到跨任务的改进库与优化器侧信息。

要点：
- **起点（§8.1）**：从小的可运行种子起步（Self-Harness、HarnessDev）还是从成熟产品起步（HarnessPro 用 Codex 和 Claude Code，编辑的是可访问的指令、工具、hook 等文件，不等于能改其内部实现）。HarnessDev 把「初建」与「后续演化」分开评测：后续修订的收益不总是稳定或可迁移。
- **从经验到改动（§8.2）**：失败本身不指明该改哪段代码。HarnessFix 把失败轨迹步骤对齐到相关 Harness 工件，聚合成缺陷记录再生成有作用域的补丁；ModularRSI 对比同任务成败轨迹做模块级修改；AHE 的调试器与演化器分工但用同一基座模型，改动「先用后验」；AutoHarness 提升的是动作合法率，**不等于**整体任务成功率。
- **谁来提案（§8.3）**：Self-Harness 不借更强外部 agent，回归检查后合并，但 held-out 分数也参与了选择，不能当完全独立的最终测试；Meta-Harness 外层 coding agent 读历史候选的代码、分数、轨迹并维护 Pareto 前沿；Harness-R1 / Harness Learning 训练的是提案器，目标执行器固定。
- **单任务适配 vs 跨任务改进（§8.4）**：JIT-Agent 按题生成 Harness（另有流式模式把好设计入库）；Continual Harness 在单个长任务中途修订；TTHE 无标签、按批次用代理信号选候选；MemoHarness 检索过往诊断来适配新案例；Harness² 对当前任务做匹配条件下的探测再组合，任务后把选中组件与经验存入改进库，实验显示累积库帮助后续改进。
- **测试、选择、保留（§8.5）**：HarnessPro 保留低成本/均衡/性能三档版本并在独立测试集评测；RRSI 限制单次编辑数、记录历史增益与回退、筛掉任务特定内容、考虑评测噪声与复杂度；成本要区分「造 Harness 的成本」与「用 Harness 的成本」。**一项评测研究（Wang et al. 2026b）在 Terminal-Bench 设定下发现，等反馈等推理预算时 Harness 演化并不稳定优于并行采样与顺序精修，迁移也有限**——收益可能只是多花了搜索。
- **到进一步自改进（§8.6）**：VERSE 的优化器在修执行器 Harness 的同时改自己的 prompt、技能、工具、hook、笔记，并能跑草稿、回放失败、扰动可疑步骤；结论是基于执行的检查对优化器自演化的收益很关键，**不是**无限制自改就够。Hyperagents 把产生修改的机制也设为可编辑；Harness-Zero 用演化出的 Harness 产训练轨迹再微调学生模型。

### §9 When：组件何时再被更新（p.26–29）

![Table 6](images/tab6-component-dependencies.png)

**Table 6（原文 p.27）**：组件依赖关系及其在后续更新中的角色——MemSkill（技能构建记忆，任务反馈也改进技能）、SkillHone（Harness 追踪技能演化与历史）、Harness²（选中组件与经验支持后续编辑）、VERSE（执行 Harness 与改进器组件都可跨轮变化）。**关键信息**：是否需要联动更新取决于**实际依赖**，同处一个系统不代表必须一起改。

- **触发（§9.1）**：任务失败或性能下降（SkillForge 改技能内容、Self-Harness 改执行机制）；无失败的新信息（Mem0、Zep 处理新旧事实共存）；模型、工具、任务变化使组件过时（工具接口变了，Memory 里的字段与 Skill 里的调用步骤可能同时失效）。
- **联动（§9.2）**：外部组件与模型训练结合时（SkillRL、Harness-Zero），系统整体收益不能全归给某一外部组件。
- **保留、修订、退役（§9.3）**：「提出改动」和「接受改动」是两个决定——Self-Harness 先验后用，AHE 先用后验；过时事实不一定要删（Zep 保留历史有效期）；退役改变后续可选集合，检查需覆盖低频但重要的任务；纠正的作用对象、有效时长、是否需要强制，决定维护方式。
- **改进过程本身变化（§9.4）**：Harness² 变的是后续编辑可用的组件与经验，阶段指令与决策规则不变；VERSE 改的内容直接参与生成后续编辑；SePO 第二阶段里改进指引不再继续演化。最终任务表现变好可能来自更好的组件、不同的候选选择或更多搜索，**轮数本身不能识别是哪个因素**。

### §10 评测持续改进（p.29–31）

![Table 7 红框](images/annotated/tab7-evaluation-comparisons-boxes.png)

**Table 7（原文 p.29）**：问题 / 对照方式 / 考察内容三列，共 5 行。**关键信息**：前 3 行评的是「这次改动好不好」，后 2 行才评「改进是否递归地变好」。

- **[1] 任务层三问**：更新效果（同任务前后对比：增益与回退）、组件贡献（有/无该组件）、跨任务使用（新任务或换模型与工具：改进是否仍有用）。§10.1 要求同时报告失败、回退和多次运行的方差；比较 Prompt / Memory / Harness 方案时要说明各自可用的信息、模型和预算。
- **[2] Repeated updates**：后续更新在有/无保留经验下的对比——测「早期经验如何影响改进」。一条记忆帮当前问题答对，**不证明**后续记忆构建变好了。
- **[3] Improvement method**：同一起点出发的不同版本——测「新方法是否产出更有效的改动」。这是唯一直接对应「改进器变强」的对照。

§10.2 持续性：跨多轮记录保留了什么、何时被用、新经验是否导致修订、性能与成本如何变化；维护成本（更新、验证、人审、回滚，组件越多检索/选择负担越大）要和收益一起报。§10.3 可靠性：说明哪种反馈生成改动、哪种选择候选、哪份数据和评测方法产生最终结果；评测器变了分数会随标准变；多个模型裁判可能共享错误；记忆与技能中的恶意内容会被后续检索、调用或用于生成新改动（SKILL-INJECT、SkillGuardBench）。

![Table 8](images/tab8-evaluation-resources.png)

**Table 8（原文 p.31）**：评测资源按对象与评测重点列出——RSIGym（数据、Harness、权重，跨改进赛道）、Aspire（Harness、权重，宽目标与留出任务）、HarnessDev（初建与后续演化）、S³Gym（历史、摘要、权重）、SkillFlow（技能库的顺序发现、修复、复用）、SkillsBench（提供技能的效果）、LongMemEval（会话记忆）、MemoryArena（相互依赖任务的跨会话记忆）。**关键信息**：解读基准结果前要先弄清它的任务是否参与过生成或选择改动。

§10.5 复现性：报告模型、组件、工具、任务、经验与反馈来源、每轮编辑、候选选择、各阶段可用数据，以及更新与验证成本、方差、失败、实际用过的回滚方法。§10.6 作者自陈局限：研究是**有目的地挑选**的，只支持定性比较，不估计设计在领域中的普及率；组件分类与阶段映射**没有做独立双人编码**；NR 不代表系统从不使用该操作。

### §11 结论（p.31–32）

七阶段给出共同视角，同时暴露实践差异：有的操作被合并，有的方法在改动被用过之后才检验。递归改进的三个示例：Harness² 用累积组件与经验指导后续 Harness 改进，VERSE 修改其改进器使用的组件，SePO 先演化提出 Prompt 改动的指引再用它优化任务 Prompt。开放问题是：**已有经验在多大程度上帮系统产出更有效的改动**；未来方向是筛选支持后续更新的经验、减少错误或无关经验的干扰、理清组件依赖下何时联动、做覆盖后续表现/重复更新效果/验证与维护成本的长期评测。

---

## 评析（个人分析，非原文结论）

- **最有用的判据**：Evaluate vs Verify、「触发修改的反馈 ≠ 支持保留的证据」、「被复用 ≠ 递归」，都可以直接当审稿与自查清单。和库内 [Auditing the Product, Not the Recursion](../%5BArxiv%202610.27610%5D%20Auditing-Product-Not-Recursion%20%E2%AD%90/) 的元审计结论（宣称改进器变强的论文里极少做同起点等预算对照）互相印证：Table 7 第 [3] 行正是那类对照。
- **框架偏描述性**：Figure 5 的 C/E/D/A/U/V/K 映射由作者单方面编码，未做双人编码；每个方法只取一条循环，NR 只代表这条循环没报告。用它下「某方法缺验证」的结论要回原论文核对。
- **没有定量汇总**：全文没有跨方法的数字对比或元分析，只有 §8.5 引用的单篇评测（Harness 演化在等预算下不稳定优于采样/精修）给出了反面证据，值得单独追读。
- **范围限制**：权重冻结限定排除了 Harness×权重协同演化这一当前热点（库内 RSI 第④方向），只在 §9.2 一笔带过；和 [Two Perspectives](../%5BArxiv%202610.14625%5D%20Survey-RSI-Two-Perspectives%20%28%E5%8C%97%E5%A4%A7%29%20%E2%AD%90/) 等综述配合读更完整。

## 对我们的用处

- **Skill / Harness 自进化实验设计**：用七阶段当消融坐标（哪一步合并了、哪一步缺 Verify、是先验后用还是先用后验），Table 7 五行对照直接当实验与写作自检清单，尤其要补「同起点、有/无保留经验」两类递归对照。
- **技能库维护**：Figure 8 的「选错 / 照做错 / 步骤错」三分法、SLIM 式有/无技能去留检验、Zep 式保留历史有效期，可对应我们「被纠正 → 回流技能 → 定期淘汰」流程的门禁设计。

## BibTeX

```bibtex
@misc{dai2026experience_structure_rsi,
  title={When, Where, and How Experience Becomes Structure: Mechanisms for Recursive Self-Improvement in {LLM} Agents},
  author={Siqi Dai and Jingqing Ruan and Bin Zhang and Zhiwei Xu and Lin Cheng and Ke Zeng and Zhongda Su and Feng Hong and Nan Jia and Wenxuan Shi and Dapeng Li and Chuanchen Luo and Yiqun Chen and Zongyang Ma and Xue Yan and Yang Li and Mingzhe Xing and Hangyu Mao and Bowei Dai and Zhizhao Zeng and Guoliang Fan},
  year={2026},
  howpublished={OpenReview Archive},
  url={https://openreview.net/forum?id=X8epsNeCZk}
}
```
