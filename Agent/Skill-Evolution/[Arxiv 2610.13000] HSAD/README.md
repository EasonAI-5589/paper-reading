# Hindsight Structured Advice Distillation (HSAD)

| 元信息 | |
|---|---|
| **标题** | Hindsight Structured Advice Distillation: Steering Executor Agents with Advisors Trained on Their Failures and Task Characteristics |
| **作者** | O. Ozan Koyluoglu |
| **机构** | Samaya AI |
| **发表** | arXiv 预印本 / Samaya AI Technical Report（2026-10-09，29 页，cs.AI） |
| **arXiv** | [arXiv:2610.13000](https://arxiv.org/abs/2610.13000) |
| **代码 / 数据** | 原文未公开实现代码与顾问权重（主基准 [FrontierFinance](https://arxiv.org/abs/2608.11683) 及 WebShop、BIRD、ExpertLongBench 为公开数据集；Samaya 生产代理为专有闭源系统） |
| **类型** | 方法论文（基于失败分析与后见特权信息的闭集结构化建议蒸馏框架） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整通读 + 全图表视觉核验（2026-12-03 通读 `2610.13000v1` 全文 29 页，涵盖正文 Sec 1–8 及 Appendix A 策略与渲染模板、Appendix B 四域指令分类词表、Appendix C 训练变体/失败回退/按任务拆解补充分析、Appendix D 代表性输出案例）。

## 一句话总结

**HSAD** 针对“权重冻结、无法或不宜微调的执行器（executor）”常因缺少因题而异的任务细节（know-how）而非通用能力不足而失分的痛点，提出**离线阶段“先看失败自由写根因、再聚类成闭集策略臂与两级纠错指令词表 → 全臂试跑取后见胜出标注 → 见真值与轨迹的特权教师在闭集内填结构化 JSON 建议 → SFT 蒸馏进 4B/8B 小型顾问模型”，测试阶段仅读输入生成结构化 JSON 并确定性渲染为可执行建议追加到原提示词**。在公开金融研究基准 **FrontierFinance**（220 题）上，一个 `Qwen3-8B` LoRA 顾问将原本已居榜首的闭源 Samaya 生产代理合格率从 **52.9% 提升至 56.6%**（超越其自身高推理档 `56.0%` 与 `Claude Fable 5.1` 的 `55.9%`），单题成本 `$1.14` 较其高推理档（`$1.81`）降低 **37%**；在 `Qwen3-4B` 冻结执行器上，**WebShop**（`54.62 → 63.35`，成功率 `3.8% → 23.2%`）、**BIRD**（`40.04% → 43.11%`）与 **ExpertLongBench**（`49.7% → 54.5%`）均取得正向提升，同时附录也坦率揭露了“**不可从输入恢复的特权信息（如缺数据库 schema）只能拿回执行上限 27%**”“**BIRD 上 72 题被建议从做对翻成做错**”及“**ExpertLongBench 小样本下跨任务策略臂串扰**”等边界失效。

## 核心贡献

1. **面向冻结执行器的五阶段后见结构化建议蒸馏框架（Sec 3，Figure 1–3）**：将“特权信息蒸馏（Learning with Privileged Information）”从“蒸馏进执行器自身权重”改为“蒸馏进轻量外置顾问模型（`4B`/`8B` LoRA）”，且用**先自由描述再聚类**产出的**策略臂（arms）+ 两级指令分类表（directive taxonomy）**约束教师输出空间，防止教师在看真值时发生答案文本泄漏。
2. **明确区分训练标签来源与测试期推理分工（Sec 3.2.3，Table 1）**：提出“能用确定性规则从运行分数、胜出轨迹或输入读取的字段一律不用教师 LLM 估算（*Rules where possible, the LLM where necessary*）”，并实证用 LLM 估算长度等可度量字段存在严重系统性偏差（ExpertLongBench 上仅 `149/450 = 33%` 匹配）。
3. **三层参照系与跨强/弱执行器实证（Sec 3.3，Sec 5，Tables 3–5 & 7，Figures 4–6）**：严格区分 `best-arm oracle`、`teacher-executed ceiling` 与可部署的 `student` 增益，证明强生产代理主要受益于**跨输入通用策略指令**（FrontierFinance 拿掉 `directive_picks` 后增益归零），而小执行器（`Qwen3-4B`）显著更依赖**从输入直接抽取的具体实例化操作指令**（WebShop 实例化按钮点击指令贡献绝大部分增益，泛化忠告反而拖累得分）。

## 对我们的用处

- **“外置小顾问 + 冻结主执行器”的非侵入式改进范式**：当主系统为黑盒 API、多团队共用生产管线或重验证成本极高时，在主执行器前端挂一个 `4B`/`8B` 顾问做逐输入结构化前置规划，比把所有规则硬塞进越写越长的静态系统提示词更省上下文，也比按全轨迹重跑 RL 便宜得多。
- **结构化闭集词表防真值泄漏与字段规则化标注**：用特权教师（看金标或 rubric）合成训练建议时，严禁让教师直接生成自由文本忠告（易泄漏具体实体/数值/年代），而应拆成两步——先由失败笔记聚类出跨样本通用的闭集词表与行为指令模板，再令教师仅做闭集选择；同时凡可从执行轨迹/得分读取的长度、工具预算、胜出臂字段一律用规则标定，不要让教师模型猜。
- **按执行器能力与输入可恢复性决定建议粒度**：强执行器能消化高层领域指令（如“对未披露项显式声明而非估算”）；弱/小执行器面对泛化忠告往往过度执行或产生回归，必须把建议落成**可从输入恢复的具体操作靶点**。若关键决策依赖未暴露给顾问的隐藏环境状态（如未传入 schema 时的表名选择），前置静态建议存在明显上限，需结合执行后信号或让顾问可见环境元数据。
- **验证集按“下游真实执行增益”挑模型，警惕离线标签代理奖励失效**：Appendix C.2 表明训练 9 epoch 或用“字段重合度”跑 GRPO 虽能继续抬高预测与教师标签的匹配度，却会拉低真实执行器表现（测试 `59.9% → 58.4%`）；经验/建议系统选型必须直接跑下游真实任务验证。

---

## 1. 定位、动机与五阶段框架（Sec 1–3）

常规改进 Agent 能力的两条路线各有硬伤（Sec 1–2）：
1. **重训执行器（RL / SFT）**：长链路多工具滚动单次动辄数分钟（如 FrontierFinance 单次 ~4 分钟、~$1），且在闭源、共用生产代理或需严格回归认证的场景下根本不可修改权重。
2. **静态提示词 / 上下文优化（OPRO、DSPy、TextGrad、GEPA、ACE 等）**：产出全任务共享的一整段长提示或跨题演进手册，随覆盖边缘情况增多不断膨胀，且大部分条款只对少数输入有效。

与逐输入提示词/顾问方法（Directional Stimulus Prompting [10]、RL 训自然语言顾问的 Advisor Models [11]、以及在同模型内做特权蒸馏的 $\pi$-Distill / On-Policy Self-Distillation [18, 44, 47]）相比，**HSAD** 的三点核心差异是（Sec 2, p.4–5）：
1. **训练方式**：用特权后见目标做**监督微调（SFT）**而非纯靠昂贵在线环境奖励做 RL，且蒸馏对象是**独立的小型顾问模型**而非冻结执行器本身。
2. **输出形态**：顾问输出**遵循固定 JSON Schema 的结构化建议**，字段取值受**闭集词表**约束，而非自由文本。
3. **信号来源**：闭集词表（策略臂 + 指令树）和策略标签均从**冻结执行器自身在训练集上的失败分析与全臂试跑**中挖掘得来。

### 1.1 问题设定与配对评估目标（Sec 3.1）

给定冻结执行器 $E$、固定基础提示 $p_0(x)$ 与评分函数 $R(x, o) \in [0, 1]$，小型顾问模型 $A_\phi$ 仅读取输入 $x$ 输出结构化 JSON 建议 $z = A_\phi(x)$，经确定性渲染器 $r$ 转为文本后拼接到基础提示尾部，执行器在 $p_0(x) \oplus r(z)$ 上运行。方法效果以同一执行器在相同测试集上**有建议 vs 无建议的配对净提升（paired lift）**衡量（Eq. 1, p.5）：

$$\Delta = \frac{1}{|\mathcal{D}_{\text{test}}|} \sum_{x \in \mathcal{D}_{\text{test}}} \left[ R\big(x, E(p_0(x) \oplus r(A_\phi(x)))\big) - R\big(x, E(p_0(x))\big) \right]$$

![Figure 1 编号红框标注](images/annotated/fig1-hsad-pipeline-boxes.png)

*Figure 1（原文 p.2，红框标注版；[原图](images/fig1-hsad-pipeline.png)）：HSAD 五阶段离线训练与测试时推理总览图。*

- **`[1]` 阶段一：失败分析与闭集词表挖掘（Sec 3.2.1，Figure 2）**：用基础提示在训练集上跑一遍冻结执行器并按金标评分；对每条失败样本，让强分析模型在**不预设任何分类**的前提下写一段自由文本根因笔记（*describe first*），再跨数千条笔记聚类合并（*mine, then merge*）产出两套闭集词表：**策略臂（arms）**（3–8 个 2–4 句的整段策略增量，外加空增量 `default` 臂，**要求只能追加而非改写 base prompt**，以防掺入无关措辞变动；BIRD 上实证追加式相对整段重写在全部 8 个非 `default` 臂上均有 `+0.5` 至 `+7.1` 分提升）与**两级指令分类体系（directive taxonomy）**（一级为错误领域，二级为可单句实例化/引用的具体修复指令）。
- **`[2]` 阶段二：全臂试跑与后见胜出标注（Sec 3.2.2）**：让冻结执行器在每个训练样本 $x$ 上跑完所有 $K$ 个臂 $a_1, \dots, a_K$ 并评分，记录胜出臂 $a^\star(x)$ 及全部运行轨迹。**平局处理（tie-break）直接决定标签质量**：若没有臂优于 `default`，一律判给 `default`（不无故干预）；多维度评价可设固定级联序（如 FrontierFinance 按 `essential → all → cost → latency`）；若全部臂均失败或无法靠分数区分（如 BIRD 训练集 52% 有多个臂正确、41% 全错），由可见金标与所有 SQL/结果的教师 LLM 选出最接近正确答案的臂。
- **`[3]` 阶段三：特权教师合成结构化建议目标 $z^\star(x)$（Sec 3.2.3，Figure 3 & Table 1）**：教师综合**确定性规则**（能从运行得分、胜出轨迹或输入直接算出的字段）与**教师 LLM**（需要跨轨迹语义判断的字段，如挑选 `directive_picks`）填充领域 JSON Schema。
- **`[4]` 阶段四：小型顾问 LoRA SFT 与验证增益选轮次（Sec 3.2.4，App. C.1）**：用 `Qwen3-8B`（FrontierFinance）或 `Qwen3-4B`（其余三域）做 LoRA（`rank=64, α=128`，训 6 epoch），训练时顾问只见输入 $x$ 与列出闭集词表的系统提示，**从不接触金标**。选 checkpoint 时**不看 JSON 标签吻合度，而直接把各 epoch 建议喂给冻结执行器在验证集上跑出真实配对提升**（例如 BIRD 上 epoch 4/5/6 验证提升分别为 `+1.1`、`+3.5`、`+2.8`，故择优取 epoch 5）。
- **`[5]` 阶段五：确定性渲染（Sec 3.2.5，App. A.2）**：按固定模板把 JSON 字段转成引导语（例如 `effort` 渲染为工具调用次数期望，每条 `directive` 展开为词表内预置的一句操作说明），以「建议口吻（advisory，保留执行器自主工具访问与偏离权）」附于输入末尾；指令分**泛化型**与用输入参数填充的**实例化型**两种。
- **`[6]` 测试时推理与配对比较（Sec 3.1 & 3.3）**：测试期无需金标与多臂试跑，仅增加一次轻量小模型前向推理，即可得到 $p_0(x) \oplus r(\hat{z})$ 下的最终输出并与无建议基线直接对比。

![Figure 2: Error analysis producing closed vocabularies](images/fig2-vocabularies.png)

*Figure 2（原文 p.6）：先自由描述失败根因再聚类合并的两步词表挖掘流程，及 BIRD 文本转 SQL 领域（8 类错误、63 条指令）与 `schema_grounding_and_minimal_joins` 臂示例。*

### 1.2 防真值泄漏机制与标签来源规则（Sec 3.2.3，Figure 3 & Table 1）

由于阶段三的教师 LLM 在训练期能看到金标答案 $y^\star$（或逐条 rubric）及全部臂的得分轨迹，一个关键工程隐患是**建议文本把答案直接泄给学生（leakage）**。HSAD 通过双层结构隔离彻底堵死泄漏（Sec 3.2.3 "Leakage", p.8）：
1. **词表挖掘期去实体化**：提示词明令每条 mined directive 必须是可跨多个输入泛化的行为规范，**禁止包含任何具体实体、日期、财报期或数值**，违规候选词条会被改写或丢弃。
2. **目标合成期闭集选择 + 固定文本渲染**：教师 LLM 编写 $z^\star$ 时**只能在闭集词表中点选编号（ID）**，最终喂给执行器的是词表内预先写死的固定描述句——**整条训练链路中没有任何一段随金标动态生成的自由文本进入学生或执行器**。

![Figure 3: Example advice JSON in the four domains](images/fig3-advice-json.png)

*Figure 3（原文 p.7）：WebShop、BIRD、ExpertLongBench 与 FrontierFinance 四大领域各自设计的结构化建议 JSON Schema 实例。*

![Table 1: Source of each advice field's training label](images/table1-label-sources.png)

*Table 1（原文 p.8）：四个领域每个建议字段在训练时的标签计算方式（`rule-based` vs `LLM reasoning`）、依赖数据源，以及测试时均由 `advisor` 仅凭输入预测。*

- **核心设计准则——“能规则不 LLM”（Table 1 & Sec 3.2.3）**：作者对比发现，对于长度、工具步数等可从运行轨迹读取的字段，教师 LLM 的主观估算经常与胜出轨迹真实表现冲突（Sec 5.4 中 ExpertLongBench 教师 LLM 估算的 `target_length` 仅 `149/450 = 33%` 匹配胜出臂实际长度，且系统性偏长；改用规则读取胜出回答长度分桶后直接改写了 `301/450` 条标签）。因此 HSAD 规定：凡能从评分结果、胜出轨迹或输入文本直接读出的字段均由规则生成，教师 LLM 只负责 `directive_picks` 等需跨臂语义权衡的字段。
- **三类评估参照系（Sec 3.3, p.9）**：为厘清性能天花板，论文严格区分三个概念：① **`best-arm oracle`**：数据收集时每个样本各臂曾取得过的最高分均值（受单次采样方差推高，且未计其他建议字段增益）；② **`teacher-executed ceiling`**：在留出集上把教师用后见信息写出的完整建议再实际跑一遍执行器，剔除了学生预测误差的真实上限；③ **`student`**：仅看输入预测建议并执行的可部署净增益。

![Table 2: The four experimental settings](images/table2-settings.png)

*Table 2（原文 p.9）：四大实验场景汇总。其中训练集行数 `Train` 分别为 `1,819`、WebShop `6,210`（全池 `6,410` 留出 `200` 验证）、BIRD `9,421`（从 `9,428` 题训练集得到，开发集拆 `460` 验证 + `1,074` 测试）、ExpertLongBench `450`；`Arms` 计数均包含 `default` 臂。*

---

## 2. 四域实验结果与深入诊断（Sec 4–5 & App. C–D）

### 2.1 FrontierFinance：以 8B 小顾问抬升榜首闭源生产代理（Sec 5.1 & App. C.2, D.1）

FrontierFinance 包含 `220` 道专家编写的复杂金融研究问题与 `11,543` 条带溯源的评分细则（分为 `essential` 核心项与 `all` 全部项）。冻结执行器为原本已居公开榜单第一的**闭源 Samaya 生产研究代理**（可调用财报文件 `FILINGS`、市场数据、新闻纪要与网页搜索）；`4` 个策略臂为 `default`、`structured_priority`、`tables_extraction`、`restricted_tools`；两级词表共 **9 个大类、103 条指令**；顾问基于 `Qwen3-8B` LoRA 在另外 `1,819` 道同类专家题上训练、`100` 题内部验证集选轮次。

![Table 3: FrontierFinance public leaderboard](images/table3-frontierfinance.png)

*Table 3（原文 p.11）：FrontierFinance 公开榜单（220 题，全部 rubric 项合格率）对比。`Samaya System + advisor` 以 **56.6%** 登顶。*

![Figure 4: Qualification rate against cost per query](images/fig4-cost-tradeoff.png)

*Figure 4（原文 p.12）：FrontierFinance 榜单合格率 vs 单题成本（对数横轴）帕累托前沿。绿色星标为 `Samaya + advisor`，相比原版蓝星（`$0.93 → $1.14`）小幅增本即跨越 `Samaya, high effort`（`$1.81`）并大幅甩开同价位开源 harness 竞品（如 `Kimi K3` `$0.90` / `46.4%`）及高价闭源模型（`Claude Fable 5.1` `$6.89` / `55.9%`）。*

1. **榜单与成本帕累托双赢（Table 3 & Figure 4）**：在榜单默认配置下，挂接 8B 顾问使 Samaya 生产代理全部 rubric 合格率从 **52.9% 升至 56.6%**（`+3.7 pp`），一举超越 Samaya 自身开启增强工具、更强上下文管理与高推理预算的 `high effort` 配置（`56.0%`）以及 `Finance Agent v2` 下的前沿闭源模型 `Claude Fable 5.1`（`55.9%`）。单题成本从 `$0.93` 微升至 **`$1.14`**（`+23%`，延迟 `214s → 257s`），相比 `high effort`（`$1.81`，`278s`）**节省 37% 成本**，相比 `Claude Fable 5.1`（`$6.89`）仅为六分之一。
2. **留一字段消融——为什么 `directive_picks` 是灵魂，而 `effort` 反而有害（Table 4）**：在 `100` 题验证集上用教师建议做无预测误差的 leave-one-out 消融，总增益从 `63.0%` 升至 `69.3%`（`+6.3 pp` essential，而部署配置中训练后的学生顾问拿到 `69.2%`，即 `+6.2 pp`，几乎零折损匹配教师上限！）。**一旦拿掉 `directive_picks`，essential 覆盖率骤降 6.7 pp 至 `62.6%`（低于无建议基线 `63.0%`，整个收益归零）**；其次贡献依次为 `sources`（`4.4 pp`）、`tools plan`（`3.0 pp`）、`web_use`（`2.7 pp`）、`target_length`（`1.8 pp`）；而**移除 `effort` 字段反而使 essential 率提升 `+0.7 pp`（`69.3% → 70.0%`）**，因此最终正式 Schema 删去了 `effort`。

![Table 4: Leave-one-field-out ablation on FrontierFinance](images/table4-ablation.png)

*Table 4（原文 p.12）：FrontierFinance 验证集（100 题）上教师建议的留一字段消融。*

3. **部署配置下的“全字段 > 最佳固定策略臂 > 无建议”，与三条“无效强化/长训变体”（Table 7 & App. C.2）**：Appendix C.2 补充了训练与部署一致的配置评测（注意此时 `No advice` 口径为 `53.9%` essential / `45.4%` all）：
   - **战胜强固定策略臂**：全题固定套用最强单一策略 `tables_extraction` 已能把测试集从 `53.9% / 45.4%` 拉到 `57.9% / 51.7%`；完整 `Trained advisor` 进一步把测试集推至 **`59.9% / 52.6%`**（验证集 `69.2% / 61.9%`），证明除了选对臂，其他结构化字段与指令仍持续贡献净增益。
   - **级联胜出规则的决定性影响**：将早期手工加权综合分改写为与基准评审序完全对齐的级联规则（`essential → all → cost → latency`）后，直接改写了 **`681 / 1,819`** 条训练样本标签，把 `default` 占比从 `51%` 调匀至四臂 `25% / 31% / 22% / 22%`，测试 essential 率从 `57.2%–57.6%` 跃升到 `59.9%`。
   - **长训 9 epoch、JSON 前先出思考链、离线 GRPO 全部退步**：① 训到 9 epoch 虽让验证集与教师标签的匹配分从 `0.384` 微涨到 `0.393`，但下游执行器 essential 率从 `69.2%` 跌到 `65.9%`（测试 `59.9% → 59.3%`）；② JSON 前先输出 reasoning trace 把测试 essential 率拉低到 `57.4%`；③ 用字段加权匹配度当代理奖励（arm 0.40、directive Jaccard 0.35 等，因单次代理跑 4 分钟/1 美元太贵无法在线滚动）跑 **GRPO** 时，若给臂部分分会导致策略塌缩到全选 `tables_extraction`（单靠保底分就能拿 0.67 奖励），改成精确匹配 + KL 惩罚（`β=0.01`）后虽然训练集 directive 重合度从 `0.51` 升到 `0.71`、arm 匹配从 `0.25` 升到 `0.34`，但留出集 arm 准确率原地踏步，下游测试反而落到 `58.4%`（不如 SFT 起点 `59.9%`）。
4. **定性案例印证（App. D.1）**：例如问 Colgate-Palmolive 自 2019 年起按地区与品类的季度营收时，无建议的执行器看到财报仅披露品类占比（%）未披露美元额，竟自行用总营收乘占比填入大量估算值（仅满足 `36%` 细则）；顾问点选 `2.2 distinguish_metric_unavailability_from_zero` 与 `2.17 distinguish_explicit_from_implicit_disclosures` 后，执行器如实报告地区数并声明品类仅披露占比、未披露美元额，细则满足度跃升至 **`90%`**（ASML 财报摘要题亦从 `47% → 100%`）。

![Table 7: FrontierFinance in the deployment configuration](images/table7-frontierfinance-deploy.png)

*Table 7（原文 p.24）：FrontierFinance 部署配置（与训练收集一致的环境配置）下，训练顾问与“无建议 / 最强固定单臂 / 三类训练变体（9 epoch、JSON 前推理、GRPO）”在 220 测试题与 100 验证题上的对比。*

---

### 2.2 WebShop、BIRD 与 ExpertLongBench：开源 `Qwen3-4B` 执行器的能力边界（Sec 5.2–5.4 & App. C.3–C.5）

![Table 5: Held-out lift with frozen Qwen3-4B executor](images/table5-heldout-lift.png)

*Table 5（原文 p.13）：三大开源任务上冻结 `Qwen3-4B` 执行器配 `Qwen3-4B` LoRA 顾问的留出测试集净增益汇总。*

#### （1）WebShop（500 标准测试题，Sec 5.2 & App. C.3）
- **核心结果**：平均分 **`54.62 → 63.35`**（`+8.73`），完全成功率 **`3.8% → 23.2%`**（`+19.4 pp`），总分略超原论文模仿+强化学习基线（`62.4`），仍低于 540B ReAct（`66.6` 分 / `40.0%` 成功率）。
- **关键转折——从“泛化失败”到“实例化点击指令”**：早期只在 `6` 臂里选臂仅涨 `+3.65`；从失败笔记里挖出 5 大类 50 条泛化指令逐类在 200 验证题消融时，搜索策略类反而倒扣 `-5.45` 分、回退类倒扣 `-1.93` 分，仅选项配置类微涨 `+1.50`——且保留泛化选项指令（如“检查所有选项按钮并逐一点选”）时总分（`+2.94`）反不如只给臂（`+3.65`）！
  - 对 `5,927` 条未拿满分的训练样本做损失拆解发现：**69% 的丢分来自漏选商品规格选项**（如颜色/尺码）、18% 属性、10% 品类、3% 搜索或提交失败。
  - 于是作者把词表精简为 1 个类目 6 条**实例化指令**（`3.1 select_color` 等），将指令中逐字写明的规格直接渲染为 *"Before clicking Buy Now you MUST click the size button labelled 'xx-large'..."*，一举在验证集拿下 `+8.9` 涨分、测试集 `+8.73`（验证集上顾问 `required_options` 字段 200/200 全匹配；若直接用正则抽选项不靠顾问也有 `19.4%` 成功率，加上顾问从后见轨迹学到的 `arm, effort, expected_tools` 则推至 `23.2%`）。
  - 另外验证：给建议里塞入基于默认分三等分的 `difficulty` 标签会倒扣 **`-2.95` 分**；把品类和价格也写成“核验是否真的符合男式衬衫”等核验型指令会诱导代理频繁退回重搜，倒扣 **`-1.85` 分**。

![Figure 5: WebShop score lift over no advice](images/fig5-webshop-reference.png)

*Figure 5（原文 p.25）：(a) 500 测试题上仅选臂（`+3.65`）、臂+泛化选项指令（`+2.94`）与实例化完整建议（`+8.73`）对比；(b) 200 验证题上 `best-arm oracle`（`+9.59`）、重跑最优臂（`+6.49`）与完整顾问（`+8.16`）对比——顾问之所以能反超重跑最优臂，正因 `required_options` 注入了任何策略臂都不携带的具体参数信息。*

#### （2）BIRD Text-to-SQL（1,074 测试题，Sec 5.3 & App. C.4）
- **核心结果与三参照系落差（Figure 6）**：执行准确率从 **`40.04%` 升至 `43.11%`**（`+3.07 pp`）。但在同一 1,074 测试集上，`best-arm oracle` 为 **`+20.11 pp`**、把胜出臂重跑一遍的执行天花板为 **`+11.27 pp`**——学生顾问仅捕获了执行天花板的 **约 27%**。核心受限于**信息可见性不对称**：BIRD 顾问只看到自然语言问题与 `evidence` 提示、**看不到数据库 schema**，因而无法像 WebShop 那样直接从输入抄出精确的表名与列名。
- **按难度拆分与 72 题“好题翻错”回归分析（App. C.4）**：
  - 按 BIRD 官方难度拆解：简单题 **`+5.19 pp`**、中等题 **`+0.93 pp`**、**最难（challenging）题反而退步 `-4.21 pp`**。
  - **72 题从对变错（When the advice hurts）**：诊断模型逐条排查这 72 道退步题发现，主因是小执行器对指令的**过度套用（over-application）**——比如硬加表连接导致行数翻倍、把原本正确的字面量（如 `'CA'`）“纠正”成 `'California'`、或在相似列名间选错；且这 72 题里约 **2/3 使用的是 `default` 臂**，说明伤害直接来自指令文本本身；63 条指令中有 **4 条总体呈净负向**（以 `use_conditional_aggregation_for_pivoted_metrics` 为首）。
  - **94% 残余错题早有对应指令覆盖**：抽检 180 道有无建议皆错的题，**94% 的根因在现有 63 条指令库里已有条目对应**；若不靠前置静态预测而直接跑完 9 臂再选“首个无报错 SQL 或多数表决 SQL”，执行准确率可再涨约 **`+6 pp`**（目前顾问的两倍）。

![Figure 6: BIRD's three reference points](images/fig6-bird-reference.png)

*Figure 6（原文 p.26）：BIRD 1,074 测试题上的三层参照系对比，直观反映顾问看不到数据库 schema 时前置建议的增益落差（`+3.07` vs 执行天花板 `+11.27` vs 单次采样 oracle `+20.11`）。*

#### （3）ExpertLongBench（100 测试文档 × 6 任务，Sec 5.4 & App. C.5）
- **核心结果与任务极度分化（Table 8）**：450 篇训练文档跨 6 项任务共享 8 个臂和 9 类 57 条指令，整体清单覆盖率从 **`49.7% → 54.5%`**（`+4.9 pp`；注：App. C.5 明确此处采用裁判判定清单字段覆盖比例，与原论文清单抽取 F1 不可直接横比）。
- **跨任务策略臂串扰（App. C.5）**：按任务拆解见 Table 8，收益几乎全集中于 `T11 安全审计`（**`+20.4`**, `n=18`）和 `T04 教学评估`（**`+9.0`**, `n=19`）；其余四项任务零增长甚至倒退（`T06 临床病历 -1.0`、`T07 分子描述 -1.9`）。原因在于每项任务平均仅 ~75 篇训练文档共享 8 个臂，顾问虽然能按任务挑对细粒度 `directive`，却在挑选**整段策略臂**时严重发生跨任务串扰——例如把专治 `T11` 的 `security_threat_frame_first` 套用到了 `18/18` 篇临床病历和 `7/9` 篇材料合成论文上！

![Table 8: ExpertLongBench lift by task](images/table8-expertlongbench.png)

*Table 8（原文 p.27）：ExpertLongBench 六大子任务按题量、净增益、最常被顾问选中的策略臂（括号内为命中次数）与典型指令拆分，清晰暴露了 `T03`/`T06`/`T07`/`T08` 上的跨任务臂误选。*

---

## 3. 读者批判与局限分析（分析，非原文主张）

1. **收益本质受制于“特权信息可从输入恢复”的理论边界，且强弱模型受益机制截然不同**：HSAD 把 WebShop（`+19.4 pp` SR）与 FrontierFinance（`+3.7 pp`）放在一起展示，但机制完全不同——WebShop 的主力涨分来自用 4B 顾问去“抄录输入里本就明写的尺寸/颜色词成强硬点击命令”，本质是在帮弱执行器补足指令参数提取短板（甚至文章也承认该字段用纯正则规则就能取代顾问拿到 `19.4%` SR）；一旦真正有用的信息（BIRD 数据库 schema）未写入输入 $x$，学生顾问立刻卡在执行天花板的 **27%**，最难题还倒跌 `-4.21`。这强力印证了 On-Policy Self-Distillation [18] 的核心结论：后见蒸馏只对“跨输入共享规则”与“可从输入推断的特征”有效，对缺失上下文的实例专有事实无能为力。
2. **建议对小执行器缺乏“安全护栏”，且实验暴露了多处非单调回归**：论文将建议定位为“执行器可自由忽略的软性指导”，但实证表明小执行器（`Qwen3-4B`）恰恰没有甄别能力——BIRD 中 **72 题从对翻错**（2/3 出自 `default` 臂下的指令过度应用，且 4/63 指令净负向）、WebShop 中泛化指令拉低得分、验证核验指令扣 `1.85` 分、`difficulty` 标签扣 `2.95` 分，连 FrontierFinance 强执行器都在保留 `effort` 字段时被拉低 `0.7 pp`（Table 4）。工程落地若不配“每条指令的留一验证剔除门禁”，上线闭集词表反而可能引入静默回归。
3. **单次评估、无置信区间与多套评价口径并存**：作者在 Sec 7 坦白所有实验均仅做**单次采样评估（single evaluation run）**，无多种子均值与方差/显著性检验。而 `App. C.1` 自己也指出单次采样存在明显波动（WebShop 验证集上 `best-arm oracle +9.59` 重跑一次就跌成 `+6.49`，BIRD 更是从 `+20.11` 跌成 `+11.27`）。在此波动量级下，FrontierFinance 榜单 `56.6%` vs `56.0%`、Table 7 验证集 `69.2%` vs `69.1%`、以及 ExpertLongBench 各子任务仅 `n=9–19` 篇的分化结论均缺乏统计稳健性验证；此外 Table 3（榜单配置 `no advice = 52.9%`）与 Table 7（部署配置 `no advice = 45.4% all / 53.9% essential`）采用了不同基线配置，阅读时不可混比。
4. **重资产离线收集成本与“无执行反馈的离线 RL”困境**：FrontierFinance 上全臂试跑 `1,819 × 4` 次滚动按文中每轮 ~$1 估算约需七千余美元算力账单，而 BIRD 也需重跑 `9,428 × 9` 次查询（另加正反向全量比较一遍）；若后续想省掉重跑用“字段匹配度”离线跑 GRPO 精调顾问，App. C.2 已经验证这条路走不通——代理奖励虽可涨但下游质量反降。未来若不引入低成本环境近似器或**执中重试（in-episode revision after tool errors）**，面对动态长链路任务依然较重。
5. **跨执行器与跨数据集泛化未实测**：主设定绑定闭源 Samaya 代理配 `8B` 顾问，其余三域统一绑死 `Qwen3-4B` 配 `4B` 顾问，同一顾问能否跨强弱执行器迁移（如 `4B` 顾问训自 `Qwen3-4B` 后直接挂载到另一模型族或更大模型上）原文未做任何实验验证。

---

## BibTeX

```bibtex
@techreport{koyluoglu2026hsad,
  title       = {Hindsight Structured Advice Distillation: Steering Executor Agents with Advisors Trained on Their Failures and Task Characteristics},
  author      = {Koyluoglu, O. Ozan},
  institution = {Samaya AI},
  year        = {2026},
  month       = oct,
  number      = {arXiv:2610.13000},
  url         = {https://arxiv.org/abs/2610.13000}
}
```
