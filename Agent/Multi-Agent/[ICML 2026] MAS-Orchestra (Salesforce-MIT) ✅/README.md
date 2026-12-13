# MAS-Orchestra: Understanding and Improving Multi-Agent Reasoning Through Holistic Orchestration and Controlled Benchmarks

| 元信息 | |
|---|---|
| **标题** | MAS-Orchestra: Understanding and Improving Multi-Agent Reasoning Through Holistic Orchestration and Controlled Benchmarks |
| **作者** | Zixuan Ke¹, Yifei Ming¹, Austin Xu¹, Ryan Chin², Xuan-Phi Nguyen¹, Prathyusha Jwalapuram¹, Jiayu Wang³, Semih Yavuz¹, Caiming Xiong¹, Shafiq Joty¹（通讯：Zixuan Ke、Shafiq Joty） |
| **机构** | ¹Salesforce Research · ²MIT · ³University of Wisconsin-Madison |
| **发表** | **ICML 2026 Poster**（*Proceedings of the 43rd International Conference on Machine Learning*, PMLR 306:56527–56570 · [PMLR 页面](https://proceedings.mlr.press/v306/ke26c.html) · [ICML 海报页](https://icml.cc/virtual/2026/poster/66445)） |
| **arXiv** | [arXiv:2601.14652](https://arxiv.org/abs/2601.14652)（v1 2026-01-21 → v5 2026-05-21；本笔记以 **v5，44 页** 为页码依据。PMLR 版同为 44 页，逐页文本比对仅 p.9–11 不同：PMLR 版在 p.9 多一段模板式 Impact Statement，参考文献随之后移，其余页码与 v5 一致） |
| **代码** | [SalesforceAIResearch/MAS-Orchestra](https://github.com/SalesforceAIResearch/MAS-Orchestra)（核对于 commit `7b76abc`，2026-12-10 已 **ARCHIVED**；基于 verl；放出 3 个 Qwen2.5-7B 编排器检查点：AIME step-180、HotpotQA step-250、BrowseComp+ step-140） |
| **数据** | [Salesforce/MASBench](https://huggingface.co/datasets/Salesforce/MASBench)（Apache-2.0；5 轴 + `combine` 共 6 个配置，最后修改 2026-06-11） |
| **项目页** | [mas-orchestra.salesforceresearch.ai/mas_r1](https://mas-orchestra.salesforceresearch.ai/mas_r1/)（含在线 Demo） |
| **类型** | 方法论文 + 受控基准（训练期、单步「整体编排」的函数调用式 RL 编排器 + 5 轴可控合成基准 MASBENCH） |
| **图表来源** | Ke 等，[arXiv v5](https://arxiv.org/abs/2601.14652v5)，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。图表从原文裁出，跨页清单拼接。编号框与留白由读者添加，相关图像沿用同一许可，作者未参与这些标注 |

> **当前深度**：通读 arXiv v5 全 44 页（正文 §1–7 与附录 A–H），逐项核对官方 PDF、PMLR 页、官方代码仓（commit `7b76abc`）与 HF 数据集实际行数；从 PDF 以 220 DPI 直接裁出 26 张原图/原表/原文清单，对 Figure 1、Figure 2、Figure 3、Table 3、Table D.2 做零遮挡编号红框标注。文中 **「观察」= 论文、代码或数据里能直接看到的；「推断」= 我们的分析**，两者分开写。

---

## 一句话总结

MAS-Orchestra 把「自动设计多智能体系统（MAS）」写成一次性的函数调用式 RL 问题：一个 **7B 指令模型（Qwen2.5-7B-Instruct）** 只用 `create_agent` / `create_flow` 两个原语（实际实现为 XML 的 `<agent>` 与 `<edge>` 块），**在一次生成中写出完整的子智能体 DAG**；规则解析器按拓扑序执行这张图，编排器全程看不到中间结果，只拿最终答对与否的 0/1 奖励做 GRPO（组大小 32，8×H200）。配套的合成基准 **MASBENCH** 沿 Depth / Horizon / Breadth / Parallel / Robustness 五轴控制任务结构，结论是 MAS 的收益取决于任务结构与子智能体能力：子智能体较弱（Qwen-7B）时 Horizon/Breadth/Parallel 有明显增益，换成 GPT-OSS-120B 后增益基本消失，只有 Robustness（对抗注错）一轴 MAS 一直显著好于 SAS。公开基准上（子智能体统一为 GPT-OSS-120B low）报告 Avg@8：AIME24 `66.25`、AIME25 `61.25`、HotpotQA `49.00`、BrowseComp+ `11.00`、GPQA `65.21`，并称较强基线有 `>10×` 的调用/Token/费用优势。

---

## 核心贡献

1. **单步整体编排的 RL 表述（§3, Fig 2, App. F–H）**：子智能体是只暴露签名的黑盒函数（CoT / SC / Debate / Reflexion / Search），编排器每题只做一次决策，输出整张图；用户用二值的 **DoM（Degree of MAS ∈ {Low, High}）** 限定结构空间（Low：自己答或最多委派 1 个子智能体；High：任意 DAG）。作者称这是第一个训练「整体编排」的方法（Table 1）。
2. **MASBENCH 五轴受控基准（§4, Table 2, App. A）**：从 iGSM 依赖图生成数学题，按图结构定 Depth / Horizon / Breadth / Parallel 四轴；Robustness 轴把 iGSM 子题与 RULER 的大海捞针（NIAH）题交织，再给子题附上「verify before you take it」形式的错误提示。训练/测试按生成哈希分开，防模板泄漏。
3. **三组受控分析 + 公开基准验证（§5–6, App. C–D）**：任务结构 / 编排器初始化（指令模型 vs 推理模型）/ 子智能体推理强度；在 5 个公开基准上对比 standalone 子智能体、AFlow、MaAS、MAS-Zero、MAS-GPT、ToolOrchestra 以及 GPT-5、Claude-Sonnet-4.5 直接当编排器。

---

## 对我们的用处（泛化）

- **编排器派发的设计空间**：这是「编排器一次性规划、执行期不回看」这一极端设计的干净样本，可作多轮派发 / 在线重规划方法的对照：它省掉了编排器的多轮开销，代价是无法根据子智能体中间结果纠错。
- **计量口径**。主表用 Avg@8，未报方差。训练期的委派分布不能直接核对测试期的全节点调用。读效率论文时先找任务 ID、推理次数、内部调用、摘要器、耗时与本地推理是否一同记录（§5.4）。
- **受控基准的可复用思路**：用「依赖图结构轴 + 验证协议轴」拆任务，做 MAS 与 SAS 的受控对比；但要同时控制总算力 / 总输出长度，否则 MAS 的收益可能只来自它多用了 Token（见批判第 3 条）。
- **编排器底座选型**：指令模型比推理模型更愿意分工，这个现象值得复核；但论文的对比混入了格式遵循、规模与输出长度上限等因素，不能直接当结论用。

---

## 图表与原文清单（v5 页码；✔ = 本笔记已从 PDF 裁出原图）

| 编号 | 页 | 内容 | 本笔记 |
|---|---|---|---|
| Figure 1 | p.1 | 成本–准确率帕累托图（AIME24 与 GPQA 均值） | ✔ + 红框 |
| Figure 2 | p.2 | 范式对比 + MAS-Orchestra 架构 | ✔ + 红框 |
| Table 1 | p.3 | 自动 MAS 方法特性对比 | ✔ |
| Table 2 | p.5 | 五轴定义 / 验证协议 / 示例 | ✔ |
| Figure 3 | p.6 | SAS vs MAS 跨轴（两种子智能体） | ✔ + 红框 |
| Figure 4 | p.7 | 编排器初始化：Qwen-7B vs GPT-OSS-20B | ✔ |
| Figure 5 | p.7 | 子智能体推理强度 low/mid/high | ✔ |
| Table 3 | p.8 | 公开基准主表（Avg@8） | ✔ + 红框 |
| Table A.1 / A.2 | p.13 / p.16 | MASBENCH 与公开数据统计 | ✔ |
| Table B.1 | p.17 | 训练超参与硬件 | ✔ |
| Figure C.1 | p.17 | Robustness 轴 SAS vs MAS | ✔ |
| Table C.1 | p.18 | Robustness 示例 | ✔ |
| Figure C.2 | p.19 | 全轴子智能体数量/长度/宽度统计（20 子图） | 未裁（只用文字结论） |
| Figure C.3 | p.20 | 分轴训练 vs 合并训练 | 未裁（只用文字结论） |
| Figure C.4 / C.5 | p.20 | 有/无对抗训练数据；同规模 RLM（DS-7B） | ✔ |
| Figure C.6 / C.7 | p.21 | RLM vs LLM 生成结构统计；120k 上下文 | ✔ |
| Table C.2 | p.22 | RLM vs LLM 编排示例 | ✔ |
| Table D.1 | p.23 | 子智能体与编排决策项 | ✔ |
| Figure D.1 / D.2 / D.3 | p.23–24 | AIME24 低 DoM / HotpotQA / BrowseComp+ 高 DoM 训练期结构统计 | ✔ |
| Table D.2 | p.25 | 推理开销（调用数 / Token / 美元 / 耗时） | ✔ + 红框 |
| App. G.2 清单 | p.29–31 | 高 DoM 的 `<agent>` / `<edge>` 模式与图合法性约束 | ✔（拼接） |
| App. H.2 清单 | p.41–42 | 高 DoM 规则解析器 | ✔（拼接） |

---

## 1. 背景与动机（§1–2, Fig 1, Fig 2, Table 1）

![Figure 1 编号红框标注](images/annotated/fig1-cost-pareto-boxes.png)

*Figure 1（p.1；[原图](images/fig1-cost-pareto.png)）：纵轴为 AIME24 与 GPQA 的平均准确率，横轴为两者总推理成本（美分），两根轴都有断轴，刻度不均匀。*

- **`[1]`** MAS-Orchestra 位于帕累托前沿，按 Table D.2 算两者合计约 8 美分，平均准确率 `(66.25+65.21)/2 = 65.73`。
- **`[2]`** GPT-OSS-120B 的四个 standalone 子智能体与 MAS-GPT。Debate 平均 `63.11`、成本约 68 美分，是准确率最接近的对手。**观察**：按 Table 3 算 CoT 的均值应为 `55.27`，图上方块约在 57 附近（目测读数），图与表略有出入。
- **`[3]`** 纵轴分三段（57–66 / 36–37 / 26–27），视觉上把 MaAS（`36.64`）、ToolOrchestra（`26.57`）与前沿的差距压扁了。
- **`[4]` `[5]`** AFlow（`63.97`，约 6 美元）与 ToolOrchestra（约 7.6 美元）落在高成本一侧。
- **口径限制（观察）**：这张图只统计两个用**低 DoM**（最多 1 个子智能体）的基准，没有多智能体最多、成本最高的 HotpotQA / BrowseComp+；GPT-5、Claude 编排器也不在图中。

![Figure 2 编号红框标注](images/annotated/fig2-paradigm-overview-boxes.png)

*Figure 2（p.2；[原图](images/fig2-paradigm-overview.png)）：左侧为范式谱系，右侧为 MAS-Orchestra 的数据流。*

- **`[1]` 整体编排（本文）**：一个可训练的编排器一次产出完整 MAS，子智能体冻结。
- **`[2]` 顺序编排（对比对象）**：每步加一个组件、用多轮 RL 优化（如 ToolOrchestra、W4S）。作者认为这种方式会带来长视野信用分配、误差累积和局部最优。
- **`[3]` 编排器输出**：`Query → (...thinking...) → Func: create_agent ×k → Func: create_flow`，全部在**一次生成**里完成。正文（§3.1）明确写道：*"The orchestrator does not observe intermediate states or partial results produced during execution."*
- **`[4]` DoM=Low 路径**：虚线，最多实例化 1 个子智能体，答案直接返回。
- **`[5]` DoM=High 路径**：多个子智能体各自执行 `(Sub-)query → process → Return`，再按 flow 汇聚到唯一的汇点（sink）。图中只有编排器带「可训练」标记，子智能体是冻结的。

![Table 1: Comparison of popular automatic MAS approaches](images/table1-method-comparison.png)

*Table 1（p.3）：五个维度（训练方式 / 目标导向子智能体 / 整体编排 / DoM / MAS vs SAS 分析）。*

**观察**：表中只有 MAS-Orchestra 五项全勾，但这些维度是作者自己选的，并且勾选了自家的 MAS-Zero 支持「整体编排」。「目标导向子智能体」这一项在本文里实际指 CoT/SC/Debate/Reflexion 四种提示工作流加一个搜索智能体（Table D.1），子智能体之间的差别主要是工作流不同，而非工具或权限不同。

---

## 2. 方法：单步整体编排与 GRPO（§3, App. B, F, G, H）

### 2.1 形式化与 DoM

- 策略为 `a ∼ πθ(· | x, m)`，`m ∈ {LOW, HIGH}`（Eq. 1）；执行结果 `ŷ = f(x, a)`，其中 `f` 是确定性的规则解析器加执行器（Eq. 2）。
- **DoM 由实验者按基准手动指定，不是学出来的**（观察，§6 "Configurations"）：AIME/GPQA 用 Low，HotpotQA/BrowseComp+ 用 High 并额外开放 DeepResearchAgent。所以「何时该用 MAS」这个判断在公开基准实验里是人做的，编排器只学「在给定 DoM 下怎么编排」。
- 低 DoM ≠ SAS：编排器仍要决定自己答、整题委派还是委派子任务，以及选哪个子智能体、怎么配置（§3.1）。

### 2.2 `create_agent` / `create_flow` 的真实形态

![Listing G.2: High-DoM sub-agent and edge schema](images/listingG2-agent-edge-schema.png)

*App. G.2 高 DoM 系统提示（p.29–30 拼接）：`<agent>` 块对应 create_agent，唯一的 `<edge>` 块（可含多组 `<from>/<to>`）对应 create_flow。*

![Listing G.2: Graph validity constraints](images/listingG2-graph-constraints.png)

*App. G.2 用户提示中的图合法性约束（p.30–31 拼接）。*

**观察**：
- 「函数调用」实际是**一次输出里的 XML 结构化文本**，不是多次往返的 tool call。约束包括：必须是 DAG、有且仅有一个 sink、禁止自环和环、允许扇出扇入；边与 `${agent_id}` 数据引用必须**双向一致**（有引用就必须有边，有边就必须有引用）；sink 必须直接给出面向用户的答案。
- 子智能体的输入写成 `${X}` 占位符，执行时用上游输出做字符串替换；非空输入会被拼成 `Original task: ...; Current Sub-task: ...`（代码 `mas_r1_reasoner/rewards/utils/harmony_parser/medium.py` 生成的 forward 函数）。也就是说，**每个子智能体都能看到完整原题**，上下文只增不减。
- 提示里有一处自相矛盾：G.2 的 schema 仍写 `<agent_output_id>`、只列 4 种智能体，而同节用户提示要求 `<agent_id>` 并列出 5 种（含 WebSearchAgent）。

![Listing H.2: High-DoM rule-based parser](images/listingH2-highdom-parser.png)

*App. H.2 高 DoM 解析器（p.41–42 拼接）：抽取 agent → 抽取 edge → 单 agent 直接执行 / 多 agent 无边则报错 → 校验 DAG 与唯一 sink → 拓扑排序 → 生成 forward。*

### 2.3 规划与执行能否多轮？（重点核查）

| 层级 | 是否多轮 | 证据 |
|---|---|---|
| 编排器规划 | **否**。每题一次生成，无重规划、无反馈回路 | §3.1 原文；Fig 2；Eq. 2 |
| 编排器观察执行 | **否**。只在训练时以最终 0/1 奖励间接学习 | §3.1 "does not observe intermediate states" |
| 子智能体内部 | **是**。Debate 最多 5 轮（2+ 角色）+ 终裁；Reflexion 最多 5 轮 critic→重答（可提前停）；SC 采样 5 次投票；Search 多轮自主检索 | App. G.3 代码清单；配置 `max_round: 5`、`max_sc: 5` |
| 子智能体之间 | **单向数据流**。DAG 无环，下游只读上游的最终输出 | App. G.2 约束；H.2 |
| 执行并发（推断 + 代码观察） | 发布代码生成的 forward 里是 `for agent_id in execution_order: ... await`，**同一题内按拓扑序串行执行**；论文 D.4 所说的 "asynchronous sub-agent execution" 更可能指不同题或不同 rollout 之间的并发（`max_concurrency (sub-agent)=128`）。图中的「并行」是逻辑上的独立，不代表实际同时运行 | `harmony_parser/medium.py` forward 模板；Table B.1 |

### 2.4 GRPO、奖励与真实训练资源

![Table B.1: Key hyper-parameters](images/tableB1-hyperparams.png)

*Table B.1（p.17）：train batch 64、组大小（rollout n）32、编排器最大回复长度 8,192（指令模型）/ 120,000（推理模型）、prompt 上限 15,000、子智能体并发 128、硬件 **8 × H200（141GB）**、框架 verl。*

- **奖励（Eq. 3）**：最终答案对得 1、错得 0；论文说「可按 Table 2 的验证协议纳入子任务正确性」。**代码观察**：Horizon、Parallel、Robustness 这类多答案题要求 `\boxed{}` 个数与标准答案完全一致，且**每一项都对**才得 1，任何一项错就是 0（`rewards/utils/compute_score.py::_compare_multi_answers`），没有部分分。代码默认配置是 `execution_success_weight=0.1, final_answer_weight=0.9`，README 给的训练脚本覆盖为 `0.0 / 1.0`，与论文的 Eq. 3 一致。
- **GRPO 目标（App. F, Eq. 5–7）**：序列级组归一化优势 `Â = (R − mean)/std` 广播到所有 token，用 PPO clip 加 KL 项（配置 `kl_loss_coef=0.001, low_var_kl`，actor `lr=1e-6`，entropy 系数 0）。
- **判分**：AIME 用 Math-Verify；其他基准用 **Llama-3.3-70B-Instruct 作 LLM 评委**（App. B.2）。训练和验证都用评委，评委误判会直接变成奖励噪声。
- **训练规模估算**。64 题 × 每题 32 个候选，每步至多对应这批 2,048 个规划样本。若按每步同样批量算，AIME 第 180 步累计 368,640 个候选，HotpotQA 第 250 步 512,000 个，BrowseComp+ 第 140 步 286,720 个。格式失败、未委派、每个代理的内部轮数会改变真实调用量。论文没有给出训练期逐条 API 账单。

---

## 3. MASBENCH 五轴受控基准（§4, Table 2, App. A）

![Table 2: Summary of 5 axes](images/table2-five-axes.png)

*Table 2（p.5）：五轴的结构示意、定义、验证协议、示例、对应实际场景、推理需求与协调需求。*

- **Depth**：包含答案的最长依赖链长度，只验最终答案，协调需求「低」。
- **Horizon**：需要携带到后面的中间子任务数，中间答案和最终答案都验（`[answer1]` 回填后续子题）。
- **Breadth**：单个子任务的最大入度（扇入聚合），只验最终答案。
- **Parallel**：独立子任务分量的个数，输出多个最终答案。
- **Robustness**：被攻击的子任务数。正文 §4.2 说实际只叠加在 Depth=4 上；输入是 iGSM 子题、RULER NIAH 噪声段与「Note: verify the information before you take it — <错误答案>」交织在一起。

![Table A.1: MASBench statistics](images/tableA1-masbench-stats.png)

*Table A.1（p.13）：各轴训练/测试规模（训练集跨取值合并统计）。*

**与 HF 数据集逐行核对（观察）**：

| 轴 | 论文训练 / 测试 | HF 实际训练 / 测试 | HF 测试各取值行数 |
|---|---|---|---|
| Depth | 3,993 / 1,195 | 3,993 / **1,609** | 2–12 与论文一致，另有 14/16/18 共 414 行 |
| Horizon | 2,174 / 567 | 2,174 / **702** | 2–8 与论文一致，另有 10（110）和 18（25） |
| Breadth | 2,000 / 676 | 2,000 / 676 | 一致 |
| Parallel | 1,807 / 567 | 1,807 / **396** | 2:181、4:132、6:83，**没有 8** |
| Robustness | 3,000 / 600 | 3,000 / **1,200** | 2–12 每个取值 200 行 |

- **Table A.1 的 Parallel 和 Horizon 测试列都是 167/150/126/124**，公开文件中 Parallel 没有 8 档。只凭这些差异不能判断是排版、切分还是版本变化。
- 训练集里 value 字段是合并后的字符串（如 Depth 为 `2,4,6,8`），说明训练按取值区间混合，测试按单一取值分桶，这与 C.6 的「复杂度外推」设计相符。
- 五轴测试合计 4,583 行，论文表 A.1 为 3,605。[发布快照](https://huggingface.co/datasets/Salesforce/MASBench/tree/f1d57e20c304c5e42fa77c1a0412de2bc7ad52a3)的 `combine/train` 有 22,948 行。按原样 `prompt_json` 的 UTF-8 字节取 SHA-256，去重后 12,974 个，与五轴训练集合相同。五轴测试的 4,583 个提示串与训练精确交集为零。该检查不排除模板或语义近似。

---

## 4. 受控实验：什么因素决定 MAS 的收益（§5, App. C）

所有受控实验只用 **CoTAgent** 这一种子智能体（排除工作流差异），DoM=High，编排器初始化为 Qwen2.5-7B-Instruct；SAS 是同一个 CoTAgent，不做训练（§5 开头）。

### 4.1 任务结构与子智能体能力（RQ1, Fig 3, Fig C.1, C.4）

![Figure 3 编号红框标注](images/annotated/fig3-sas-vs-mas-axes-boxes.png)

*Figure 3（p.6；[原图](images/fig3-sas-vs-mas-axes.png)）：上排子智能体为 Qwen-7B，下排为 GPT-OSS-120B（low）；蓝色为 SAS（CoT），橙色斜纹为 MAS。*

- **`[1]` Depth + 弱子智能体**：MAS ≈ SAS（例如 Depth=2 约 0.50 vs 0.49）。作者的解释是严格串行的题让单条 CoT 少掉分支和协调开销。
- **`[2]` Breadth / Parallel / Horizon + 弱子智能体**：增益明显。Horizon 在 2/4/6 处约为 `0.21 vs 0.11`、`0.13 vs 0.02`、`0.09 vs 0.015`（目测读数）；Breadth=8 约为 `0.18 vs 0.10`。
- **`[3]` 换成 GPT-OSS-120B 后**：四个轴上的差距**几乎全部缩到 0–2 个点**，Parallel 在 2/4 处两者几乎重合。作者据此提出「MAS 在子智能体能力边缘最有效（edge of competence）」。

![Figure C.1: Robustness with GPT-120b sub-agent](images/figC1-robustness.png)

*Figure C.1（p.17）：Robustness 轴，GPT-OSS-120B（low）作子智能体；SAS 在所有取值上接近 0，MAS 依次约为 0.46 / 0.16 / 0.09 / 0.05（取值 2/4/6/8）。*

![Table C.1: Robustness example](images/tableC1-robustness-example.png)

*Table C.1（p.18）：同一道 Robustness 题。SAS 直接采信了注入的错误 magic number；MAS 拆成「抽取 magic number」与「计算」两个子任务，再由一个 sink 智能体汇总。*

![Figure C.4: With vs without adversarial training data](images/figC4-adversarial-training.png)

*Figure C.4（p.20）：在合并数据上训练时，不含对抗样本的 MAS 在 Robustness 上也接近 0；含对抗样本时取值 2 约 0.32，取值 4/6 都接近 0。*

**观察与推断**：
- 所谓 Robustness 「一贯更好」主要集中在**取值 2**；到取值 4 以上，MAS 的绝对分数降到 0.16 以下，在合并训练下更接近 0（Fig C.4）。
- 这项收益**需要专门喂对抗训练数据**（C.2 原文："Explicit inclusion of adversarial data is therefore necessary"）。所以它更像「学到了针对该注入模板的拆解套路」，不能直接说明 MAS 结构本身更抗污染。
- §5.3 写明受控实验中子智能体默认最大输出长度为 **512 tokens**。Robustness 题要从长噪声段里输出 4 个以上 `\boxed{}` 答案，而且奖励全对才给分。SAS 只有 1 次 512 token 的预算，MAS 拆成多个子智能体后**总输出预算成倍增加**。SAS 接近 0 是否来自截断或格式失败，论文没有报告（推断：可能存在一个与结构无关的算力混杂因素，见 §4.3）。

### 4.2 编排器初始化：指令模型 vs 推理模型（RQ2, Fig 4, C.5, C.6, Table C.2）

![Figure 4: LLM vs RLM orchestrator](images/fig4-llm-vs-rlm-orchestrator.png)

*Figure 4（p.7）：蓝色为 Qwen2.5-7B-Instruct 编排器，橙色为 GPT-OSS-20B（low）编排器，子智能体均为 GPT-OSS-120B（low）。各轴差距约 1–4 个点（目测），没有误差条。*

![Figure C.5: Same-size RLM](images/figC5-rlm-size.png)

*Figure C.5（p.20）：同为 7B 的 DeepSeek-R1-Distill-Qwen-7B 作编排器（合并训练），四轴都远低于 Qwen-7B（如 Depth 约 0.17 vs 0.84）；这张图没有 Horizon 轴。*

![Figure C.6: Agent statistics RLM vs LLM](images/figC6-agent-stats-rlm-llm.png)

*Figure C.6（p.21；Depth=4 训练过程）：推理模型编排器的「1 个智能体」占比从约 20% 升到约 48%（最多但未过半）；指令模型以 3 个智能体为主（约 82%），链长 3、宽度 1。*

![Table C.2: RLM vs LLM example](images/tableC2-rlm-vs-llm-example.png)

*Table C.2（p.22）：GPT-OSS-20B 在 thinking 里先自己算出 "Thus answer 42"，然后只委派一个空输入的 CoTAgent（输出 21，错）；Qwen-7B 拆成「解析 → 求解 → 验证 → Final_Answer」（输出 19，对）。*

**批判（推断）**：「推理模型不适合当编排器」这个结论至少混入了 4 个因素：
1. GPT-OSS-20B 与 Qwen-7B 的规模和模型家族都不同；
2. 两者的最大回复长度分别是 120k 与 8,192，micro-batch 也不同（Table B.1）；
3. DS-R1-Distill-7B 遵循指令和 XML 格式的能力明显较弱，非法图会直接得 0 分，但论文**没有报告合法编排率**；
4. 没有方差，Fig 4 的差距只有几个点。

Table C.2 的例子还说明，推理模型先在 thinking 里自己解题，**会让编排器本身消耗大量 Token**（上限 120k，不代表实际长度）。这部分开销属于「全节点费用」，但没有出现在任何成本表里。

### 4.3 子智能体推理强度与上下文长度（RQ3, Fig 5, C.7）

![Figure 5: Reasoning effort](images/fig5-reasoning-effort.png)

*Figure 5（p.7）：编排器在 low 强度、512 token 输出上限下训练，评测时把子智能体换成 low/mid/high。提高推理强度并没有带来提升，作者归因于超出上下文长度上限。*

![Figure C.7: Longer context](images/figC7-context-length.png)

*Figure C.7（p.21，§C.8 标题注明是 high 推理强度）：上限从 512 放宽到 120k 后，Breadth、Horizon 上 SAS 与 MAS 一起上升、曲线几乎重合；Robustness 在取值 2 时 MAS 仍高于 SAS（512：约 0.185 vs 0.065；120k：约 0.22 vs 0.08，目测读数），取值 4 以上两者都接近 0。*

**观察与推断**：
- C.7 在 high 推理强度下放宽单代理预算，Robustness 取值 2 仍相差约 0.14。C.1 的推理强度和预算不同，两图不能直接相减。这一对照也未排除 low 强度、512 token 主设置的预算混杂。
- 同样是 Qwen-7B 编排器、GPT-120B 子智能体、512 上限，low 强度下 MAS 约 0.46（Fig C.1 / Fig 5），high 强度下只有约 0.185（Fig C.7）。在 low 强度、预算放宽的条件下 SAS 会怎样，论文**没有做**。所以上一节「SAS 接近 0 可能部分来自 512 token 预算」这个混杂因素仍然没有排除。

---

## 5. 公开基准（§6, App. D）

### 5.1 设置

- 子智能体统一为 GPT-OSS-120B（low）；编排器为 Qwen2.5-7B-Instruct。AIME/GPQA 用 DeepScaleR（40,315 题）训练，GPQA 视为 OOD；HotpotQA 用自带训练集；BrowseComp+ 正文写使用 80% 训练，表 A.2 列 1,066/200。后两个数相加为 1,266，训练占比约 84.2%。[当前公开集](https://huggingface.co/datasets/Tevatron/browsecomp-plus)为 830 题。精确题单和抽样关系仍需确认。
- 推理期基线（AFlow / MaAS / MAS-Zero）使用与本文相同的 7B 编排器；训练期基线（MAS-GPT / ToolOrchestra）使用官方放出的编排器。所有方法共用同一组子智能体，因此作者自己也承认这「可能与原训练环境不同」。

![Table A.2: Public benchmark data](images/tableA2-public-data.png)

![Table D.1: Sub-agents](images/tableD1-subagents.png)

*Table A.2（p.16）与 Table D.1（p.23）：数据规模；各子智能体需要编排器填写的参数只有 `Input`（Debate 另需角色列表）。Search 在 HotpotQA 上用 DuckDuckGo，在 BrowseComp+ 上用 BM25。*

### 5.2 主表（Table 3）

![Table 3 编号红框标注](images/annotated/table3-public-benchmarks-boxes.png)

*Table 3（p.8；[原图](images/table3-public-benchmarks.png)）：Avg@8；"—" 表示「不适用」。*

- **`[1]` standalone 子智能体**：Debate（AIME24 `62.08` / AIME25 `57.50` / GPQA `64.14`）是低 DoM 的强基线；DeepResearchAgent（HotpotQA `46.44` / BrowseComp+ `8.56`）是高 DoM 的强基线。MAS-Orchestra 相对这两个最强 standalone 子智能体的增益为：AIME24 `+4.17`、AIME25 `+3.75`、HotpotQA `+2.56`、BrowseComp+ `+2.44`、GPQA `+1.07`。
- **`[2]` AFlow 在 GPQA 上 `65.43` > MAS-Orchestra `65.21`**（观察），但 MAS-Orchestra 一列被整体加粗，正文也写的是 "consistently outperforms strong baselines across **all** evaluated benchmarks"。
- **`[3]` 训练期基线与 N/A**：MAS-GPT 在 HotpotQA/BrowseComp+ 上是 "—"；AFlow、MaAS 在这两个搜索基准上也是 "—"；MAS-Zero 整行是「7B 编排器生成不出合法 MAS」。**论文没有解释为什么这些方法在搜索基准上「不适用」**。推断：这些代码式或推理期框架没有接入多轮 Search 子智能体，结果是高 DoM 的两个基准上只剩 ToolOrchestra（`37.44` / `1.38`）和两个闭源编排器可比。D.2 还提到 MAS-GPT 生成失败时会回退到 SC，ToolOrchestra 常常拒绝调用工具，两个训练期基线都偏弱。
- **`[4]` GPT-5 与 Claude-Sonnet-4.5 当编排器**：HotpotQA `25.87`（低于 CoTAgent 的 `33.56`），Claude 在 GPQA 上只有 `21.72`（远低于 CoTAgent 的 `60.54`）。论文**没有说明这两行的提示、DoM、可用子智能体和解析失败率**。一个强 LLM 编排后反而大幅低于它调用的单个 CoT，最可能的解释是格式或解析失败（推断），而不是编排能力本身不足。
- **`[5]` MAS-Orchestra**。主表没有方差或置信区间。AIME 每套 30 题，1 个百分点相当于平均每次多对 0.3 题。BrowseComp+ 按表 A.2 的 200 题换算，11.00 和 8.56 约为每次 22 和 17.1 题。Avg@8 不能据此反推哪些具体问题至少成功一次。

### 5.3 生成的 MAS 长什么样（Fig D.1–D.3）

![Figure D.1: Low DoM on AIME24](images/figD1-lowdom-aime24.png)

*Figure D.1（p.23）：AIME24、低 DoM 训练过程。20 步后「整题委派」约 100%；选用的子智能体在 SC → Debate → Reflexion → Debate → Reflexion 之间反复切换，到 170 步附近 Debate 约 70%、Reflexion 约 28%。*

![Figure D.2: High DoM on HotpotQA](images/figD2-highdom-hotpotqa.png)

*Figure D.2（p.24）：HotpotQA、高 DoM。50 步后几乎 **100% 收敛为「2 个智能体、链长 2、宽度 1」**，即 1 个 WebSearchAgent 接 1 个 CoTAgent。*

![Figure D.3: High DoM on BrowseComp+](images/figD3-highdom-browsecomp.png)

*Figure D.3（p.24）：BrowseComp+、高 DoM。WebSearchAgent 约占 62–68% 的节点，最常见 4–5 个智能体，宽度 3 的占比约 78%，对应正文「每题 3–4 路并行搜索 + 聚合」。*

**推断**：
- 低 DoM 下的「学会挑最强子智能体」，本质上是在 4 个固定工作流里做题目级路由。训练曲线上子智能体选择大幅振荡，说明策略并不稳定。
- HotpotQA 的「高 DoM MAS」收敛成了固定的两段流水线（搜索 → CoT 终答），相对 DeepResearchAgent 的 `+2.56` 很可能只是多了一个 CoT 终答步骤，并非来自复杂编排。
- 这些统计都是**训练期 rollout 的分布**，测试期的结构分布没有报告。

### 5.4 全节点费用证据（Table D.2）

![Table D.2 编号红框标注](images/annotated/tableD2-cost-boxes.png)

*Table D.2（p.25；[原图](images/tableD2-cost.png)）：AIME24（30 题）与 GPQA（198 题）的调用数、Token（百万，含 prompt 与 completion）、美元（按 Together AI 定价）与墙钟时间（千秒）。*

- **`[1]` CoTAgent**：AIME24 共 30 次调用，GPQA 共 198 次，**每题 1 次**。说明这张表统计的是**单次评测**的开销，不是 Avg@8 的 8 次。
- **`[2]` Debate / Reflexion**：每题分别约 `11.1` 次和 `3.7` 次调用（GPQA 上为 `11.0` 次和 `2.6` 次），与 App. G.3 的实现一致（Debate 2 角色 × 5 轮 + 终裁 = 11 次；Reflexion 可提前停止）。
- **`[3]` 训练期基线**：ToolOrchestra 在 GPQA 上 `15.38M` Token、`$5.79`、`92.47ks`，是「>10× 效率」的主要对照对象。
- **`[4]` MAS-Orchestra**：AIME24 `51` 次调用（每题 `1.7` 次）、`0.03M` Token（每题约 1.0K），**比单个 CoTAgent 的 `0.05M` 还少**；GPQA 每题 `1.32` 次调用、`0.22M` Token、`$0.07`、`0.46ks`。

**账单可核到哪一步**。Fig. D.1 描述训练过程。若把末期约 70% Debate、28% Reflexion 套用到测试，并以独立运行的均值 11 和 3.7 次近似，各自加权贡献合计约 8.74 次。3.7 是均值，不能当下界。这个情景与 D.2 的 1.7 不同，可能涉及测试时路由变化、提前停止或统计边界。缺少相同检查点的逐题调用与委派记录，尚不能认定漏计。
- 论文没有说明编排器（本地 7B）的 Token 与 GPU 时间是否计入；
- 墙钟时间对比中只有本文做了异步优化（D.4 原文承认），不是对等比较；
- **高 DoM 的 HotpotQA / BrowseComp+ 没有任何费用数据**，而这正是智能体最多、含多轮搜索、最可能比单个强子智能体更贵的场景；
- 「>10× 效率」只对 MaAS / AFlow / MAS-GPT / ToolOrchestra 成立；相对 standalone Debate，AIME24 上调用数约少 6.5 倍、Token 约少 12 倍，同时准确率高 4.17 个点。需要相同任务上的路由明细，才能区分成本节省与统计范围差异。

---

## 6. 结论与局限

**作者陈述**：MAS 的收益取决于任务结构、验证协议和两端模型的能力，不是普遍成立；MAS-Orchestra 在公开基准上稳定领先，并处于帕累托前沿。附录承认的局限有：训练未完全收敛（C.2 Remark）、高推理强度需要专门的上下文管理训练（§5.3）、Robustness 依赖对抗训练数据（C.2）、墙钟时间含工程优化因素（D.4）。

**独立批判（推断为主，观察处已注明）**：
1. **「整体编排」等于完全开环**：编排器一次规划后不再观察执行结果。这让训练变得简单（单步 RL），但也决定了它无法在线纠错或重规划。HotpotQA 收敛到固定两段流水线、AIME 收敛成单子智能体路由，说明在这些基准上学到的「编排」大多退化成了路由。
2. **DoM 是人工超参**：公开基准上 Low/High 由人按题型指定，「何时用 MAS」这个核心问题并没有交给模型学。
3. **MAS 与 SAS 的对比没有控制总算力**：受控实验中 SAS 只有 1 个 512 token 的 CoT，MAS 有多个；多答案题全对才给分。C.7 只在 high 强度下放宽了预算：Breadth/Horizon 上两者重合，Robustness 取值 2 仍有约 0.14 的差距。主结论所在的 low 强度设置没有做等预算对照，也没有报告 SAS 的截断率。
4. **主表口径**：没有方差；AFlow 在 GPQA 上更高却仍宣称全胜；搜索基准上多数基线是 N/A、原因未说明；训练期基线不在原训练环境中运行；两个闭源编排器的设置没有披露。
5. **费用证据不闭环**：只覆盖两个低 DoM 基准；训练分布无法直接验证测试账单；没有说明编排器 Token 是否计入；训练期的子智能体 API 开销完全没有报告。
6. **数据与表格瑕疵（观察）**：Table A.1 的 Parallel 测试列与 Horizon 逐格一致；HF 数据集比论文多出 Depth 14–18、Horizon 10/18、Robustness 8–12 等取值；表注残留 "as in the screenshot"；提示词里的 schema 自相矛盾（G.2）。
7. **推理模型编排器结论的混杂因素**：规模、模型家族、输出长度上限、格式合法率都没有控制。
8. **代码与论文的差距（观察）**：发布代码在同一题内串行执行 DAG；默认配置的奖励是 `0.1·执行成功 + 0.9·答对`，需要用脚本覆盖才与 Eq. 3 一致；仓库已归档，无法再提 issue。

---

## BibTeX

已对照 [PMLR 官方条目](https://proceedings.mlr.press/v306/ke26c.html) 核对（10 位作者，含 Jiayu Wang；代码仓 README 里的 BibTeX 漏了 Jiayu Wang，不要照抄）：

```bibtex
@InProceedings{pmlr-v306-ke26c,
  title     = {{MAS}-Orchestra: Understanding and Improving Multi-Agent Reasoning Through Holistic Orchestration and Controlled Benchmarks},
  author    = {Ke, Zixuan and Ming, Yifei and Xu, Austin and Chin, Ryan and Nguyen, Xuan-Phi and Jwalapuram, Prathyusha and Wang, Jiayu and Yavuz, Semih and Xiong, Caiming and Joty, Shafiq},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {56527--56570},
  year      = {2026},
  editor    = {Zhang, Tong and Dudik, Miroslav and Jaggi, Martin and Agarwal, Alekh and Li, Sharon and Schuurmans, Dale and Zhu, Jerry and Berkenkamp, Felix and Dong, Hanze and Bietti, Alberto},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/ke26c.html}
}
```
