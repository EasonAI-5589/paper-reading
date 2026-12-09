# HyperSkill: Hypergraph-Structured Skill Memory for Self-Evolving Agents

> **元信息**
> | 字段 | 内容 |
> |---|---|
> | 标题 | HyperSkill: Hypergraph-Structured Skill Memory for Self-Evolving Agents |
> | 作者 | Ruiyao Xu, Tiankai Yang, Wei-Chieh Huang |
> | 单位 | Northwestern University, University of Southern California, University of Illinois Chicago |
> | 发表 | NeurIPS 2026 Poster |
> | arXiv | [2608.16114](https://arxiv.org/abs/2608.16114) |
> | 项目 / 代码 | 原文首页脚注 `1Code is available at ` 预留但未填仓库地址 |
> | 主方向 | [Agent / Skills](../README.md)（关联 [Agent / Memory](../../Memory/README.md)） |
> | 状态 | `✅` 已完成全文精读与红框图表解析 |

> **同名论文消歧**：2026 年共出现三篇名字相近的工作——本文（`arXiv:2608.16114`，Northwestern/USC，**NeurIPS 2026**，`Hypergraph` 结构化技能记忆）；另两篇分别为 NTU 团队的 RL 技能生成/演进工作 [HyperSkill-GRPO](../%5BArxiv%202611.15178%5D%20HyperSkill-GRPO%20%28NTU%29/)（`arXiv:2611.15178`），以及一篇不相关的具身机器人超球面控制论文。检索引用时注意按 arXiv 号区分。

---

## 当前深度

`全文精读（架构图 + 主实验表红框精讲 + 全量设计分类/算法/消融图表留档）`

## 一句话总结

针对传统经验记忆只存扁平矢量库或二元 Pairwise 图、无法表达「一个任务 = 多个子任务 + 多个正反策略联合生效」的高阶关系，**HyperSkill** 用 **$n$-元超图（Hypergraph）** 联合建模 **子任务节点（Subtasks）**、**正策略 / 负教训技能节点（Skills）** 与 **轨迹超边（Hyperedges）**，配合 **子任务路 + 轨迹路双路径超边检索**、**超边共现度技能排序 $\kappa(v)$** 以及周期性的 **质量剪枝 + 结构嵌入融合（$L$-step propagation merging）**；免权重训练、直接挂载到推理循环，在 xBench、GAIA 与 WebWalkerQA 三大基准上全面击败 10 个经验记忆基线（GPT-4o 分别达 **62.00% / 44.24% / 51.18%**，Qwen3-30B-A3B 达 **52.00% / 36.97% / 50.59%**）。

## 核心贡献

1. **体验式记忆三维统一分类框架（Figure 1 / Table 3 & 4）**：指出过往工作（Voyager、ExpeL、AWM、MemP、G-Memory、PlugMem、MemSkill 等）要么存储形态孤立且缺少可组合性，要么图边仅限二元连边（Pairwise）导致多技能并发关联断裂；首次提出基于 **n-ary 超图** 统一「存什么（工作流+正反技能） / 如何结构化与检索（双路） / 如何演化（质量+拓扑维护）」三维度。
2. **双路径超边检索 + 拓扑共现技能提取（Dual-Path Retrieval + $\kappa$-Ranking）**：查询分解为子任务后，一边走 **Subtask Path**（语义匹配高相似子任务再拉回所有关联轨迹超边），另一边走 **Trajectory Path**（整条任务意图检索相似超边），融合后再按技能节点在命中超边集合 $\mathcal{E}^*$ 中的共现频次 $\kappa(v)$ 选出 top-$k_s$ 高复用规律与关联 lesson，无需单独重训练检索策略。
3. **周期性两阶段超图自进化（Quality-Driven Pruning + Structure-Informed Merging）**：每经过 $\lceil 0.1 N \rceil$ 个任务触发一次低开销结构维护——先清理访问量足够但历史效用 $\gamma(v) < \tau_{\text{prune}}$ 的低质节点及其关联超边；再以质量加权共现矩阵 $W_{ij}$ 做 $L$ 步图传播生成结构嵌入 $\tilde{\mathbf{Z}}$，让语义接近且常在同一批有效任务中并肩出现的冗余技能节点自动汇总合并。

## 对我们的用处

- **直接提供「跨任务长尾 Skill 库治理」模板**：当 skill 条目从静态十几条膨胀到几百条甚至跨不同网页/搜索/工具任务流时，[SkillOpt](../%5BNeurIPS%202026%20Spotlight%5D%20SkillOpt%20%28Microsoft-%E4%B8%8A%E4%BA%A4%29%20%E2%9C%85/) 那种单文件拼接必爆上下文且互斥冲突；HyperSkill 用「**任务分解 → 子任务/轨迹双路定位超边 → 共现排序取 top-$k_s=2$ 个极精简核心技能**」天然把注入上下文压到极低水位（Figure 3 显示其 token 消耗远低于 PlugMem / Generative）。
- **「可组合正负教训并存」非常实用**：HyperSkill 的技能节点显式拆成绿色 **Positive Strategy** 与红色 **Error Pattern**（例如 Figure 5 中的 `Source Reliability Blind Spot`、`Accepting Incomplete Data as Final`），并随失败轨迹超边同样入图，让失败踩坑不再被简单丢弃，而是能在相似子任务出现时提前作为预警规则检出。
- **「Self-Judge 无需 GT 的持续自进化」验证范式**：Table 2 专门做了脱离标准答案（Self-Judge）自评自入库的保留率测算（87.7%–96.8% 保留率），为线上无监督部署时的记忆演化可信度提供可直接照用的评估口径。

---

## HyperSkill：论文大纲

### 1. 研究定位：体验式记忆的三维空白

HyperSkill 先从「**存什么**（Trajectories → Workflows → Skills）」、「**怎么组织与检索**（Flat Vector DB vs Pairwise Graph）」与「**怎么演化**（无边界累积 vs 轻量维护）」三条主轴审视现有研究。

![HyperSkill Three Dimensions](./images/fig1-dimensions.png)
*图 1（论文 Figure 1）：经验记忆系统三维设计空间，以及 HyperSkill 将超图（subtasks + skills）、双路检索与结构知情维护合并在统一框架内的定位。*

![HyperSkill Table 3 Taxonomy](./images/table3-taxonomy.png)
![HyperSkill Table 4 Graph Comparison](./images/table4-graph-comparison.png)
*表 3 与表 4（论文 Table 3 & 4）：全量文献分类横向对比。**表 3** 对比了 16 套经验记忆/Skill 体系（包含近期以 RL 协同演化的 [SkillRL](../%5BNeurIPS%202026%5D%20SkillRL%20%28UNC%29/) 与 [MemSkill](../../Memory/%5BNeurIPS%202026%5D%20MemSkill%20%28NTU%29%20%E2%9C%85/)），标出过往方法在结构化可组合性（`Compositional?`）上普遍为 ✗；**表 4** 对比了 13 套图结构记忆系统，区分仅记录环境/用户事实的 *Factual* 记忆（如 HippoRAG、A-Mem、Mem0g、HyperMem、HyperGraphRAG）与面向任务执行经验的 *Experiential* 记忆，表明 HyperSkill 是唯一同时占齐「Experiential + $n$-ary 超图 + 双路共现检索 + 质量拓扑演化」的系统。*

### 2. 方法设计：超图架构、双路检索与周期演化

![HyperSkill Overview Boxes](./images/annotated/fig2-overview-boxes.png)
*图 2 红框精讲（基于论文 Figure 2 标注；[原始高清原图](./images/fig2-overview.png)）：按工作流拆解四大核心模块。*

**红框逐框精讲（对应 Algorithm 1 与 Algorithm 2）：**
- `[1]` **双类型节点与 $n$-元轨迹超图架构（HyperSkill Memory Architecture）**：图 $\mathcal{G}=(\mathcal{V},\mathcal{E})$ 中节点分两大类——蓝色的 **Subtask Node**（任务执行分解步骤，如 `Explore_site`、`Navigate_visa_section`）与技能节点 **Skill Node**（细分为绿色的正面策略 `Positive Strategy` 如 `Search_local_sponsors`，和红色的负面教训 `Error Pattern`）；每完成一个任务 $d_q$，就写入一条 $n$-元超边 $e_{\text{new}}=(\mathcal{P}_0 \cup S_i^{\text{new}}, d_q, \ell_{e_i})$，同时绑上这趟轨迹提炼出的自然语言 `Lesson` $\ell_e$。新提取技能若与已有技能语义相似度 $\ge \delta_{\text{dedup}}$ 则即时合并去重，否则新建节点。
- `[2]` **从子任务到轨迹的双路径超边检索（From Subtasks to Trajectories: Hyperedge Retrieval）**：面对新查询 $d_q$，首先调用 `LLM-Decompose` 把复杂任务拆解为子任务列表 $\mathcal{P}_0$；随即并行激发两条检索路径：
  1. **Subtask Path**：用子任务嵌入 $\boldsymbol{\phi}(\mathcal{P}_0)$ 匹配库中 top-$k_u$ 个相似子任务节点 $R_u$，凡是包含这些子任务的超边悉数召回为 $\mathcal{E}_{\text{sub}} = \{e \in \mathcal{E} \mid V_e \cap R_u \ne \varnothing\}$（**结构细节可复用性**）；
  2. **Trajectory Path**：用整条任务查询向量 $\boldsymbol{\phi}(d_q)$ 直接比对历史超边表征 $\mathbf{h}_e$ 取 top-$k_e$ 条超边 $\mathcal{E}_{\text{traj}}$（**全局意图一致性**）。
  两者并集融合得候选超边集合 $\mathcal{E}^* = \mathcal{E}_{\text{sub}} \cup \mathcal{E}_{\text{traj}}$。
- `[3]` **从轨迹到技能的共现排序（From Trajectories to Skills: Skill Retrieval）**：从命中超边集 $\mathcal{E}^*$ 中汇聚所有关联技能节点，不依赖复杂重排模型，直接统计每项技能在候选超边群里的 **出现频次（共现度）** $\kappa(v) = |\{e \in \mathcal{E}^* \mid v \in V_e\}|$，取排名前 $k_s$ 的技能 $\mathcal{S}_q$ 连同超边 lesson 集 $\mathcal{L}_q$ 一同注入执行提示词。任务结束后按结果回报 $r_i$ 与步数更新所有参与检索元素的效用估计 $\gamma(\cdot)$。
- `[4]` **周期性质量剪枝与结构知情合并（HyperSkill Memory Evolving）**：每积累 $\lceil 0.1 \times N \rceil$ 个任务触发 Algorithm 2：
  1. **Quality-driven Pruning**：所有被评估次数 $\nu(v) \ge N_{\min}$ 且效用 $\gamma(v) < \tau_{\text{prune}}$ 的节点连带受牵连超边一并清除；
  2. **Structure-informed Merging（仅作用于技能节点 $\mathcal{V}_s$）**：构造质量加权超图邻接矩阵 $W_{ij} \leftarrow \min(\gamma(v_i), \gamma(v_j)) \sum_{e \in \mathcal{E}: v_i,v_j \in V_e} |V_e|^{-1}$，经 $L$ 步图传播算出结构嵌入 $\tilde{\mathbf{Z}} \leftarrow \mathbf{S}\mathbf{Z}$，对结构相似度高于 $\delta_{\text{merge}}$ 的技能对（如 `Broad_search + Generic_search`）调用 `LLM-Merge` 熔炼并重绑超边归属。

![HyperSkill Algorithm 1 & 2](./images/alg1-2-pipeline.png)
*Algorithm 1 与 2（论文 p.22）：完整列出逐任务推理-入库流（12 步）与周期维护算法（6 步）。*

### 3. 主实验结果与 Token 性价比

作者在三个极具代表性的开放网页与深研工具推理基准——**xBench**、**GAIA** 与 **WebWalkerQA** 上，分别以 **Qwen3-30B-A3B** 与 **GPT-4o** 为冻结基座模型，与 10 套主流经验记忆系统（`ReasoningBank`, `ExpeL`, `AWM`, `Generative`, `Voyager`, `DILU`, `Cheatsheet`, `MemP`, `MemEvolve`, `PlugMem`）全面对垒。

![HyperSkill Table 1 Boxes](./images/annotated/table1-main-results-boxes.png)
*表 1 红框精讲（基于论文 Table 1 标注；[原始高清原图](./images/table1-main-results.png)）：报告成功率 SR (%)、平均步数 #Steps 与平均工具调用次数 #Calls。*

**表 1 关键读数逐框拆解：**
- `[1]` **Qwen3-30B-A3B 既有方法普遍遭遇负迁移**：在 xBench 上，`No Memory` 为 46.00%，而 Cheatsheet（37.00 ↓9.00）、MemEvolve（39.00 ↓7.00）、PlugMem（42.00 ↓4.00）与 ReasoningBank（43.00 ↓3.00）均出现明显退化；GAIA 上多达 4 个基线反而不如无记忆基线（MemEvolve 28.48 ↓3.64、Cheatsheet 27.88 ↓4.24）。
- `[2]` **Qwen3-30B-A3B 下 HyperSkill 三榜全第一**：xBench **52.00%**（↑6.00，且步数由 4.87 降至 4.52）、GAIA **36.97%**（↑4.85，第二名为 34.55%）、WebWalkerQA **50.59%**（↑11.18，大幅拉开第二名 ExpeL 47.06% 与 Voyager 46.47%）。
- `[3]` **GPT-4o 基线对照**：仅少数方法在个别榜单摸到高分——PlugMem 在 GAIA 达到 41.94%（第二名），Generative 与 MemP 在 WebWalkerQA 分别达到 51.18% 与 50.59%，但在 xBench 上依然有半数基线（如 Voyager 47.00、MemEvolve 47.00、MemP 48.00）不如 `No Memory` 的 54.00%。
- `[4]` **GPT-4o 下 HyperSkill 全面封王**：xBench **62.00%**（↑8.00，同时步数由 6.29 压至 5.27）、GAIA 冲上 **44.24%**（↑11.51，显著甩开第二名 PlugMem 41.94%）、WebWalkerQA **51.18%**（↑4.71 并列第一），平均步数全部低于无记忆基线。

![HyperSkill Fig 3 Token Efficiency](./images/fig3-token-efficiency.png)
*图 3（论文 Figure 3）：GPT-4o 下成功率与单任务平均 Token 消耗（K）的帕累托气泡图（气泡越大代表性能-token 比越高）。HyperSkill 同时稳居最右且中低高度的甜蜜区：xBench 单任务耗费仅 ~68K tokens（PlugMem >120K、Generative >105K），GAIA 仅 ~74K（PlugMem 高达 ~161K），WQA 仅 ~57K（PlugMem ~91K）。*

### 4. 消融实验、无真值自评、超图演化与真实病例分析

![HyperSkill Fig 4 Ablation & Sensitivity](./images/fig4-ablation.png)
*图 4（论文 Figure 4）：**(a) 检索预算 $k$**：三个基准统一在 **$k=2$** 达到峰值（62.0 / 44.2 / 51.2），继续拉大到 $k=6$ 反而掉点（GAIA 掉到 <38%），说明过量陈旧经验会挤占与误导推理窗口；**(b) 维护剪枝阈值参数 $\rho$**：适度维护（**$\rho=0.1$**）远好于彻底不维护（$\rho=0.0$）或过度激进删除（$\rho=0.4$）；**(c) Qwen3-30B-A3B 模块消融**：砍掉超图拓扑（`w/o hypergraph`）xBench 从 52.00 暴跌到 41.00（-11.0 pt）；砍掉 `subtask retrieval` 掉至 43.00（且 GAIA 掉到 32.73）；砍掉 `trajectory retrieval` WebWalkerQA 由 50.59 掉到 43.53。*

![HyperSkill Fig 7 Cumulative SR](./images/fig7-cumulative-sr.png)
![HyperSkill Table 2 Self-Judge](./images/table2-self-judge.png)
*图 7 与表 2（论文 Figure 7 & Table 2）：**图 7** 展示在 Qwen3-30B-A3B 上随 Episode Index 推移的累积成功率曲线，HyperSkill 在中后期形成稳定正差；**表 2** 验证脱离 Ground-Truth 反馈、仅依赖 **Self-Judge** 生成结果奖惩信号并驱动入库维护时的性能保留度——xBench **96.8%**（60.00 / 62.00）、GAIA **87.7%**（38.87 / 44.24）、WebWalkerQA **92.4%**（47.33 / 51.18），依然明显高于所有使用 GT 的基线（或与其持平）。*

![HyperSkill Fig 5 xBench Hypergraph](./images/fig5-xbench-hypergraph.png)
![HyperSkill Fig 9 Memory Growth](./images/fig9-memory-growth.png)
*图 5 与图 9（论文 Figure 5 & 9）：**图 5** 可视化 xBench 真实超图子结构——三条成功超边 `e1-e3`（绿色菱形）与三条失败超边 `e4-e6`（红色方块）共同联结起高频正策略（`Targeted Database Search`、`Cross-Verified Aggregator Use`）与高频踩坑反例（`Source Reliability Blind Spot`、`Ignoring Administrative Hierarchy Nuances`）；**图 9** 统计全周期图规模演化：子任务节点随任务推进线性累积（xBench 约 ~300 个，WebWalkerQA 约 ~500 个），而周期结构合并（Merged 柱状图在 WQA 达 120–210 次）把成功/失败技能节点严格控制在平滑紧凑区间，避免记忆爆炸。*

---

## 局限与开放问题

### 读者批判与启发

1. **实验局限在在线序列式测试集同域积累，缺少离线训练/闭源跨任务测试迁移**：HyperSkill 的评估范式主要是随 Episode 顺序推进并累计记忆（Cumulative SR），尚不同于 [SkillOpt](../%5BNeurIPS%202026%20Spotlight%5D%20SkillOpt%20%28Microsoft-%E4%B8%8A%E4%BA%A4%29%20%E2%9C%85/) 严格切分 `train / selection / locked unseen test` 以及跨模型/跨 harness（Codex / Claude Code）部署验证。在严格 zero-shot / 跨域软件工程基准（如 SkillsBench / SWE 类）上的泛化幅度仍有待考证。
2. **源码尚待公开发布且部分图传播超参依经验设定**：正文脚注预留了代码位置但未贴实际链接，且 Periodic Memory Evolution 中图传播步数 $L$、去重阈值 $\delta_{\text{dedup}}$ 与合并阈值 $\delta_{\text{merge}}$ 主要依赖固定超参配置；当任务流跨度极大或子任务拆分粒度飘忽时，人工 `LLM-Decompose` 稳定性对整条 `Subtask Path` 召回质量影响很大。
3. **「Skill」在本论文中偏宏观战略建议（Strategy / Lesson），而非标准可执行代码/规范包**：与 [Subagents vs Agent Skills](../%5BNeurIPS%202026%5D%20Subagents-vs-Agent-Skills%20%28Microsoft-Cornell%29%20%E2%9C%85/) 中包含多脚本目录资源的工业级 `SKILL.md` 包不同，HyperSkill 节点里保存的是短文本原则和反模式提示，更接近「结构化经验技能库（Experiential Skill Memory）」，因此同时纳入 `Agent/Skills` 与 `Agent/Memory` 双线互指最准确。

---

## 关键结果

| 对比维度 | 关键发现与代表性数字 |
|---|---|
| GPT-4o 主榜成绩 | xBench **62.00%**（+8.00）、GAIA **44.24%**（+11.51）、WebWalkerQA **51.18%**（+4.71） |
| Qwen3-30B-A3B 主榜 | xBench **52.00%**（+6.00）、GAIA **36.97%**（+4.85）、WebWalkerQA **50.59%**（+11.18） |
| 检索预算与消融 | `top-k_s = 2` 最优；`w/o hypergraph` xBench 52.00 → **41.00**（-11.0）；`w/o subtask` GAIA 36.97 → **32.73** |
| Token 经济性（GPT-4o） | GAIA 单任务平均 ~74K tokens（vs PlugMem ~161K），xBench ~68K tokens（vs PlugMem >120K） |
| 无真值 Self-Judge | 保留率达 xBench **96.8%**、GAIA **87.7%**、WebWalkerQA **92.4%** |

---

## BibTeX

```bibtex
@inproceedings{xu2026hyperskill,
  title={HyperSkill: Hypergraph-Structured Skill Memory for Self-Evolving Agents},
  author={Xu, Ruiyao and Yang, Tiankai and Huang, Wei-Chieh},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  note={arXiv:2608.16114},
  year={2026}
}
```
