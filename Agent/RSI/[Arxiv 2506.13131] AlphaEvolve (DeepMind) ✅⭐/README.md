# AlphaEvolve: A coding agent for scientific and algorithmic discovery

| 元信息 | |
|---|---|
| **标题** | AlphaEvolve: A coding agent for scientific and algorithmic discovery |
| **作者** | Alexander Novikov*, Ngân Vũ*, Marvin Eisenberger*, Emilien Dupont*, Po-Sen Huang*, Adam Zsolt Wagner*, Sergey Shirobokov*, Borislav Kozlovskii*, Francisco J. R. Ruiz, Abbas Mehrabian, M. Pawan Kumar, Abigail See, Swarat Chaudhuri, George Holland, Alex Davies, Sebastian Nowozin, Pushmeet Kohli, Matej Balog* |
| **机构** | Google DeepMind |
| **发表** | Google DeepMind 技术白皮书，arXiv 预印本（v1，2025-06-16，cs.AI / cs.LG / cs.NE，44 页；未见正式期刊或会议发表记录） |
| **arXiv** | [arXiv:2506.13131](https://arxiv.org/abs/2506.13131) |
| **代码 / 成果** | 数学发现与验证代码：[Google Colab](https://colab.research.google.com/github/google-deepmind/alphaevolve_results/blob/master/mathematical_results.ipynb)（AlphaEvolve 系统本体未开源） |
| **类型** | 演化型 Coding Agent 系统白皮书（不训练新模型权重，用前沿 LLM 混编 + 异步演化循环 + 自动验证器放大 test-time compute） |
| **Zotero** | 待补录（2026-12-02 阅读时本机 Zotero 本地接口不可达，`Connection reset by peer`） |

> 当前深度：基础收录 + 通读（Ordinary reading，2026-12-02 对照 PDF 全文与全部图表读过一遍）。还没做逐节批读。

## 一句话总结

AlphaEvolve 是一套由**外部程序验证器驱动的演化型 Coding Agent 系统**：它把前沿 LLM（Gemini 2.0 Flash + Pro 混编）当作整文件 `SEARCH/REPLACE` 代码变异算子，配合级联异步评估与兼顾高分和多样性的演化程序库（借鉴 MAP-Elites 与岛屿种群模型），在 **54 个矩阵乘张量分解目标中刷新 14 项 SOTA**（含 56 年来首次打破 Strassen 1969 的 $4\times 4$ 复数矩阵 48 次乘法）、在 **50+ 开放数学构造问题中约 20% 打破 SOTA**，并在 Google 计算栈四层落地（Borg 调度持续回收 **0.7%** 集群算力、Gemini Pallas 核提速 **23%** / 整训减时 **1%**、FlashAttention XLA IR 提速 **32%**、TPU Verilog RTL 简化）。

## 方案是什么，贡献是什么

**方案是「前沿 LLM 混编 + 异步演化控制循环 + 自动化程序评估器」，不改模型权重。** 它直接升级自 DeepMind 自家的 [FunSearch](https://www.nature.com/articles/s41586-023-06924-6)（Romera-Paredes et al., 2023），将 LLM 演化从「单段 Python 小函数」推进到「跨多组件、数百行、任意语言、多指标、长评估周期的完整源码演化」（Table 1, p.2）：

| 维度 | FunSearch (2023) | AlphaEvolve (2025) |
|---|---|---|
| 演化粒度 | 单个函数（10–20 行） | 整文件 / 多组件（数百行，`# EVOLVE-BLOCK` 标记） |
| 编程语言 | 仅 Python | 任意语言（Python/JAX、Verilog、XLA IR 等） |
| 评估规模 | 快速单核评估（≤20 min，1 CPU） | 集群异步并行，支持小时级/百核时评估与级联剪枝 |
| 采样效率 | 需百万级 LLM 采样 | 数千次 LLM 采样即可 |
| 底层模型 | 小代码模型（换大模型无增益） | 前沿 LLM 混编（Gemini 2.0 Flash + Pro），随模型变强而提升 |
| Prompt 上下文 | 极简（仅历史程序） | 富上下文（文献、规则、执行输出、随机模板、元提示词共演化） |
| 优化目标 | 单标量指标 | 多指标联合优化 + 可选 LLM 软反馈 |

**核心贡献**（按正文第 2–4 节归纳）：

1. **通用演化型 Coding Agent 架构（Sec 2）**：把「人定义 What（骨架 + `evaluate()`）」与「Agent 探索 How（采样→diff 变异→级联并行评估→按多样性分格/分岛入库）」解耦，并揭示「**演化搜索算法而非直接演化对象**」是突破复杂数学与算法问题的关键抽象（Sec 2.1, p.5；Sec 3.2, p.12）。
2. **算法与数学发现（Sec 3.1–3.2, Appendix A–B）**：在 54 个矩阵乘张量分解目标上追平 38、超越 14（含 $\langle 4,4,4\rangle$ 复数秩 48，打破 56 年纪录）；在 50+ 开放数学问题上 ~75% 复现 SOTA、~20% 打破 SOTA（含 11D 接吻数 $592 \to 593$、Erdős 最小重叠、有限集和差、分析不等式与几何装填）。
3. **生产级计算栈落地（Sec 3.3）**：跨越集群调度（Borg）、AI 算子核（Gemini JAX/Pallas）、芯片电路（TPU Verilog RTL）和编译器 IR（XLA FlashAttention）四层系统展示实际收益，其中 Borg 调度与 Gemini 算子核均已上线生产。

## 对我们的用处

- **Agent 自进化与 Harness 方向**：`# EVOLVE-BLOCK` 局部可演化边界、`SEARCH/REPLACE` 整文件联动 diff、级联早停评估（先小规模快筛再跑重评测），以及「演化搜索策略/流程而不是单次结果」的思路，可直接迁移到我们的 Agent 技能自进化和自动化实验调优框架。
- **多指标探索技巧**：哪怕任务只有一个最终主指标，在演化库里同时保留互补辅助指标的高分个体，可以增加 Prompt 里的解法结构多样性并反向推高主指标（Sec 2.4, p.8）。
- **论文画图与表格写法**：Figure 2 用模块配色直接映射到 6 行主循环伪代码，兼顾架构与执行逻辑；Table 1 用 8 行极简左右对照交代相对前作的代际跨越，均适合系统类论文借鉴。

## 核心架构与闭环（Figure 2，Sec 2.1–2.6）

![Figure 2 编号红框标注](images/annotated/fig2-architecture-boxes.png)

- **`[1]` 人类只定义「What」（Sec 2.1, p.3–5）**：提供带 `# EVOLVE-BLOCK-START` / `# EVOLVE-BLOCK-END` 注释标记的初始程序骨架（最简常量函数即可启动）、返回标量字典的 `evaluate()` 函数、Prompt 模板配置与 LLM 选型。同一问题支持三种抽象层级：直接演化对象、演化构造函数（适合高对称解）、或**演化定制搜索算法**（甚至把中间解与搜索算法共演化）。
- **`[2]` Prompt sampler（Sec 2.2, p.5–6）**：从程序库采样当前父程序与若干历史高分灵感程序，组装长上下文 Prompt，支持四项增强：① 显式背景上下文（公式、代码片段、PDF 文献）；② 随机模板占位符（配置文件控概率增多样性）；③ 渲染后的历史执行输出与得分；④ **Meta prompt evolution**（用独立数据库让 LLM 共演化提示词本身）。
- **`[3]` LLMs ensemble 与整文件 Diff 变异（Sec 2.3, [Figure 3](images/fig3-example-diff.png), p.5–7）**：混编 **Gemini 2.0 Flash**（低延迟高吞吐，铺开探索面）与 **Gemini 2.0 Pro**（低频高质量，提供关键跃迁）。大文件默认要求输出 `<<<<<<< SEARCH / ======= / >>>>>>> REPLACE` 精准 diff 块（极短代码才允许整块重写），一次性联动改写优化器、初始化、Loss 与超参表。
- **`[4]` Evaluators pool（Sec 2.4, p.7–8）**：执行用户 `evaluate()`，配三套机制：① **级联评估（Evaluation cascade）**先小规模快筛剔除报错/低质程序，再按难度分阶段放行；② **异步集群并行**压低单次百核时评估的墙钟时间；③ **多指标联合打分 + 可选 LLM 软反馈**（如代码简洁度过滤）。
- **`[5]` Program database（Sec 2.5, p.8）**：负责把每轮跑完 `evaluate()` 的新代码存回历史库，并在下一轮挑出父程序送回 `[2]`。这里不能「只留全局最高分」，否则所有变异很快都会长成同一个思路的微调版、卡死在局部最优。为此 AlphaEvolve 借鉴了演化计算里两套经典机制来保住多样性：
  - **MAP-Elites（按特征分格、每格留一个「赛道冠军」）**：不按总分一刀切，而是先按解法的风格/行为特征（例如代码复杂度、运行速度或不同辅助指标等维度）把搜索空间划成一张网格，**每个格子只保留该特征区间里得分最高的那一个程序**。这样即使某种新思路目前总分还不算全局第一，只要它在自己的特征格子里是最强的，就能被留下来继续繁衍，避免被早期高分路线过早淘汰。
  - **岛屿种群模型（island-based population，分岛隔离演化 + 定期跨岛交流）**：把程序库拆成多个彼此隔离的「小岛」（独立子种群），平时只在各自岛内采样和变异，让不同技术路线各长各的、互不同化；每隔一段时间再把表现好的岛里的尖子程序迁移到其他岛（或直接重置长期停滞的落后岛），兼顾「多路线独立试错」和「优胜劣汰」。
  - *注：原文 Sec 2.5 只说明程序库受这两种机制启发，并未公开具体的网格维度切分、岛屿数量与迁移频率。*
- **`[6]` Distributed Controller Loop（Sec 2.6, p.8）**：基于 Python `asyncio` 的异步计算流水线，目标不是压低单个任务延迟，而是最大化固定算力预算内「提出并验证的想法总数」（总吞吐量）。

另见高层分工图 [Figure 1](images/fig1-overview.png) 与监督学习管线 diff 示例 [Figure 3](images/fig3-example-diff.png)。

## 关键结果（Sec 3 & Appendix A–B）

### 1. 矩阵乘法张量分解（Sec 3.1, Table 2 p.9, Table 3 p.34, Fig 4 p.11）

- **机制**：将 $m\times n$ 与 $n\times p$ 矩阵乘等价为 3D 张量的秩-1 分解（秩 = 标量乘法数）。从普通 JAX + Adam 梯度下降脚本起步，多随机种子 + 级联评估，并将结果舍入至整数或半整数保证精确无误差。
- **演化出的算法（Fig 4 & Fig 9a–9c, p.11, 35–37）**：经过 **15 次演化变异**，自动将 Adam 替换为 AdamW、缩小复数初始化尺度、加入梯度与线性退火参数噪声、2000 步周期余弦软裁剪（`soft_clip`）、随机替换值的 `hallucination` 探索项、目标张量加噪、整数/半整数余弦退火离散化损失、大值惩罚，并将超参搜索空间从 2 维扩展到 13 维。
- **全量战绩（Table 3，54 个目标）**：**追平 38 个、超越 14 个、落后 2 个**（$\langle 4,4,9\rangle$ 为 108 vs 104；$\langle 6,6,6\rangle$ 为 156 vs 153）。
- **代表性新纪录**：$\langle 4,4,4\rangle$ 找到**秩 48** 复数乘法算法，56 年来首次在特征 0 域打破 Strassen（1969，秩 49；AlphaTensor 2022 的秩 47 仅限二元域 $\mathbb{F}_2$）。其他显著改进：$\langle 3,4,7\rangle$（66→63，复数）、$\langle 4,4,8\rangle$（98→96，复数）、$\langle 4,5,6\rangle$（93→90，附录注明同期工作 [49] 亦独立发现）。

### 2. 50+ 开放数学构造问题（Sec 3.2, [Figure 5](images/fig5-math-constructions.png) p.12, Appendix B p.38–44）

- **覆盖与胜率**：横跨分析、组合、数论、几何 5+ 分支（多由 Terence Tao、Javier Gomez Serrano 提议并协助建模），**约 75% 复现已知最佳，约 20% 打破 SOTA**。
- **核心技法（p.12）**：**迭代式搜索启发式演化**——每代给搜索启发式固定时间预算（如 1000 秒）并输入上一代最佳构造，演化出「早期大步跳出随机态 + 后期近优精调」的多阶段自适应搜索序列。

| 类别 | 问题 | 原 SOTA | AlphaEvolve | 备注与出处 |
|---|---|---|---|---|
| 几何 | 11 维接吻数下界 | 592 | **593** | 借 Lemma 1 转为整数坐标点约束（Sec B.11, p.42–43） |
| 组合 | Erdős 最小重叠问题上界 $C_5$ | 0.380927 | **0.380924** | 阶梯函数构造（Sec B.5, Fig 10, p.40） |
| 数论 / 组合 | 有限集和差下界 $C_6$ | 1.14465 | **1.1584** | 构造出大小 54,265 的整数集 $U_2$（Sec B.6, p.40–41） |
| 分析 | 自相关不等式 $C_1 / C_2 / C_3$ | $\le 1.5098$ / $\ge 0.88922$ / $\le 1.45810$ | **$\le 1.5053$ / $\ge 0.8962$ / $\le 1.4557$** | 分别用 600 / 50 / 400 等距区间阶梯函数（Sec B.1–B.3, p.38） |
| 分析 | 傅里叶不确定性不等式上界 $C_4$ | 0.3523（[33]）/ 0.3284（[18]） | **0.3521** → **0.3216** | 发稿后引入 Henry Cohn [18] 方案进一步优化至 0.3216（Sec B.4, p.39） |
| 几何装填 | 11 / 12 单位正六边形装入大正六边形外边长 | 3.943 / 4.0 | **3.931 / 3.942** | 另打破最大最小距离比、Heilbronn 与多圆装填多项纪录（Sec B.7–B.13, p.41–44） |

### 3. Google 计算栈四层落地（Sec 3.3, p.13–17）

| 栈层 | 优化对象 | 实测收益 | 状态与关键限定 |
|---|---|---|---|
| **集群调度**（Sec 3.3.1, [Figure 6](images/fig6-borg-heuristic.png)） | Borg 在线作业调度（2D CPU/内存向量装箱评分函数，只排合法候选机，构造上保正确） | 持续回收全集群平均 **0.7%** 搁浅算力 | **已全量上线生产**；早期版 AlphaEvolve 跑出的 7 行极简公式 `-(c+m+m/c+c/m)`，相对 DRL 胜在可解释、可调试、可预测 |
| **AI 算子核**（Sec 3.3.2, Fig 7） | Gemini 训练用 JAX/Pallas 矩阵乘核 tiling 启发式（真实 TPU 测时，历史 shape 对半划训练/验证集） | 相对专家手工启发式平均核提速 **23%** → Gemini 总训练减时 **1%** | **已上线生产**（Gemini 借 AlphaEvolve 优化自身训练）；工程调优周期从数月缩至数天 |
| **硬件电路**（Sec 3.3.3） | TPU 矩阵乘单元关键算术电路 Verilog RTL（减面积功耗 + 硬件等价验证） | 删去冗余比特位，通过 TPU 工程师验证 | **已集成至下一代 TPU**；但原文明确注明**下游综合工具也独立捕获了该优化**，价值在于优化前移至 RTL 源码 |
| **编译器 IR**（Sec 3.3.4） | GPU 大规模推理 Transformer 的 XLA IR（FlashAttention 核 + 前后处理） | FlashAttention 核提速 **32%**，前后处理提速 **15%** | 演化期随机输入验数值、终稿人工严格证明全输入等价；针对单一高价值推理配置，未声明合入通用主干 |

## 消融实验（Sec 4, Figure 8, p.18）

![Figure 8 消融实验曲线](images/fig8-ablations.png)

纵轴均为**负数**（越高越好），阴影为 3 个独立随机种子间的目标内标准差均值：

- **演化闭环贡献最大**：去掉演化（`No evolution`，反复将初始程序送给 LLM 采样）后，矩阵乘任务在 100% 预算时从约 `-2.05` 跌至约 `-6.35`，接吻数从约 `-3.8` 跌至约 `-24.6`。
- **其余组件均有温和正贡献（误差带存在重叠）**：矩阵乘 100% 预算时，`Full method`（~`-2.05`）> `No meta prompt evolution`（~`-2.50`）> `Small base LLM only`（~`-2.85`）> `No context in the prompt`（~`-2.95`）> `No full-file evolution`（~`-3.15`）；接吻数上去掉 Prompt 上下文（~`-30.6`）均值甚至低于去掉演化。

## 作者写明的局限（Sec 6, p.21）

- **自动验证器硬边界**：只适用于可设计自动化评估函数 $h$ 的问题；需要人工或湿实验验证的自然科学领域超出当前范围。
- **LLM 软评分尚未专门优化**：虽然框架支持用 LLM 评价难以代码化的属性，但本文并未针对该场景做重点优化，未来可与 AI Co-Scientist 等自然语言假设系统衔接。
- **自我改进闭环仍以月计**：当前对底层基础设施和基座模型训练的提速幅度温和，反馈周期仍以月为单位。

## 读的时候要留意的地方（阅读分析，不是原文说法）

- **最常被强调的几个工程卖点其实没有消融**：Figure 8 **未消融**级联评估、多指标 vs 单指标、LLM 软反馈，也**未在等算力预算下对比纯 Gemini 2.0 Pro 与 Flash+Pro 混编**（仅测了 `Small base LLM only`）。
- **系统实现与算力账单完全黑盒**：横轴仅归一化为 `Fraction of compute budget`，纵轴 `Target metric (aggregated)` 未给公式；全文未披露 TPU/GPU 小时数、API 费用、MAP-Elites 行为维度切分和岛屿迁移超参，外部无法等预算复现。
- **四项工程落地的含金量有分层**：Borg 调度由早期版本跑出且结果是 4 项单函数（并非多模块整文件演化）；TPU Verilog 优化原文坦言被下游综合工具独立捕获；FlashAttention 32% 是针对单一推理配置的 IR 特化优化。真正体现生产硬收益的是 Borg 全集群 0.7% 与 Gemini Pallas 核 23% / 整训 1%。
- **人类专家建模的隐性权重很高**：数学突破依赖 Terence Tao、Javier Gomez Serrano 的问题提议与形式化建议；不确定性不等式 $0.3521 \to 0.3216$ 是发稿后人工引入 Henry Cohn [18] 方法再跑出来的；部分矩阵乘目标也依赖人类在初始程序里注入随机化/演化思路（p.10）。

## 与 Agent 主线的关系

- **定位**：位于 `Agent/RSI/` 演化谱系中段，上承单函数程序搜索奠基作 [FunSearch](../%5BNature%202024%5D%20FunSearch%20%28DeepMind%29%20%E2%AD%90/)（Nature 2024），下启面向有限 Token 预算的高样本效率开源演化框架 [ShinkaEvolve](../%5BICLR%202026%5D%20ShinkaEvolve%20%28Sakana%20AI%29%20%E2%9C%85%E2%AD%90/)（ICLR 2026）；并与代码级自我改写 [DGM](../%5BArxiv%202505.22954%5D%20DGM%20%28Sakana%20AI%29%20%E2%AD%90/)、轨迹反思型 Prompt/Skill 演化 [GEPA](../%5BICLR%202026%20Oral%5D%20GEPA%20%28Berkeley-Stanford-MIT%29%20%E2%AD%90/)（ICLR 2026 Oral）以及治 Harness 自进化过拟合的正则化框架 [RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/) 共同构成「程序/技能自进化」路线图（见 [Agent/RSI/README.md](../README.md)）。
- **与其他 Agent 子方向的联系**：
  - 在 `Memory` 子方向里，[MemSkill](../../Memory/%5BArxiv%202602.02474%5D%20MemSkill%20%28NTU%29%20%E2%9C%85/)（arXiv 2602.02474）直接将 AlphaEvolve 与 ADAS 归为「自动发现与演化改进 Agent 设计」代表工作；[MemEvolve](../../Memory/%5BArxiv%202512.18746%5D%20MemEvolve%20%28OPPO-NUS%29%20%E2%9C%85%E2%AD%90/)（arXiv 2512.18746）把类似演化思路迁移到 Agent 记忆架构搜索。
  - 与 `Harness` 子方向的 [Letting Models Manage Their Own Context](../../Harness/%5BArxiv%202611.34147%20TR%5D%20Letting%20Models%20Manage%20Their%20Own%20Context%20%28NVIDIA%29%20%E2%9C%85%E2%AD%90/)（arXiv 2611.34147）形成互补：前者关注**单条轨迹内**模型与框架的上下文分工，AlphaEvolve 关注**跨多代轨迹**如何靠外部演化 Harness 与验证器持续放大 test-time compute。

## 2026 官方演进与二代谱系导航

1. **DeepMind 一周年进展报告（2026-05-07）**：见官方博客 [AlphaEvolve: How our Gemini-powered coding agent is scaling impact across fields](https://deepmind.google/blog/alphaevolve-impact/)。过去一年落地与科研进展包括：
   - **科研与基础算力**：在 Google **Willow** 量子处理器分子模拟中给出纠错/模拟错误率降 **`10×`** 的量子电路；**Spanner** LSM-tree compaction 启发式将写放大降低 **`20%`**；新编译器优化策略降低软件存储占用近 **`9%`**；常规化用于设计下一代 **TPU**（提出反直觉高效电路并**直接流片集成进下一代 TPU 硅片**），并支撑了两天内超越 SOTA 的缓存替换策略发现（即 ArchAgent 系列）。
   - **科学与社会系统**：**DeepConsensus** 测序纠错实现变异检测错误降 **`30%`**；**AC OPF** 电网最优潮流问题中 GNN 求得可行解比例从 **`14%` 升至 `>88%`**；**Earth AI** 跨 20 类自然灾害风险预测总准确率提升 **`+5%`**。
   - **商业伙伴落地**：**Schrödinger** 机器学习力场（MLFF）训练与推理均提速约 **`4×`**；**FM Logistic** 仓库路由效率提升 **`+10.4%`**（年省逾 15,000 km 行走里程）；**WPP** 模型组件预测准确率提升 **`+10%`**（同期还披露了 Klarna 训练提速翻倍及 Substrate 计算光刻多倍提速等案例）。
2. **Google Cloud GA 与开源客户端 SDK（2026-07-09 / 页面显示 July 10 UTC+8）**：
   - 官方发布博客 [AlphaEvolve is available for everyone](https://cloud.google.com/blog/products/ai-machine-learning/alphaevolve-is-available-for-everyone) 宣布 AlphaEvolve 在 Google Cloud **Gemini Enterprise** 正式全面开放（GA），按 `Define → Measure → Optimize → Apply` 四步接入生产（早期客户亦包括 BASF、Coolblue、Infineon、JetBrains、Kinaxis、Kuro Games 与 ORNL Frontier 超算）。
   - 官方开源客户端 SDK 仓库 [Google-Cloud-AI/alphaevolve-on-googlecloud](https://github.com/Google-Cloud-AI/alphaevolve-on-googlecloud)（Apache-2.0，Python 3.9+）采用**「云端托管生成 + 客户端自控评估」解耦架构**：云端（`discoveryengine.googleapis.com`）托管 `Prompt sampler`、`LLM ensemble`（如 `gemini-3.5-flash` 与 `gemini-3.1-pro-preview` 按权重混编）与 `Program database`；客户端通过 `src/alpha_evolve/`（`AlphaEvolveClient`、`AlphaEvolveExperiment`、`run_controller_loop()`）在本地 `exec()`、Cloud Run（Rust/C++ 编译评测）或 GKE + Ray GPU 集群上运行用户自定义确定性 `evaluator`，并将评分与结构化 `insights` 回传云端数据库，另附 6 个面向编码助手（如 Antigravity）的 AlphaEvolve Skills。
3. **原班核心作者 2026 后续论文**：
   - [ArchAgent v2](../%5BArxiv%202608.09874%5D%20ArchAgent-v2%20%28DeepMind-Berkeley%29%20%E2%9C%85%E2%AD%90/)（`arXiv:2608.09874`，2026-08-10；Abraham Gonzalez、Raghav Gupta、Akanksha Jain 与 Alexander Novikov、Po-Sen Huang、Matej Balog、Marvin Eisenberger、Sergey Shirobokov、Ngân Vũ 等）：针对受严格 32/128/256 KB 存储限制与慢速 ChampSim 仿真的 DPC4 三级数据预取器，引入编译前存储反馈环与级联分治演化，整体 IPC 提速 `3.8%` 击败人工冠军 `BertiGO`（前置单级缓存替换工作为 [ArchAgent v1](https://arxiv.org/abs/2602.22425)，`arXiv:2602.22425`）。
   - [Improving the matrix multiplication exponent with modern optimization and AlphaEvolve](https://arxiv.org/abs/2608.16884)（`arXiv:2608.16884`，2026-08-17；Emilien Dupont、Marvin Eisenberger、Borislav Kozlovskii、Abbas Mehrabian、Francisco J. R. Ruiz、Abigail See、Renfei Zhou、Josh Alman、Virginia Vassilevska Williams、Matej Balog）：用 JAX 重构激光法（combination loss analysis）非凸优化问题并借 AlphaEvolve 精炼优化算法，将矩阵乘法指数上界从 $\omega < 2.371339$ 刷新至 **$\omega < 2.371177$**。
   - [Mathematical discovery and exploration can be done at scale](https://doi.org/10.1073/pnas.2536158123)（*PNAS* 2026, Vol. 123, No. 40, `e2536158123`，2026-09-30；预印本 [arXiv:2511.02864](https://arxiv.org/abs/2511.02864)；Bogdan Georgiev、Javier Gómez-Serrano、Terence Tao、Adam Zsolt Wagner）：在 67 个跨分析、组合、几何、数论的开放数学问题上系统评测 AlphaEvolve，并展示其与 Deep Think / AlphaProof 的自动化证明联动（注：该 67 题与 Deep Think / AlphaProof 联动篇在后续文献如 `TTT-Discover` 表 2/3 中常被称为 `AlphaEvolve V2`）。
4. **同库“二代 / 范式接力”条目**：
   - [TTT-Discover](../%5BArxiv%202601.16175%5D%20TTT-Discover%20%28Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/)（`arXiv:2601.16175`）：在测试时用自适应熵效用目标 $J_\beta$ 与 `max`-`PUCT` 状态复用对单题做 LoRA RL 在线更新，用开源权重突破多项科学/代码优化纪录。
   - [Google-ERA](../%5BNature%202026%5D%20Google-ERA%20%28DeepMind-Harvard-MIT%29%20%E2%9C%85%E2%AD%90/)（*Nature* 2026）：Google 演化/自进化范式接力条目。
   - [ShinkaEvolve](../%5BICLR%202026%5D%20ShinkaEvolve%20%28Sakana%20AI%29%20%E2%9C%85%E2%AD%90/)（ICLR 2026，`arXiv:2509.19349`）：以新颖度拒绝采样、岛屿交叉与多模型 Bandit 调度提升程序演化的样本效率。

## BibTeX

来自 arXiv 官方导出（2026-12-02 核对）：

```bibtex
@misc{novikov2025alphaevolvecodingagentscientific,
      title={AlphaEvolve: A coding agent for scientific and algorithmic discovery},
      author={Alexander Novikov and Ngân Vũ and Marvin Eisenberger and Emilien Dupont and Po-Sen Huang and Adam Zsolt Wagner and Sergey Shirobokov and Borislav Kozlovskii and Francisco J. R. Ruiz and Abbas Mehrabian and M. Pawan Kumar and Abigail See and Swarat Chaudhuri and George Holland and Alex Davies and Sebastian Nowozin and Pushmeet Kohli and Matej Balog},
      year={2025},
      eprint={2506.13131},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2506.13131},
}
```
