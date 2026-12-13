# Capable language models can outgrow the benefits of collaboration

| 元信息 | |
|---|---|
| **标题** | 期刊版：*Capable language models can outgrow the benefits of collaboration*；arXiv 预印本：*Towards a Science of Scaling Agent Systems* |
| **作者** | Yubin Kim, Ken Gu, Chanwoo Park, Chunjong Park, Samuel Schmidgall, A. Ali Heydari, Yao Yan, Zhihan Zhang, Yuchen Zhuang, Yun Liu, Mark Malhotra, Paul Pu Liang, Hae Won Park, Yuzhe Yang, Xuhai Xu, Yilun Du, Shwetak Patel, Tim Althoff, Daniel McDuff, Xin Liu |
| **机构** | Google Research、Google DeepMind、MIT |
| **发表** | *Nature Machine Intelligence* Vol. 8, Issue 7, pp. 1157–1172（2025-12-20 投稿，2026-06-04 接收，2026-07-24 在线发表；Crossref 核对） |
| **arXiv / DOI** | [doi:10.1038/s42256-026-01268-y](https://doi.org/10.1038/s42256-026-01268-y) · [arXiv:2512.08296](https://arxiv.org/abs/2512.08296)（v1 2025-12-09，v2 2025-12-17，v3 2026-04-08） |
| **代码 / 数据** | [ybkim95/agent-scaling](https://github.com/ybkim95/agent-scaling)（论文引用 release v2.1.3，Zenodo [10.5281/zenodo.20388843](https://doi.org/10.5281/zenodo.20388843)；之后 v2.2.x 补了分析脚本）；期刊另附 Source Data（Fig. 1–2 的 260 行配置表、Fig. 3、Extended Data Fig. 2） |
| **本次读的版本** | 期刊正文 PDF 20 页（含 Extended Data）+ Supplementary Information PDF 20 页 + Source Data CSV；对照 arXiv v2（38 页）与 v3（44 页） |
| **类型** | 受控实证研究（SAS 对比 4 种 MAS 拓扑）+ 回归式架构选择模型 |
| **阅读与图表** | [期刊版](https://www.nature.com/articles/s42256-026-01268-y)采用 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)。下文按原始图号、页码和面板定位。复算图由读者依据公开数据独立绘制 |

> **当前深度**　全文精读。核对期刊正文、Extended Data、补充材料 A–G 与表 S1–S11，对照两版预印本、Source Data 和仓库脚本。下文的编号表示读图顺序，复算只使用公开的汇总表和决策记录，未重跑模型。

---

## 版本说明：期刊版和预印本不能混着引

| 版本 | 基准 / 配置数 | 预测模型 | 关键口径 |
|---|---|---|---|
| arXiv v1/v2（2025-12） | 4 个基准（BrowseComp-Plus、Finance-Agent、PlanCraft、WorkBench），180 配置 | $R^2_{CV}=0.524$；能力饱和项 $\hat\beta=-0.404$, $p<0.001$；声称「可预测未见任务域」 | 87% held-out 选优；GPT-5.2 外推 MAE=0.071 |
| arXiv v3（2026-04） | 6 个基准，260 配置（SWE-bench Verified / Terminal-Bench 写在附录） | $R^2_{CV}=0.373$（ACI 0.413）；LODO $R^2=-2.09$ | 87% 不变；新增 94% 符号匹配；协调开销仍写成「1.6–6.2× token budgets」 |
| *NMI* 期刊版（2026-07） | 6 个基准，260 配置，SWE/TB 进正文 | 同 v3，并把能力饱和改称「选择规则，不是缩放律」 | 协调开销改写成「推理轮次，不是 token 预算上限」 |

**表号对照**（本文一律用期刊号）：期刊 Table 1 = v3 Table 2（架构复杂度）；期刊 Table 2 = v3 Table 4（回归系数）；期刊 Table 3 = v3 Table 1（基准）；Extended Data Table 1/2 = v3 Table 3/5；Extended Data Fig. 1/2 = v3 Fig. 3/4；期刊 Fig. 3 = v3 Fig. 5；Supplementary Table S7 = v3 Table 12，S11 = v3 Table 16，Figure S1 = v3 Fig. 6。

---

## 一句话总结

在固定任务提示、工具接口和每系统推理 token 上限（均值约 4,800 tokens/trial）的前提下，作者让 3 家 9 个模型分别跑 SAS 与 Independent / Decentralized / Centralized / Hybrid 四种 MAS，共 260 个配置、6 个基准。结论是 MAS 收益高度依赖任务结构：相对 SAS 从 Finance-Agent 的 **+80.8%** 到 PlanCraft 的 **−70.0%**，六基准 24 个「基准×架构」相对变化的均值是 **0.0%**。唯一同时通过聚类稳健推断和 Holm 校正的预测量是**单智能体基线 $P_{SA}$**；「约 45% 能力饱和阈值」是从一个未通过聚类稳健检验的交互项推出的经验选择规则。

## 核心贡献（作者主张）

1. **受控 SAS–MAS 对比模板**（p.1158–1159；Methods p.1168–1170）：统一提示、工具与每系统计算上限，只变协调结构和模型能力，并把 MAS 实际多花的协调轮次单独计量。
2. **单智能体基线是最稳健的决定因素**（p.1159、p.1166–1167）：$P_{SA}$ 主效应 robust $p=0.004$、Holm $p=0.018$；45% 阈值作为选择规则，在 16 个 SWE-bench Verified / Terminal-Bench 配置上符号匹配 94%。
3. **架构选择预测模型**（Eq. 1，Table 2）：20 参数线性回归，$R^2_{CV}=0.373$（ACI 0.413），within-domain 选优 87%。
4. **架构级失败模式分类**（p.1165–1166）：trace 级误差放大从 Independent 17.2× 到 Centralized 4.4×；$A_e\times P_{SA}$ 交互 robust $p=0.030$。
5. **只算描述性的三个方向性规律**：工具–协调权衡、能力线性效应、基线×团队规模交互，在 $G=6$ 聚类稳健推断下都不显著。

---

## 关键数字逐条核对

| 原文数字 | 出处 | 实际含义 | 复算与限制 |
|---|---|---|---|
| **87% 选对最佳架构** | p.1157、p.1164、p.1167 | 论文给出配置级五折验证，未附足以逐折还原 87% 的分母与选优清单。按配置留出时，同组其他架构可能仍在训练折内 | 后续开源代码改为整组留出。已知单代理分数的 Eq. 1 在 52 次中命中 23 次，见下图。不能混用两种验证结果 |
| **约 45% 能力饱和阈值** | p.1164 | 决策边界 $P^*_{SA}=-\hat\beta_4/\hat\beta_{17}=0.040/0.236=0.170$（标准化单位），作者称反标准化后约 0.45 | $\hat\beta_4$ 本身 CI 为 −0.074 到 0.155（$p=0.487$），比值的不确定性原文没报；对应交互 robust $p=0.105$、Holm $p=0.084$。用 Source Data 的 $P_{SA}$ 均值 0.446、标准差 0.193 反算约 0.48，原文没给反标准化细节。边界只对 $\log(1+n_a)$ 求导，没算 SAS→MAS 时 $O\%$、$c$、$R$、$E_c$、$A_e$ 一起变 |
| **94% 符号匹配** | p.1157、p.1167 | 16 个 SWE/TB（模型×基准）里，$P_{SA}\ge0.45$ 预测「四种 MAS 里最好的 − SAS」为负，否则为非负 | 复算 15/16；改成严格 $>0.45$ 是 14/16（TB 上 Gemini-2.5 Pro 恰好 0.45），改用四种 MAS 均值是 13/16。阈值来自包含这 16 个配置的 260 行回归，不是留出验证。同一规则在原 4 个基准上只有 24/36：WorkBench 2/9，Finance-Agent 3 个高于 45% 的模型 MAS 仍 +18 到 +24 pp |
| **误差放大 17.2× / 4.4×** | p.1159、p.1163、p.1166；Extended Data Table 2 | trace 级 $A_e^{trace}$；官方脚本注明是 MAS 与 SAS 的**协调开销 token 之比**（协调消息、失败工具重试、重规划轮），按架构硬编码，所有基准共用 | 不是「错误数多 17 倍」。任务级 $A_e^{task}=E_{MAS}/E_{SAS}$ 按 Source Data 复算：Independent 1.13，Centralized 1.02，Decentralized 0.99，Hybrid 1.00。回归里 $\log(1+A_e)$ 主效应 $p=0.658$ |
| **协调税 58%–515%** | p.1164、Extended Data Table 2 | 推理轮次开销 $O=(T_{MAS}-T_{SAS})/T_{SAS}$：轮次 7.2 / 11.4 / 26.1 / 27.7 / 44.3 | 由表中轮次可复算；这组轮次来自 180 配置的「全成本跟踪子集」 |
| **+80.8% / −70.0% / 0.0%** | p.1159–1160 | 相对变化 = 架构均值 / SAS 均值 − 1，按基准算 | Source Data 复算一致（Finance Centralized +80.9%，PlanCraft Independent −70.0%）。换成逐配置相对变化再平均是 +25.1%，聚合方式决定「平均没收益」这个结论 |
| **BrowseComp-Plus 异构 −12.6 pp** | p.1167；Table S7；Extended Data Fig. 2 | **7 个 Centralized 异构配置**相对「较强模型的同构 Centralized」的准确率差均值，单位是百分点 | 见第 7 节逐行复算；不是 13 个配置的均值（13 个合起来是 −5.8 pp），比较对象是同构 MAS 不是 SAS |

## 从公开记录重算的两组比较

![独立复算。按基准历史均值选择命中 27/52，已知单代理表现的方程命中 23/52。异构的集中式均值为负，去中心化均值为正。](images/scaling-checks.svg)

**A 先看选优**。按[官方决策表](https://github.com/ybkim95/agent-scaling/blob/8673d6a8d5a764a07b08e4283492380d80257223/data/architecture_selection_decisions.csv)逐列相加。每次拿掉一个基准与模型组合下的五行。11 组有并列最优，命中任一即算成功。Gap 是与该组最佳成绩差多少，按组等权，以百分点计。基准历史均值独中 13 组，已知单代理成绩的方程独中 9 组，14 组都中、16 组都未中。差四组不足以单独证明普遍优越。

**B 再看混合模型**。圆点是补充表 S7 每个配置相对同一行较强同构参照的准确率变化，菱形是等权均值。为避免相邻的点重叠，个别点仅沿纵向错开。两行分别有 7 个和 6 个配置，分组依据是协调架构。这里没有跨任务独立重复。

[A 面板的脚本](https://github.com/ybkim95/agent-scaling/blob/8673d6a8d5a764a07b08e4283492380d80257223/scripts/architecture_selection_eval.py)有多种可用信息设置。图中 Eq. 1 all predicted 对应 `eq1_all_predicted`，表示连单代理的候选成绩也使用预测值，不能理解为模型的所有协变量都是事前未知。ACI 版本的 31/52 仅是另一个分析中的预期数值，未在这里复跑，未计入图。B 的 13 个输入数见第 7 节。

---

## 对我们的用处

- **评测多智能体编排时，SAS 与「1 个 agent 的 MAS 外壳」都要当基线**：Fig. 3 里 $n_a=1$ 的 MAS 比 SAS 低 8–12 pp。只比 SAS 会把外壳、提示、预算切分的成本算进「协调」。
- **按任务结构而不是按「任务难度」选拓扑**：可并行分解的任务（Finance-Agent）多数架构都涨，强串行依赖（PlanCraft）所有架构都跌，复杂度分 D 相近（0.41 / 0.42）也会反号。路由器的输入特征应包含可分解性和状态依赖，单一难度分不够。
- **「45%」只能当某一基准族内的弱先验**，不能当跨任务的硬门槛；要用就先在自己的任务上复测分界，并按 (基准, 模型) 整组留出评估选择准确率。
- **开销要报实际花费，不能只报「预算上限相同」**：本文上限一致，但实际轮次 1.6–6.2×、每千 token 成功数差 1.6–5.0×，Extended Data Fig. 1 每实验美元成本也明显不同。
- **异构混搭不会自动变好**：同家族强弱混搭在 Centralized 下多数低于强模型同构，Decentralized 的小幅收益主要来自强模型本身；有价值的方向是带能力感知和失败升级的派发，而不是随意混配。
- **回归式「缩放律」先看嵌套模型表**：Extended Data Table 1 中只用 Intelligence + Tools + Agents 已有 $R^2_{CV}=0.36$，加入全部协调指标和交互项只到 0.373。

---

## 图表与附录清点

[期刊正文、Extended Data 与补充材料](https://www.nature.com/articles/s42256-026-01268-y) · [预印本 v3](https://arxiv.org/abs/2512.08296v3) · [六基准 260 个配置](https://github.com/ybkim95/agent-scaling/blob/8673d6a8d5a764a07b08e4283492380d80257223/data/Source_Data_Fig1_Fig2.csv)

| 编号（期刊） | 页码 | 内容 | 本文处理 |
|---|---|---|---|
| Fig. 1 | p.1160（PDF p.4） | 三家族模型能力 vs 六基准平均表现 | 按面板解读 |
| Fig. 2 | p.1161（PDF p.5） | 六基准五架构箱线图 | 按面板解读 |
| Table 1 | p.1162（PDF p.6） | 五种架构复杂度（方法参考） | 按行解读 |
| Eq. (1) | p.1162（PDF p.6） | 20 参数预测方程 | 分项解读 |
| Table 2 | p.1163（PDF p.7） | 回归系数（naive $P$） | 按行解读 |
| Fig. 3 | p.1165（PDF p.9） | BrowseComp-Plus 上 agent 数 1–9 的扫描 | 按面板解读 |
| Table 3 | p.1166（PDF p.10） | 六个基准 | 逐项解读 |
| Extended Data Table 1 | PDF p.17 | 嵌套模型对比 | 按行解读 |
| Extended Data Table 2 | PDF p.18 | 架构级协调指标 | 按行解读 |
| Extended Data Fig. 1 | PDF p.19 | 成本–性能（4 基准） | 逐项解读 |
| Extended Data Fig. 2 | PDF p.20 | 异构混搭（BrowseComp-Plus） | 按面板解读 |
| SI Table S1 | SI PDF p.4 | Intelligence Index 构成 | 文字引用（模型指数 42–75） |
| SI Table S2–S5 | SI PDF p.4–6 | 前沿模型外推 | 对读 S2、S3–S4 |
| SI Table S6 | SI PDF p.7 | 领域复杂度 D | 逐项解读 |
| SI Table S7–S8 | SI PDF p.12 | 异构配置、能力指标替换 | 按行解读 |
| SI Table S9–S10 | SI PDF p.13 | 聚类稳健、Holm 校正 | 逐项解读 |
| SI Table S11 | SI PDF p.14 | SWE/TB 自助法 CI | 按行解读 |
| SI Figure S1 | SI PDF p.11 | 分基准能力曲线 | 未提取（结论已在 Fig. 2 与 Source Data 覆盖） |
| SI §C / §D / §E.2 / §E.5 | SI PDF p.6–10 | 复杂度打分、数据集、迭代上限、信息增益公式 | 正文第 2、6 节引用 |

---

## 1. 问题与总览（Introduction + Fig. 1）

作者的出发点是：现有 MAS 评测常用不同提示、工具和预算比较架构，又多在 GSM8K、HumanEval 这类静态基准上做，结论不能迁移到需要多轮环境交互的 agentic 任务（p.1158）。他们按 ABC（Agentic Benchmark Checklist）扩展出 agentic 任务的三条件：与外部环境持续多步交互、部分可观测下迭代收集信息、根据反馈调整策略。

*Fig. 1（期刊 p.1160）：三栏分别是 OpenAI / Google / Anthropic 家族，横轴 Intelligence Index，纵轴六基准平均表现；虚线圆点是 SAS，其余四种标记是 MAS。每格样本：BrowseComp-Plus、PlanCraft、WorkBench 各 100 题，Finance-Agent 50 题，SWE/TB 各 20 题。*

- **`[1]` GPT-5（指数 71）**：最好的 MAS（Decentralized 约 61%）比 SAS（约 54%）高 **+12.3%**。
- **`[2]` Gemini-2.5 Pro（65）**：SAS 约 54%，最好的 MAS（Hybrid）低 **−4.6%**。
- **`[3]` Claude Sonnet 4.5（55）**：SAS 约 56.5%，最好的 MAS 低 **−7.2%**；Anthropic 三个模型的 SAS 都高于全部 MAS。
- 图只给出强模型端的差值；弱模型端（GPT-5 nano、Gemini-2.0 Flash）多种 MAS 明显高于 SAS，这是后文「基线越低越有空间」的直观来源。三个家族的方向不同（OpenAI 正、另两家负），六基准平均把领域差异压在一起，单看此图不能得出统一的缩放方向。

---

## 2. 系统定义、五种架构与实验设置（Methods p.1168–1170，Table 1，Table 3）

**形式化**：agent 系统 $\mathcal S=(A,E,C,\Omega)$，即 agent 集合、共享环境、通信拓扑、编排策略；每个 agent $S_i=(\Phi_i,\mathcal A_i,M_i,\pi_i)$，历史按 $h_{i,t+1}=h_{i,t}\oplus(\alpha_{i,t},o_{i,t})$ 追加并在超过上下文上限时截断。四种拓扑：Independent 只连汇总器；Centralized 是双向星形；Decentralized 全连接；Hybrid 是星形加有限 peer 边。作者把它们设计成两个维度的结构消融：有无编排者 × 有无 peer 通信。

*Table 1（期刊 p.1162）：五种架构的交互方式、LLM 调用量、串行深度、协调开销、并行度、记忆复杂度与共识机制。*

- **`[1]` 调用量与开销**：SAS 是 $O(k)$；Independent $O(nk)+O(1)$；Decentralized $O(dnk)+O(1)$；Centralized $O(rnk)+O(r)$；Hybrid 再加 $O(p)$。这是渐近分析，不是实测成本。
- **`[2]` 共识机制**：Independent 只拼接（`synthesis_only`，不投票、不交叉核对）；Decentralized 辩论后投票；Centralized / Hybrid 由编排者定。
- **`[3]` 符号定义**：$k$ 每 agent 最大迭代，$n$ agent 数，$r$ 编排轮数，$d$ 辩论轮数，$p$ peer 轮数，$m$ 每轮 peer 请求数。

实现上值得注意的细节（Methods p.1168–1169，SI E.2 p.8）：

- **Independent 在 SWE/TB 上共享同一个 Docker 容器**，所以只代表「没有 agent 间消息」，文件系统和终端状态并不隔离；最终环境输出取第一个子 agent 的状态，不按成败挑选。
- **Decentralized 共识阈值 0.7**，达不到就对最后一轮答案做多数投票，平局按确定性规则打破。
- **预算**：所有架构用相同的「每系统」推理 token 上限和相同的工具调用权限，迭代数只是安全上限；MAS 把每系统预算分给多个 agent。SAS 最多 10 次推理迭代；四种 MAS 各 3 个基础 agent；公开配置的上限（每 agent 25 次、最多 10 轮）**大于**论文实跑上限，论文没单列 MAS 实跑上限。均值约 4,800 tokens/trial（p.1164）。

*Table 3（期刊 p.1166）：六个基准的任务类型与评测设计。*

| 基准 | 题量（每个 模型×架构 单元） | 抽样 | 工具数 | 模型数 |
|---|---|---|---|---|
| BrowseComp-Plus | 100 | 抽样 100 题 | 3（按排除法推断） | 9 |
| Finance-Agent | 50 | 上游 public 50 题 | 5 | 9 |
| PlanCraft | 100 | `plancraft-test` 子集 | 4 | 9 |
| WorkBench | 100 | 690 题分层抽样（seed 42） | 16 | 9 |
| SWE-bench Verified | 20 | 500 题确定性打乱取 20（seed 42） | 7 | 8 |
| Terminal-Bench | 20 | 89 题快照取前 20 | 2 | 8 |

*（来源：Data availability p.1171、SI §D p.7–8、Methods p.1169–1170；工具数中 4、5、16 来自 p.1164 的三类任务原型，BrowseComp-Plus 的 3 由工具集合 {2,3,4,5,7,16} 排除得出。）*

- 前四个基准 9 模型 × 5 架构 = 45 配置；SWE/TB 因 Claude Sonnet 3.7 下线只有 8 模型，各 40 配置，合计 260。每个单元只有一次 canonical run，没有多种子重复。
- 按二项分布粗估单元标准误：n=100 时约 ±5 pp，n=50 约 ±7 pp，n=20 约 ±11 pp（SI Table S11 的自助法 CI 约 ±20 pp）。
- 公开仓库里的 Finance-Agent / WorkBench 是「缩减工具与评分面」的归一化适配器（Methods p.1170），复现上游分数要用上游 harness，复现性有限。

---

## 3. 主结果：领域依赖与串行规划（Fig. 2，p.1159–1162）

*Fig. 2（期刊 p.1161）：每格箱线图是模型级表现分布，菱形是均值；顶部百分比依次是 Independent、Decentralized、Centralized、Hybrid 相对 SAS 均值的变化。*

- **`[1]` BrowseComp-Plus**：Independent −35%，Decentralized +9%，Centralized +0%，Hybrid +6%（SAS 均值 0.318）。
- **`[2]` Finance-Agent**：四种 MAS 全涨，+57% 到 +81%（SAS 0.349，Centralized 0.631）。注意 Gemini-2.0 Flash / 2.5 Flash 的 SAS 只有 0.10 / 0.16，MAS 到 0.70 左右，大部分涨幅来自弱 SAS 基线。
- **`[3]` PlanCraft**：四种 MAS 全跌，−39% 到 −70%（SAS 0.568，Independent 0.170）。Anthropic 最极端：Sonnet 4.5 的 SAS 0.768，Centralized 0.192、Independent 0.071。
- **`[4]` SWE-bench Verified**：全部小幅下降，−1% 到 −13%（SAS 0.488）；多数模型 SAS 高于 45%。
- **`[5]` Terminal-Bench**：Independent +6%，Centralized −20%（SAS 0.312）；作者归因于只有 2 个工具，编排开销不划算。
- WorkBench（未框）：Decentralized +6%，其余 −1% 到 −11%。

**串行规划的机制解释**（p.1159–1160）：作者用轨迹举例。SAS 做 `diorite_wall` 三步完成（查配方 → 移动 → 合成）；Centralized 把它拆成「查配方 / 查库存 / 执行」三个子任务，前两个是冗余的，协调消息吃掉预算。在 PlanCraft 这类强串行任务里，每个 agent 先把预算花在约束检查和状态跟踪上，后续消息又压缩了推理质量；Finance-Agent 的收入、成本、市场因素能并行分析，正好匹配编排结构。

作者还用领域复杂度 D 解释（SI Table S6）：WorkBench 0.000、SWE 0.255、Finance 0.407、TB 0.414、PlanCraft 0.419、BrowseComp-Plus 0.839。Finance 和 PlanCraft 的 D 只差 0.012，收益却一正一负，所以作者的结论是「可分解性而非复杂度」决定协调是否有用。

*Table S6（SI PDF p.7）：D 由串行依赖、状态空间复杂度和「协调开销敏感性」三项打分，最终按观测到的 MAS 表现校准（SI §C.1）。*

- D 的第三项就是「MAS 相对 SAS 掉了多少」，再拿 D 去解释 MAS 收益有循环论证风险；作者在 §C.3 也承认 D 只是描述性摘要。

---

## 4. 预测方程与验证设计（Eq. 1，Table 2，Extended Data Table 1，SI S2–S4、S8–S10）

*Eq. (1)（期刊 p.1162）：所有预测量先变换再标准化；$I$ 是 Intelligence Index（中心化，$\bar I=57.5$），$T$ 工具数，$n_a$ agent 数，$P_{SA}$ 同（基准, 模型）的 SAS 表现，$O\%$、$c$、$R$、$E_c$、$A_e^{trace}$ 是 Extended Data Table 2 的协调指标。*

- **`[1]` 主效应**：能力的线性与二次项、$\log(1+T)$、$\log(1+n_a)$；$\beta_4$ 是阈值公式的分子。
- **`[2]` 协调指标主效应**：五项全部来自 Extended Data Table 2 的**架构级常数**，同一架构在所有基准上取同一值，回归里实际等价于架构哑变量的线性组合。
- **`[3]` 关键交互**：$E_c\times T$（工具–效率权衡）与 $P_{SA}\times\log(1+n_a)$（基线悖论，阈值公式的分母 $\beta_{17}$）。

*Table 2（期刊 p.1163）：$N=260$，$R^2_{train}=0.463$，$R^2_{CV}=0.373$，AIC −236.3；表中 $P$ 是 naive OLS 值。*

- **`[1]` $\log(1+n_a)$ 与 $P_{SA}$**：$n_a$ 主效应 0.040（CI −0.074 到 0.155，$p=0.487$）；$P_{SA}$ 0.250（$p=0.001$，唯一同时通过聚类稳健和 Holm 的系数）。
- **`[2]` 协调结构五项**：全部不显著（$p=0.585$–$0.780$）。
- **`[3]` $P_{SA}\times\log(1+n_a)=-0.236$**（naive $p=0.004$）：45% 阈值的来源；聚类稳健后 $p=0.105$。
- **`[4]` $A_e^{trace}\times P_{SA}=-0.080$**（naive $p=0.022$，robust $p=0.030$）：作者保留的「基线缩放误差放大」机制效应。
- **`[5]` 表注**：确认的效应以 Table S9/S10 为准，不以本表为准。

*Extended Data Table 1（期刊 PDF p.17）：嵌套模型的拟合对比，全部 5 折交叉验证、$N=260$。*

- **`[1]` 只用 Intelligence + Tools + Agents**（4 参数）：$R^2_{CV}=0.36$。
- **`[2]` 加上协调结构、$P_{SA}$ 和交互项**（20 参数）：$R^2_{CV}=0.373$，16 个参数只换来 0.013；加 $P_{SA}$ 那一步 $R^2_{CV}$ 还从 0.363 降到 0.358。
- **`[3]` 表注**：AIC 更偏好 10 参数的「+ Coordination structure」版本。

*Table S9–S10（SI PDF p.13）：按数据集聚类（$G=6$，CR1，$t_5$ 临界值）后，`log_tools`、`efficiency_x_tools`、`baseline_x_agents`、`intelligence_centered` 都不再显著；Holm 校正下通过的是 `log_tools`、`single_agent_baseline`、`efficiency_x_tools`。两种校正同时通过的只有 `single_agent_baseline`。*

**验证设计与三种「外推」**：

1. **within-domain 交叉验证**：5 折按配置留出，$R^2_{CV}=0.373$（±0.170），ACI 版 0.413（Table S8）。原文将 87% 用于域内选优，未给出完整复算过程和分母（见上文核对表的官方补充评估）。
2. **留一数据集（LODO）**：均值 $R^2=-2.09$（p.1167），作者明确说不能预测未见领域的绝对成功率。这推翻了 v2 摘要里「可预测未见任务域」的说法。
3. **前沿模型外推**（SI §B）：GPT-5.2、Gemini-3.0 Pro、Gemini-3.0 Flash，Intelligence Index 都是 75，只在 BrowseComp-Plus 上测。

*Table S2–S4（SI PDF p.4–5）：MAS-only MAE 0.061（12 个预测），SAS-only MAE 0.138；5 条定性结论在 15 个（模型, 结论）组合里验证 11 个。*

- 三个模型指数相同，Eq. 1 对它们给出**完全相同**的预测（SAS 0.521、Hybrid 0.560 …），预测只随架构变，不区分模型；MAS-only MAE 小，很大程度上是因为 MAS 实测值都聚在 0.35–0.50。
- 三个模型都被预测为 Hybrid 最优，实际 Hybrid 偏低（误差 +27% 到 +44%），选优 0/3（作者在 SI p.4–5 承认 Hybrid 需要架构特定修正）。

---

## 5. 能力饱和：45% 阈值到底说明了什么（p.1164、p.1166–1167，SI Table S11）

作者从 Eq. 1 对 $\log(1+n_a)$ 求偏导令其为零：$\beta_4+\beta_{17}P_{SA}=0$，得 $P^*_{SA}=0.170$（标准化）≈ 0.45（原始）。期刊版把它降级为「经验选择规则，而非系数层面的缩放律」，因为交互项聚类稳健后不显著。

*Table S11（SI PDF p.14）：SWE-bench Verified 与 Terminal-Bench 每格 20 题的解决率与 95% 自助法 CI。*

- **`[1]` SWE / GPT-5**：SAS 65%（高于阈值），Decentralized 70%，是 16 个配置里唯一的反例。
- **`[2]` TB / Gemini-2.5 Pro**：SAS 恰好 45%，所有 MAS 更低。用 ≥ 计为命中，用 > 就算错，阈值落在边界上。
- **`[3]` Gemini-3 Flash 两行**：表注说明不计入 16 个配置，作为前沿外推展示。
- 所有单元 CI 约 ±20 pp，作者也说单格比较功效不足（p.1167），94% 只能当总体趋势看。

**对 45% 是否通用的复核**（读者复算，Source Data，同一定义「四种 MAS 中最好的 − SAS」，$P_{SA}\ge0.45$ 预测严格负收益，平局按非负计）：

- SWE/TB 16 组命中 15 组，原 4 个基准 36 组命中 24 组，合计 39/52。把“最佳多代理”改成四种多代理的平均，前者变为 13/16，合计变为 37/52。
- 分基准：PlanCraft 9/9（8 个模型 SAS ≥ 0.45 且 MAS 全跌），WorkBench 2/9（9 个模型 SAS 都 ≥ 0.53，5 个仍有 MAS 变体更好，2 个持平），Finance-Agent 6/9（Gemini-2.5 Pro、GPT-5、GPT-5 mini 的 SAS 为 0.58 / 0.62 / 0.54，MAS 仍 +20 / +18 / +24 pp）。
- 结论：45% 主要由 PlanCraft 和 SWE 支撑，在可分解任务上会系统性误判。它更像「同一基准族内、基线越高 MAS 边际收益越小」的弱趋势，而不是跨任务门槛。

---

## 6. 协调效率、误差放大与信息传递（p.1164–1166，Extended Data Table 2，Fig. 3，Extended Data Fig. 1）

*Extended Data Table 2（期刊 PDF p.18）：架构级协调指标，表注说这些是从执行轨迹测得、对所有基准统一套用的常数。*

- **`[1]` 成功率**：0.466 / 0.37 / 0.477 / 0.463 / 0.452。表注写「N=260、六基准」，但 SAS 0.466、Independent 0.37、Centralized 0.463 与 Source Data 的**四基准 180 配置**均值一致（六基准 SAS 均值是 0.446）；正文 p.1165 又写 Decentralized 48.8%、Hybrid 47.7%，与本表 0.477 / 0.452 不一致。
- **`[2]` 轮次与开销**：7.2 → 44.3 轮，开销 58% / 263% / 285% / 515%；正文说 $t$ 检验用的是 180 配置的全成本跟踪子集。
- **`[3]` $A_e^{trace}$**：1 / 17.2 / 7.8 / 4.4 / 5.1（95% CI：Independent 14.3–20.1，Centralized 3.8–5.0，p.1166）。官方脚本说明是协调开销 token 比，不是任务错误率比。
- **`[4]` 每千 token 成功数**：SAS 67.7，MAS 13.6–42.4（Centralized 3.1×、Decentralized 2.8×、Hybrid 5.0× 更差）。按「成功率 ÷ 每千 token 成功数」粗算每题实际 token，Independent / Decentralized / Centralized / Hybrid 约为 SAS 的 1.3× / 2.9× / 3.1× / 4.8×（读者推算，前提是两行单位一致）。
- **`[5]` 表注**：「架构级常数统一套用」意味着 SWE/TB 的 80 行没有自己测得的协调指标。

*Fig. 3（期刊 p.1165）：BrowseComp-Plus 上 $n_a\in\{1,2,3,5,7,9\}$ 的扫描，每点 100 题、单次运行、无误差棒；虚线是 SAS。*

- **`[1]` Gemini-2.0 Flash**：Centralized 在 7 个 agent 达到 32% 后回落到 28%；Decentralized 在 7 个时掉到 19%，9 个又回到 30%。曲线上下跳动，和单次运行的噪声量级（约 ±5 pp）相当。
- **`[2]` Gemini-2.5 Pro**：Decentralized 7 个时 51.5%，Centralized 9 个时 51%。图注说 Centralized「超过 5 个后收益递减」，但 9 个时的值高于 5 个时（46%），图注与数据不一致。
- 两个模型 $n_a=1$ 时 MAS 都低于 SAS（Flash 0.10 / 0.13 vs 0.22，Pro 0.27 / 0.29 vs 0.37），说明 MAS 外壳本身有成本。
- 轮次拟合 $T=2.72\,(n+0.5)^{1.724}$，$R^2=0.974$（在架构平均值上拟合）；外推 $n=10$ 时约 157 轮。作者据此说固定预算下超过 3–4 个 agent 每人推理容量过薄。

**其他协调分析**（p.1165–1166）：

- 消息密度：$S=0.42+0.18\ln(1+c)$，$R^2=0.018$，$p\approx0.07$，几乎没有解释力。
- 误差吸收：有验证环节的架构平均降低事实错误 22.7%（CI 20.1–25.3%），Finance 最高 31.4%；Independent +4.6%。错误分类：逻辑矛盾、数值漂移、上下文遗漏、协调失败（Hybrid 协调失败 12.4%，Centralized 1.8%）。
- 三个「协调区间」：<100% 开销收益很小；200–300% 成功/成本比最高（$E_c\approx0.16$）；>400% 过度协调（$E_c\approx0.11$）。这里的 $E_c$ 和 Extended Data Table 2 的 0.12 / 0.132 / 0.074 对不上。
- 信息增益 $\Delta\mathcal I=\tfrac12\log\frac{\mathrm{Var}[Y\mid s_{pre}]}{\mathrm{Var}[Y\mid s_{post}]}$（SI §E.5，每个状态采样 10 条 $\tau=0.7$ 的推理轨迹估方差）：Finance / WorkBench 上与 MAS–SAS 差距相关 $r=0.71$；PlanCraft $r=0.18$（$p=0.22$）；BrowseComp-Plus 不显著。这部分额外采样不在匹配预算之内。

*Extended Data Fig. 1（期刊 PDF p.19）：四个基准上每实验美元成本 vs 表现，误差棒为均值标准误。OpenAI 的 SAS 约 $0.2/实验，Hybrid 约 $1.3；Anthropic Hybrid 约 $1.2（读图估计）。SWE/TB 因 Docker 成本结构不同未纳入。*

**家族级数字**：p.1162 与 p.1166 的若干家族级数字用 Source Data 的家族均值复算不出来。例如 Anthropic Finance Centralized 原文 +127.5%（0.636 vs 0.280），复算是 +31.0%（0.393 vs 0.300）；OpenAI WorkBench Hybrid 原文 56% vs SAS 42%，复算是 0.547 vs 0.673；WorkBench 三家「最佳变体」原文 +10.8% / +9.5% / +8.6%，复算是 +20.8% / +1.0% / −1.5%。Google Finance Centralized +164.3% 能复算。读者引用家族级差异时应以 Source Data 为准。

---

## 7. BrowseComp-Plus 异构混搭（Discussion p.1167，SI Table S7，Extended Data Fig. 2）

*Table S7–S8（SI PDF p.12）：13 个异构配置的准确率与「Δ vs. Homo (strong)」；下方 S8 是换能力指标后的拟合。*

- **`[1]` OpenAI Centralized**：GPT-5 编排 + nano 子 agent 0.19（−0.15）；nano 编排 + GPT-5 子 agent 0.21（−0.13）。基准是 GPT-5 同构 Centralized 0.34。
- **`[2]` Anthropic Centralized**：0.37（−0.06）、0.42（−0.01），基准用的是 Sonnet 4.5 同构 Centralized 0.43。
- **`[3]` Gemini Centralized**：0.18（−0.19）、0.23（−0.14），基准 Gemini-2.5 Pro 0.37。
- **`[4]` 唯一跨家族配置**：Gemini-2.5 Pro 编排 + GPT-5 子 agent 0.17（−0.20），基准取较强的 0.37。
- **`[5]` Decentralized 6 个**：+0.06、+0.01、+0.02、+0.05、+0.04、−0.06。

**逐行复算**：Centralized 7 行 Δ 之和 $-0.15-0.13-0.06-0.01-0.19-0.14-0.20=-0.88$，$/7=-0.1257$，即 **−12.6 pp**；Decentralized 6 行 $+0.12/6=+0.020$，即 +2.0 pp；13 行合计 $-0.76/13=-5.8$ pp。

- **分母**：7 个 Centralized 配置，不是 13 个。
- **比较对象**：较强成员的**同构 Centralized MAS**，不是 SAS。BrowseComp-Plus 上 GPT-5 同构 Centralized（0.34）本身就低于 GPT-5 SAS（0.37）。
- **单位**：准确率的绝对差，百分点（pp），不是相对百分比。
- **统计边界**。这里只有每种配置的一次汇总成绩。逐题是否答对、同题配对结果和多次运行波动未给全，不能由两个百分数直接断言差值显著与否。跨家族仅 1 个配置，泛化能力待测。

*Extended Data Fig. 2（期刊 PDF p.20）：左为 Centralized（全强 / 全弱 / 强编排+弱子 / 弱编排+强子），右为 Decentralized（全强 / 全弱 / 混合，混合是 S7 两行的均值）。*

- **`[1]` OpenAI Centralized**：两种混搭（0.19、0.21）都低于全弱（0.27）。
- **`[2]` Anthropic Centralized**：图中「全强」是 **0.32**、全弱 0.34、两种混搭 0.37 / 0.42，混搭**高于**图中的全强。0.32 与 Source Data 里 Claude Sonnet 4 的 Centralized（0.323）一致，而 S7 用的是 Sonnet 4.5 的 0.43。按图中基准，Anthropic 两行 Δ 是 +0.05 / +0.10，Centralized 均值变成 −9.4 pp，「没有任何异构 Centralized 配置超过同构强基线」这句也不再成立。
- **`[3]` Anthropic Decentralized**：图中全强 0.37（同样对应 Sonnet 4 的 0.374），混合 0.47；S7 用 0.43。
- 作者另外的观察「高能力子 agent 比高能力编排者更有用」：三个家族里「弱编排+强子」都高于「强编排+弱子」（0.21 > 0.19，0.42 > 0.37，0.23 > 0.18），差值 2–5 pp，都在单次运行噪声内。

---

## 8. 作者自述的局限（Discussion p.1167–1168）

1. agent 数最多只扫到 9，且只在 BrowseComp-Plus 和两个 Gemini 模型上；更大团队是否出现自发分工没有回答。
2. 异构只做了同家族强弱混搭（外加 1 个跨家族），没有不同架构、领域微调或互补推理策略的组合。
3. 工具密集场景的负面效应只是方向性规律（$G=6$ 聚类稳健下不显著）。
4. 提示词各条件相同但没有按模型或架构调优。
5. 六个基准覆盖不了具身、多用户、长时程依赖；SWE/TB 只有 20 题。
6. token 化的通信是成本瓶颈；潜空间推理、稀疏通信、提前退出、蒸馏协调器可能改变结论。
7. $G=6$ 聚类太少，LODO 为负，87% 只能理解为训练域内插值。

---

## 9. 读者批判与启发（分析，非原文主张）

1. **「协调」与「外壳 + 预算切分」没有分开**：$n_a=1$ 的 MAS 已经比 SAS 低 8–12 pp（Fig. 3），主实验没有「1 agent MAS 外壳」对照，部分负收益可能来自提示模板、编排轮次上限、预算切分，而不是多 agent 协调本身。
2. **协调指标是架构常数**：Extended Data Table 2 的五个指标对每个架构只有一个值，回归里和架构哑变量共线；嵌套模型显示它们几乎不增加交叉验证解释力。「用经验协调指标预测」更接近「架构标签 + 交互」。
3. **按什么单位验证**。论文的 87% 与后续按基准、模型整组留出的结果没有相同的分母和协议。94% 也来自已参与拟合的基准，只能当样本内的方向核查。
4. **单次运行 + 小样本**：260 个单元都只跑一次，Fig. 3、Extended Data Fig. 2、S7 的很多差值和 ±5–9 pp 的噪声同量级；SWE/TB 每格 20 题。
5. **期刊版内部不一致**：Extended Data Table 2 成功率行对应四基准子集而表注写 260；Extended Data Fig. 2 的 Anthropic「全强」用的数值对应 Sonnet 4；Fig. 3 图注与数据点不符；若干家族级百分比复算不出来。这些不改变「MAS 收益依赖任务结构」这个定性结论，但影响具体数字的可引用性。
6. **PlanCraft 上的崩塌可能有实现因素**：Anthropic 模型 SAS 0.68–0.77，Independent 只有 0.07–0.09，降幅远超其他家族。这么大的落差更像格式、终止条件或共享状态的问题，需要看轨迹确认，单靠「协调税」解释不够。
7. **可借鉴的做法**：期刊版主动降级弱结论（naive / 聚类稳健 / Holm 三列并报，LODO 负值写进正文），并公开 Source Data 与分析脚本，让读者能逐行复算；这套「主张分级 + 可复算」的写法值得学。

---

## BibTeX

```bibtex
@article{kim2026capable,
  title     = {Capable language models can outgrow the benefits of collaboration},
  author    = {Kim, Yubin and Gu, Ken and Park, Chanwoo and Park, Chunjong and Schmidgall, Samuel and Heydari, A. Ali and Yan, Yao and Zhang, Zhihan and Zhuang, Yuchen and Liu, Yun and Malhotra, Mark and Liang, Paul Pu and Park, Hae Won and Yang, Yuzhe and Xu, Xuhai and Du, Yilun and Patel, Shwetak and Althoff, Tim and McDuff, Daniel and Liu, Xin},
  journal   = {Nature Machine Intelligence},
  volume    = {8},
  number    = {7},
  pages     = {1157--1172},
  year      = {2026},
  doi       = {10.1038/s42256-026-01268-y},
  eprint    = {2512.08296},
  archivePrefix = {arXiv}
}
```

*元数据已与 Crossref（DOI 10.1038/s42256-026-01268-y）核对：卷 8、期 7、页 1157–1172、2026-07-24 在线发表、20 位作者顺序一致。*
