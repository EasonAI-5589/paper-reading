# Google-ERA: An AI system to help scientists write expert-level empirical software

| 元信息 | |
|---|---|
| **标题** | An AI system to help scientists write expert-level empirical software |
| **作者** | Eser Aygün\*, Anastasiya Belyaeva\*, Gheorghe Comanici\*, Marc Coram\*, Hao Cui\*, Jake Garrison\*, Renee Johnston\*, Anton Kast\*, Cory Y. McLean\*, Peter Norgaard\*, Zahra Shamsi\*, David Smalling\*, James Thompson\*, Subhashini Venugopalan\*, Brian P. Williams\*（以上共同第一作者按姓氏字母序）；Chujun He\*\*, Sarah Martinson\*\*, Martyna Plomecka\*\*, Lai Wei, Yuchen Zhou, Qian-Ze Zhu\*\*, Matthew Abraham, Erica Brand, Anna Bulanova, Jeffrey A. Cardille, Chris Co, Scott Ellsworth, Grace Joseph, Malcolm Kane, Ryan Krueger\*\*, Johan Kartiwa, Dan Liebling, Jan-Matthis Lueckmann, Paul Raccuglia, Xuefei (Julie) Wang\*\*, Katherine Chou, James Manyika, Yossi Matias, John C. Platt, Lizzie Dorfman；Shibl Mourad‡, Michael P. Brenner‡（通讯作者） |
| **机构** | Google DeepMind、Google Research、Google Platforms and Devices；合作学者来自 MIT、Harvard SEAS、McGill、Caltech |
| **发表** | *Nature* Vol. 654, Issue 8120, pp. 909–916（2026-05-19 在线发表，2026-06-25 纸本出版） |
| **DOI / arXiv** | [doi:10.1038/s41586-026-10658-6](https://doi.org/10.1038/s41586-026-10658-6) · [arXiv:2509.06503](https://arxiv.org/abs/2509.06503)（v3 2026-05-21，78 页、31 图、22 表） |
| **代码 / 项目页** | [GitHub: google-research/era](https://github.com/google-research/era) · [Project Page & 搜索树可视化 UI](https://google-research.github.io/era/) |
| **类型** | 科学代码优化与发现系统论文（Flat UCB / PUCT 树搜索 × 外部研究思路注入与重组，跨六大科学领域实证） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整通读 + 全核心图表高分辨率裁剪与编号红框核验（2026-12-03 通读 `2509.06503v3` 全部 78 页，覆盖正文 Introduction / Results / Discussion / Methods、Algorithm 1、Extended Data Figs 1–8 & Table 1、Supplementary Notes A.1–A.5 含 *Towards Genuine Discovery* 与 *Computational Cost*，以及 Supplementary Figs S1–S20 与 Tables S1–S19，并核对 Crossref DOI 元数据与官方仓库 `futs.py`）。

---

## 一句话总结

针对科学实证软件开发周期长、难以纯靠第一性原理推演、且已有 `AlphaEvolve`/`FunSearch` 类代码演化系统偏重闭式数学/内核验证而缺乏外部科学文献思路探索的痛点，Google 提出 **ERA（Empirical Research Assistance）**——以轻量 **Flat UCB（PUCT）** 在全局候选树中平衡探索与利用并支持任意历史节点回溯，同时将领域论文脱名摘要、专家经验、Deep Research / AI co-scientist 假说及**已有成功代码的概念空间两两重组**直接注入 LLM 代码改写提示词。在 **6 大科学领域**中，ERA 交出了全面达到甚至超越人类专家/公榜 SOTA 的实证成绩单：在单细胞转录组批效应整合（OpenProblems v2.0.0）中产出 **40 个**超越榜首 `ComBat` 的新方法（`BBKNN (TS)` 综合提升 **`14%`**）；在 CDC CovidHub 住院预测全季回测中平均 WIS 降至 **`26`**（优于官方 `CovidHub-ensemble` 的 **`29`**），并在 3 周留出窗口产出 **14 个**超越官方集成的新方案；在 GIFT-Eval 2025-05-18 快照榜单上实现 **Per-dataset MASE `0.671`（第一）**与零外部依赖的 **Unified 库 `0.734`**；在 DLRSD 遥感分割（`0.82` mIoU）、ZAPBench 全脑 7.1 万神经元预测（4–32 步均优于 3D 视频 Unet，训练从 `16×A100 × 36h` 降至 `1×T4 < 2h`）及 `scipy.integrate.quad()` 全败的 38 道病态振荡积分（留出集 **`17/19`** 误差 `<3%`）上同样大幅超越传统基线。

---

## 核心贡献

1. **提出面向可评分科学任务的 Flat UCB（PUCT）代码树搜索架构（Methods，Fig 1，Algorithm 1）**：使用基于排名的归一化得分 $\text{RankScore}_T(u)$ 与平铺先验 $P_T(u)=1/|T|$ 屏蔽跨任务分数尺度差异（固定 $c_{\text{puct}}=1$），保留整棵历史搜索树使 LLM 能在分叉停滞或误入劣质启发式时从任意历史节点回溯；仅用 `128` 个搜索节点就在 9/10 个（5 模型 × 2 任务）组合上击败 `Best-of-1000`（Table 1）。
2. **确立“外部研究思路注入 + 概念空间两两重组”的科学软件搜索范式（Fig 1c，Sec Methods，Tables S7, S15–S19）**：区别于纯盲搜或固定 AutoML 空间，将顶会论文脱名摘要、专家指导、`Gemini Deep Research`、`AI co-scientist` 以及父代代码的 LLM 原理对照重组嵌入提示词。在单细胞与疫情预测上，两两重组分别有 **24/55（44%）** 与 **11/26（42%）** 方案同时超越两个亲本（如自发发现 `ComBat+PCA+BBKNN`、`CEPH-Rtrend × CMU-climate_baseline`）。
3. **跨六大异构科学学科的端到端实证与开放基准验证（Results & Supp. Notes A.1–A.5）**：横跨生物信息学、流行病学、通用时间序列、遥感视觉、计算神经科学与数值分析，不仅追平或超越公共排行榜与传统核心科学库（如 1980s `QUADPACK`），还在 *Towards Genuine Discovery*（p.38）中延伸至宇宙弦引力辐射解析闭式解（`arXiv:2603.04735`）与斑马鱼因果有效连接识别（`arXiv:2602.04492`），并开源参考实现 `futs.py` 与完整搜索树可视化面板。

---

## 对我们的用处

- **“先建排名归一化 Flat UCB，再叠思路注入”是极低工程复杂度的科学代码搜索基线**：官方 `implementation/futs.py` 核心搜索不到 120 行代码，用 **RankScore** 把任意无界/负数/不同量纲的科学评分（WIS、负 MAE、对数相对误差、mIoU）统一映射到 `[0, 1]`，无需针对每类任务重调探索常数 $c_{\text{puct}}$，可直接作为我们自建实验/算法调优外环的通用调度器。
- **思路重组（Recombination）应当做在“原理差异总结 + 提示词融合”，而不只是代码拼接**：ERA 在单细胞与疫情预测中先让 LLM 提炼两个成功方案的技术异同（Table S7），再强制要求融合优势生成新混血代码（Table S17），涌现出大量超越双亲的跨范式组合（如动力学 $R_t$ + 季节基线、ComBat 线性校正 + BBKNN 图构）。这比单纯在 AST/代码层面做随机 crossover 有效得多。
- **审慎核对“外部研究任务”与“工程调优边界”**：读 ERA 在遥感、GIFT-Eval Per-dataset 与疫情回测中的实现，能清晰看到**强预训练骨架/TTA、按数据集单独搜索、事后修订历史数据、人工加库提示**对成绩的贡献比例——我们在做科研 Agent 评测或自进化基准（参考 [NatureBench](../../Domain-Agent/Bio-Science/%5BArxiv%202606.24530%5D%20NatureBench%20%28%E6%B8%85%E5%8D%8E-Harvard%29%20%E2%9C%85%E2%AD%90/)）时，必须把这些外部特权与核心算法收益明确隔离。

---

## 1. 为什么实证科学软件不同于 AlphaEvolve 类短核优化？（Introduction & Discussion）

现代计算科学高度依赖为特定假设编写的实证软件（empirical software），从 DFT、分子动力学到气候垂直参数化与社会系统预测。但这类软件的痛点在于：**往往难以纯靠第一性原理推演写出，设计选择高度依赖人类直觉与工程妥协，写一套可跑实验的代码本身动辄耗费数月乃至数年，从而严重限制了可验证的科学假设空间**（p.2）。

| 对比维度 | FunSearch (2024) / AlphaEvolve (2025) 谱系 | Google ERA (2026) |
|---|---|---|
| **主攻问题形态** | 拥有确定性精确验证器的数学构造、矩阵分解张量秩、算子/调度核优化 | **需要融合领域经验与复杂数据管道的实证科学软件**（生信整合、概率流行病学、时空/遥感建模、全脑预测、病态积分） |
| **研究思路来源** | 主要依靠历史程序库自身演化与随机/元提示词变异（ERA p.11 指出其缺乏科学解题所需的思路探索） | **显式引入外部知识探索**：论文 PDF 脱名摘要、专家原则、Deep Research / AI co-scientist 假说、以及已有树搜索赢家的概念空间两两重组 |
| **搜索与采样骨架** | 岛屿种群 + MAP-Elites 多样性分格（AlphaEvolve 配合 `SEARCH/REPLACE` diff 与级联评估） | **单层 Flat UCB（PUCT）全局树**：平铺先验 $1/|T|$ + 树内升序 `RankScore`，支持从任意历史节点无缝回溯再分叉 |
| **实验复杂度与验证** | 主打确定性程序/硬件核指标 | 结合外部切分集、滚动回测（CovidHub）、快照锁榜（GIFT-Eval）与专家代码忠实度人工逐条审计（Extended Data Table 1） |

---

## 2. ERA 核心算法与外部思路注入机制（Methods, Fig 1 & Algorithm 1）

![Figure 1 编号红框标注](images/annotated/fig1-era-schematic-boxes.png)

*Figure 1（原文 p.3，编号红框标注版；[原图](images/fig1-era-schematic.png)）：(a) ERA 算法闭环；(b) 16 项 Kaggle Playground 任务公开榜平均百分位对比；(c) 四类研究思路输入通道。*

对照红框 `[1]`–`[4]` 拆解系统运作：

- **`[1]` 任务与思路装配（Scorable Problem + Research Ideas → Prompt）**：用户提供可评分任务定义（问题描述、数据读入脚手架、验证集评分函数），并可选拼接外部研究思路文本。不同领域使用一致的代码模板接口，使搜索聚焦于核心算法与建模逻辑。
- **`[2]` LLM 代码改写 × 沙盒评估 × Flat UCB 树（PUCT）**：主力后端为 **`Gemini 2.5 Flash`**（作者注记换用 `Gemini 2.5 Pro` 提升有限，p.13）。系统并非如 AlphaZero 那样从根节点逐层向下递归模拟，也非每层丢弃弱者的 Beam search 或只留当代的 $(1+\lambda)$ ES，而是**把迄今生成的所有可执行历史节点 $T$ 都保留为可再次扩展的候选池**（近似 Flat UCB）：

![Algorithm 1: UCB tree search (PUCT)](images/alg1-puct-tree-search.png)

*Algorithm 1（原文 p.14）：ERA 使用的 Flat UCB（PUCT）树搜索伪代码。*

  为使探索常数 $c_{\text{puct}} = 1$（于 Kaggle 基准调优）无需随任务量纲重调，ERA 先把原始得分 $\text{TaskScore}(u)$ 转为树内升序排名归一化值：
  $$\text{RankScore}_T(u) = \frac{\text{Rank}_T(u) - 1}{|T| - 1} \quad (|T| > 1)$$
  再结合平铺先验 $P_T(u) = \frac{1}{|T|}$ 与全局访问计数 $N_{\text{total}} = \sum_{u \in T} V(u)$，挑出全局最大 PUCT 分数的节点 $u^*$ 交由 LLM 改写生成子节点 $u_c$，沙盒评分后将访问次数回传至全部祖先节点 $u_a$。*(注：论文正文 p.13 写 $|T|=1$ 时 $\text{RankScore}_T(u)=1$，官方 `implementation/futs.py` 中单节点初始化为 `0.5`，二者在 $|T|=1$ 时均唯一选中根节点。)*
- **`[3]` Kaggle Playground 开发校准（16 项 2023 赛季回归/分类任务，Fig 1b）**：无任何思路建议的纯树搜索 **`TS`**（~64 百分位）大幅超越单次采样（~35%）、`Best of 1000`（~50%）以及当时最强代码进化代理 **`AIDE`**（~56%）；加入标准竞赛策略建议 **`TS with Expert`**（Table S4）升至 ~69%，要求完全不调包从零手写梯度提升树库的 **`TS with BDT`**（Table S5）进一步冲至 ~72%。
- **`[4]` 四路研究思路引擎（Fig 1c，Methods p.14–15）**：
  1. **Expert Write**：人工写入领域启发式建议；
  2. **Scientific Papers Summarize**：由 `Gemini 2.5 Pro Thinking` 读取原文 PDF，**刻意剥除算法名称**只提取 `<description>` 与 `<steps>`（Tables S18–S19），检验 LLM 能否独立把方法步骤忠实还原为可执行优化代码；
  3. **Prior Ideas Recombine**：挑出单方法树的验证集最优解，先让 `Gemini 2.5 Flash` 对比两亲本原理异同（Table S7），再提示 ERA 综合二者强项生成混血策略（Table S17）；
  4. **Gemini Deep Research / AI co-scientist**：仅输入问题背景与约束（Table S15），生成全新假设并统一格式化为方法描述卡片（Table S16）后驱动树搜索。

### 关键受控效率对比：ERA ($N=128$) vs Best-of-1000（Table 1，p.9 & p.15）

![Table 1 编号红框标注](images/annotated/table1-era-vs-bon-boxes.png)

*Table 1（原文 p.9，编号红框标注版；[原图](images/table1-era-vs-bon.png)）：跨 5 个前沿模型在单细胞批整合（越高越好）与流行病学预测（WIS 越低越好）验证集上的对比（均取 3 次实验最佳值）。*

- **`[1]` 7.8 倍预算反超**：`ERA` 仅运行 **$N=128$ 个搜索节点**，在 `Gemini 2.5 Flash`、`Mistral Medium` 与 `Claude Sonnet 4.6` 上双任务全面击败独立采样 `Best-of-1000`（例如 `Gemini 2.5 Flash` 批整合 `0.6552` vs `0.6306`，流行病学 WIS `93.07` vs `106.55`）。
- **`[2]` 强基座的饱和与分化**：在 `GPT-5` 上出现全表**唯一例外**——单细胞批整合任务中 `BoN (0.6740) > ERA (0.6671)`（作者指出 GPT-5 单次生成在该任务上已足够强且运行间方差更大）；但在更复杂的流行病学预测上 `GPT-5` 仍由 ERA 领先（`74.55 < 78.04`）。
- **`[3]` 同期前沿 Pro 模型增益**：在较新的 `Gemini 3.1 Pro` 上，ERA 仍能把单细胞得分从 `0.6461` 推至 `0.6641`，并将流行病学 WIS 从 `92.39` 大幅压低至 **`72.70`**。

---

## 3. 六大科学领域实证深度拆解

### 3.1 生物信息学：单细胞 RNA-seq 批效应整合（OpenProblems v2.0.0）

![Figure 2 编号红框标注](images/annotated/fig2-scrna-batch-integration-boxes.png)

*Figure 2（原文 p.6，编号红框标注版；[原图](images/fig2-scrna-batch-integration.png)）：(a) 批整合任务示意；(b) OpenProblems v2.0.0 6 数据集 × 13 指标全矩阵对比；(c) `BBKNN (TS)` 沿 500 节点的突破轨迹；(d) 全部 87 个生成策略与公榜基线总分排序（带 `*` 表示未经提示而自发发生的跨方法重组）。*

- **`[1]` 问题与防泄漏设置（Sec Methods p.16–17，Fig S1）**：目标是在消除多批次技术噪声的同时保留真实细胞类型生物学信号。全部树搜索（每树 **500 节点**，约 7 小时）只在外部 CZ CELLxGENE 数据集抽出的两个不相交 20,000 细胞子集（`train` 选单树最佳、`validation` 挑 3 次重复最优）上迭代；最终零微调冻结评测于 OpenProblems v2.0.0 的 **6 个测试数据集（共 1,747,937 细胞）× 13 项指标（共 78 个均值项，失败/低于负对照计 0）**。排除预训练泄漏或表现极弱的 6 个单细胞基础模型与使用细胞标签的 `scANVI` 后，系统复现对比 9 个代表性算法及无建议基线 `No advice` 与无开源代码的新方法 `TabVI`。
- **`[2]` 矩阵全面胜出与突破路径（Fig 2b & `[3]` Fig 2c）**：**8/9 复现算法超越对应已发表基线**（唯一低于原版的是 `SCALEX (TS)` 略逊于 `SCALEX`），即使先用 Optuna 对原方法做 5× 参数量超参调优，ERA 依然显著领先（Fig S3）。最强单线方法 **`BBKNN (TS)`** 较榜单人类最强基线 **`ComBat` 综合高出 `14%`**，在全部 6 个数据集、11/13 指标上追平或击败原版 BBKNN。如图 `[3]`（及 `Ext. Fig. 2`）所示，前 63 个节点只做了向量化加速与批均值对齐（`0.54 → 0.64`），直到 **Node #429** ERA 自主抛弃纯 PCA 输入、改为先在基因表达矩阵上调用 `sc.pp.combat` 再做 PCA 后建 BBKNN 图，一举跃升至 `~0.654`（验证集）。
- **`[4]` 思路重组大爆发（Fig 2d & Ext. Fig. 4）**：在 55 组两两重组中，**24/55（44%）同时打败两个父代**、另有 22/31 至少打败其中之一；叠加 `Deep Research`（4/9 胜出）与 `AI co-scientist`（1/12 胜出），**总共 40/87 个 ERA 方法超越 OpenProblems v2.0.0 榜上所有人类方法**（红柱 `ComBat` 及右侧全数落败）。代码嵌入聚类（Figs S4–S5）显示其能同时覆盖深度学习与非深度学习两类路线。

![Extended Data Fig. 3: BBKNN ablation](images/ext-fig3-bbknn-ablation.png)

*Extended Data Fig. 3（原文 p.28）：`BBKNN (TS)` 部件消融对比——拆分 `Standardize (sc.pp.scale)`、`ComBat+PCA` 与 ERA 自写 vs 官方 `bbknn` 包。单独用 BBKNN 时官方包略优，但一旦叠加 `ComBat+PCA` 嵌入，ERA 手写图构造（含与不含 `Standardize`）均显著反超 `Package` 与单独的 `ComBat+PCA`。*

![Extended Data Fig. 1: Replicates & shared non-NaN metrics](images/ext-fig1-scrna-replicates.png)

*Extended Data Fig. 1（原文 p.26）：三轮独立重复实验与稳定度审计（panel a 全 78 指标均值；panel b 仅取非 NaN 交集）。可见三点关键细节：① 仅基于 20k 细胞搜索未惩罚大图 OOM/超时，`BBKNN`、`Scanorama`、`TabVI` 最弱的那一轮复现分别仅跑通 `30/57/45` 项指标导致测试分骤降；② 在 `TabVI` 与 `batchelor mnnCorrect` 上，由 20k 验证集挑出的柱状图代表竟是 3 次重复中测试集最低的；③ 剔除失败指标后（panel b），TS 依然稳健领先原版。*

![Extended Data Table 1: Expert adherence inspection](images/ext-table1-adherence.png)

*Extended Data Table 1（原文 p.34）：领域专家对 33 组生成代码（11 基线 × 3 重复）的人工忠实度核查——31/33 严格遵循提示算法（`BBKNN rep 1` 为 `Follow + Innovative`），仅 `LIGER rep 2`（改用 ComBat+SVD）与 `Scanorama rep 1`（调用 `mnn_correct`）被标为 `Does not follow`。*

---

### 3.2 流行病学：美国 CDC CovidHub 住院预测

![Figure 3 编号红框标注](images/annotated/fig3-covid-forecasting-boxes.png)

*Figure 3（原文 p.8，编号红框标注版；[原图](images/fig3-covid-forecasting.png)）：(a) 14 个滚动搜索窗口；(b) 全季 52 州周度平均 WIS 热力图榜单；(c–d) 分州 WIS 散点与美国地理误差分布；(e) 3 周留出测试集上的 14 个胜出策略。*

- **`[1]` 滚动回测设计（Fig 3a & Table S8）**：利用 `2025-05-01` 可得的 CDC NHSN 住院历史数据，对美国 52 个州/领地预测未来 1–4 周住院数及 23 个分位数，按 **Weighted Interval Score（WIS，越低越好）**评分，每轮搜 **2,000 节点**（仅允许使用历史目标序列与静态州人口，禁止外部特征）。14 组 `Google Retrospective` 每两周滚动一次：用前 6 周验证挑模型、外推后 3 周测试。
- **`[2]`–`[3]` 全季榜单与地理分布（Fig 3b–d）**：`Google Retrospective` 在整个 2024–2025 季取得平均 WIS **`26`**，打败官方集成 **`CovidHub-ensemble`（29）** 以及全部参赛团队个体模型（`UMass-ar6_pooled 33`、`UMass-gbqr 34`、`CEPH-Rtrend_covid 36` 等），在多数州优于官方集成（`[2]` 橙点多数位于蓝点左侧）。细看热力图 `[3]` 可知，在 2024 年 12 月末至 2025 年 1 月初冬春高峰周（如 `2025-01-11` 的 `88 vs 82`）偶尔出现偏红劣于集成的周次，但在 2 月后几乎全线呈蓝色领先。
- **`[4]` 复现、重组与 14 个超集成新方案（Fig 3e & Ext. Fig. 7）**：统一取 `2025-02-22..03-29` 为验证期、`2025-04-05..04-19`（3 周 × 4 视界 × 52 州）为留出测试集：
  - 按提交元数据描述（Table S9–S10）复现 8 个参赛模型，**6/8 超越原始提交**（未超过的 `JHU_CSSE-CSSE_Ensemble` 与 `OHT_JHU-nbxd` 因原版用了外部预测变量）；
  - 26 组两两重组中 **11 组同时超越双亲**（Extended Data Fig. 7），共诞生 **14 个击败 `CovidHub-ensemble` 的策略**（10 重组 + 2 Deep Research + 1 AI co-scientist + 1 复现基线）。最优重组 **`CEPH-Rtrend_covid × CMU-climate_baseline`** 将该 3 周 WIS 压低至 **`11.63`**（官方集成 `12.85`，`Google Retrospective` 在该 3 周切分上为 `14.39`，见 Fig S12 p.49）。高胜率组合呈现鲜明的跨范式互补特征：以稳定的季节气候基线（`CMU-climate_baseline`）或自回归（`UMass-ar6_pooled`）打底，再叠加流行病动力学（`CEPH-Rtrend`）或梯度提升机器学习（`UMass-gbqr`）捕捉短期偏离。

![Extended Data Fig. 7: COVID-19 recombination experiments](images/ext-fig7-covid-recombination.png)

*Extended Data Fig. 7（原文 p.32）：26 组 COVID-19 两两重组的留出集平均 WIS 柱图——绿色表示同时超越双亲（11 组），深蓝表示超越其一，浅红表示双输。*

---

### 3.3 通用时间序列预测：GIFT-Eval（Per-dataset & Unified）

![Supplementary Table S12 编号红框标注](images/annotated/supp-table12-gifteval-leaderboard-boxes.png)

*Supplementary Table S12（原文 p.71，编号红框标注版；[原图](images/supp-table12-gifteval-leaderboard.png)）：GIFT-Eval `2025-05-18` 官方榜单快照与 ERA 双模式成绩对比（指标为季节朴素归一化 MASE，越低越好）。*

为规避 2025 年 7–8 月 GIFT-Eval 修复评分脚本及引入 “Agentic” 类目、重定义防预训练泄漏导致的对比失真，作者把评测锁死在 **`2025-05-18`** 官方快照（Methods p.18）：
- **`[1]` Per-dataset 排名第一（`0.671`）**：对 97 个子集中的 92 个各搜 **300 节点**（5 个最大集因算力受限沿用 Seasonal Naive `1.000` 计入总几何均值），允许调用 `scikit-learn`、`XGBoost`、`statsmodels`（约 31% 收敛到 GBM、30% 为 Ensemble，见 `Fig S13`），以 **0.671** 力压微调/预训练基础模型 `TTM-R2-Finetuned (0.679)`、`timesfm_2_0_500m (0.680)` 与 `TabPFN-TS (0.692)`。
- **`[1]`–`[2]` Unified 库从零构造六步分解模型（`0.734`）**：仅限 `numpy`、`pandas`、`holidays` 三个基础库，针对全集几何均值搜 `>1,000 + 500` 节点（中间由人扩展为 10 配置并提示引入 `holidays`，见 `Ext. Fig. 8`：`0.82 → 0.77 → 0.734`），最终沉淀为一套通用软件：**六步顺序残差分解（预处理/log1p → 基础水平 → 阻尼多项式趋势 → 周期季节性 → 日期与多国节假日特征 → 衰减残差修正）+ 8 组验证集自适应预设配置（Table S13）**。仅靠规则与经典统计构件即跑出 **0.734**，在 `[2]`、`[3]` 区间胜过 `chronos_bolt_small (0.738)`、`PatchTST (0.762)`、`TEMPO_ensemble (0.773)`、`Chronos_large (0.781)`、`TimesFM (0.967)` 等一众深度学习与大规模预训练时序模型。

![Extended Data Fig. 8: GIFT-Eval Unified breakthrough](images/ext-fig8-gifteval-breakthrough.png)

*Extended Data Fig. 8（原文 p.33）：GIFT-Eval Unified 方案 1,000+ 节点的突破轨迹（Node #4 精简泛化配置 → #169 指数衰减残差修正 → #482 星期×小时交互次级季节性 → #851 依数据频率动态推断季节周期）与树结构。*

---

### 3.4 地理空间、神经科学与病态数值积分（Supp. Notes A.1–A.3）

![Supplementary Table S14: DLRSD segmentation](images/supp-table14-dlrsd-geospatial.png)

*Supplementary Table S14（原文 p.73）：遥感影像 DLRSD 17 类像素级语义分割基准（80/20 切分、420 张测试图 mIoU）。ERA 三套方案（`Solution 2 SegFormer 0.82`、`Solution 1 UNet++ 0.81`、`Solution 3 U-Net 0.80`）均显著高于近几年文献报道结果（`RE-Net 0.762`、`FURSformer 0.753`、`SCGLU-Net 0.666`、`MA-UNet 0.619`、`W13 Net 0.580`），核心增益来自强 ImageNet 预训练编码器、`Albumentations` 增强、Dice+CE 联合损失（见 `Fig S15`）及 4–8 倍测试时增强（TTA）。*

![Supplementary Fig. S16: ZAPBench MAE](images/supp-fig16-zapbench-mae.png)

*Supplementary Fig. S16（原文 p.53）：ZAPBench 斑马鱼全脑 **71,721 个神经元**（短上下文 4 步预测未来 1/4/8/16/32 步活动，3 次随机种子均值 ±95% CI，MAE 越低越好）。通用 **`TS`**（1D 时序卷积 + 全局脑状态嵌入 + 神经元嵌入 + 共享残差块）在 **4/8/16/32 步全部击败包括 3D 视频 `Unet` 在内的所有基线**；针对 1 步误差略逊的问题另跑一次针对性树搜索得到的 **`TS-1-Step`**（动态注意力聚合全局上下文 + FiLM 调制）亦在 1 步反超 `Unet`。关键工程收益：ERA 方案训练只需 **单张 T4 GPU 不足 2 小时**，相比视频 `Unet` 所需的 **16 张 A100 GPU × 36 小时** 节省两个数量级算力。而基于 `Jaxley` 可微单室 Hodgkin-Huxley 方程 + 潜空间自编码器功能连接组的探索版 **`TS-Jaxley`** 也追平了 `Linear/TiDE/TSMixer`。*

![Supplementary Fig. S20: Integrals scores](images/supp-fig20-integrals-scores.png)

*Supplementary Fig. S20（原文 p.56）：38 道半无穷域振荡积分（[题目全表见 Fig S18](images/supp-fig18-integrals-dataset.png)——全部经 SymPy 验证且令 `scipy.integrate.quad()` 失败或误差 >2%，随机分为 19 训练 / 19 留出测试）的测试集误差分布（横轴 $\text{score} = -\log(1 + |\text{err}|/|\text{ans}|)$，0 为零误差）。ERA 产出的代码仍先调用 `quad()` 保证常规情形零退化，仅在出错/大误差估计时回退至**几何递增有限子区间划分 + `quad` 分段求和 + Euler 变换级数加速**，最终在留出集 **17/19 题达到 `<3%` 相对误差**（仅 2 题落于 `-0.68` 失败峰；`Fig S19` 清晰记录了系统曾在 Node #309/#161 尝试 `tan` 域变换后又于 Node #411/#478 主动删去该缺陷变换并转向 Euler 加速的树搜索回溯过程）。*

---

## 4. 走向真发现与算力账单（Supp. Notes A.4–A.5 & Table S1）

1. **从“预测工程”迈向“机理与理论发现”（Supp. Note A.4, p.38）**：作者在正文 Discussion（p.12）与附录 A.4 严格区分了“优化实证预测模型”和“推演底层因果机制/解析理论的真发现”，并引用了两项同源树搜索前沿部署（更多见官方仓库 [`era_applications/`](https://github.com/google-research/era/tree/main/era_applications) 列出的 8 篇应用论文）：
   - **宇宙弦引力辐射功率谱解析闭式解（`arXiv:2603.04735`）**：不依赖经验数据，以提出解析表达式与高精度数值积分的残差作为评分函数，从符号空间自主发现了 **6 个新解析推导及新渐近展开**；
   - **斑马鱼神经回路因果有效连接（`arXiv:2602.04492`）**：无约束搜索容易学出统计捷径，而一旦注入解剖连接先验（wiring diagrams），同一树搜索框架即可自主恢复真实的底层动力学方程与因果连接。
   - 关键启示：当脱离标准预测榜单进入开放科研时，**“设计并随结果反馈迭代评分函数（scoring function）”本身就是人类科学家与 ERA 协同的核心创造环节**（p.38）。
2. **计算与 Token 成本账单（Supp. Note A.5 & Table S1, p.38, 57）**：

![Supplementary Table S1: Computational budget per node](images/supp-table1-compute-cost.png)

*Supplementary Table S1（原文 p.57）：六大基准单搜索节点的平均 LLM Token 消耗与沙盒运行耗时（总成本随树节点数线性增长）。注意 `Integrals` 请求 Token 高达 `224,415` 系因提示中直接嵌入了积分图像；而 `ZAPBench` 单节点即耗 `192.2 min`（~3.2 小时）Tesla T4 GPU，意味着 1,000 节点级搜索对应数千 GPU 小时级吞吐。*

---

## 5. 局限性与阅读批判

### 作者写明的局限与安全考量（Discussion p.11–12, Methods p.16–18, Supp. Notes p.37–38）

1. **强依赖可自动机评分的指标定义**：无现成预测榜单的开放域探索高度依赖领域专家设计并反复打磨评分函数，以防系统只找到迎合代理指标的统计捷径（p.38）。
2. **搜索算力门槛远高于单次采样**：总算力随探索节点线性放大（Table S1）；因预算所限，GIFT-Eval Per-dataset 跳过了 5 个最大数据集（p.18），单细胞仅在 20k 子集搜索导致向 175 万细胞外推时偶发 OOM（Ext. Fig. 1）。
3. **半人工数据集构造规模受限**：38 道病态振荡积分依赖人工逐条核验 LaTeX→SymPy 转换与约束参数，限制了题库扩张速度（p.37）。
4. **前沿模型进步带来的收益收敛与安全外溢**：在单细胞上 `GPT-5` 的 `BoN=1000` 已略超 `ERA N=128`（Table 1）；同时高算力推理加速了专业建模门槛下放，可能带来在公共卫生/高风险领域的误用风险（p.12, p.15）。

### 读的时候要留意的地方（阅读分析，不是原文说法）

1. **“科学突破 vs 工程调优/预训练红利”的对比口径并不总对称**：
   - 在 **DLRSD 遥感分割（Table S14）** 中，ERA 胜出靠的是调用 `segmentation_models_pytorch` 等现成库里强力的 ImageNet 预训练编码器（`SegFormer mit-b1` / `EfficientNet-B7` / `SE-ResNeXt101`）配 `Albumentations` 重增强和 4–8× TTA，而非提出新的分割架构；而被对比的多篇 2021–2025 文献模型（`RE-Net`、`FURSformer`、`MA-UNet`）未必共享同级骨干与多倍 TTA。
   - 在 **GIFT-Eval（Table S12）** 中，排名第一的 `Per-dataset ERA (0.671)` 是对 92 个数据集分别跑 300 轮树搜索独立定制代码（本质是单数据集 AutoML），拿它与跨全集共享一套权重/模型的通用基线（如 `timesfm_2_0_500m 0.680`、`TabPFN-TS 0.692`）同表排座并不完全等价；反倒是仅限 `numpy/pandas/holidays` 的 **`Unified ERA (0.734)`** 更能反映系统自身的泛化算法构造力。
2. **CDC 疫情回测存在“事后定稿数据（vintage leakage）”顺风**：Methods p.17 诚实披露全季回测统一使用 `2025-05-01` 冻结拉取的历史住院数据，忽略了各周真实发布当天的报告延迟与后续校正误差（而 `CovidHub-ensemble` 及参赛方每周波动应对的是未修订实时流数据），因此 `26 vs 29` 的全季优势在严谨实盘前瞻意义上应打一个折扣。
3. **多处关键跃迁仍包含人类环内干预（Human-in-the-loop）**：例如 `GIFT-Eval Unified` 在首轮搜到 `0.82` 后，由研究员手动将搜索空间扩至 10 组配置并显式提示使用 `holidays` 库才跳到 `0.77`（p.18）；单细胞外部想法由人工删掉 1 条不当提案（p.14）；`Table 1` 报的是验证集上 **3 次运行取最大值**而非均值±标准差且未配对报告测试集得分。此外 `Ext. Fig. 1a` 中 `TabVI` / `mnnCorrect` 在 20k 验证集选出的最优 replicate 恰为全量测试集最差的一轮，说明**缺少运行时内存/耗时惩罚项与跨规模泛化验证机制**仍会导致选优错配。
4. **极简记忆机制的上限**：与后来同源系统（如 `AlphaEvolve` 的 MAP-Elites+岛屿库、`RRSI` 的七项防过拟合正则、`SIM` 的跨阶段根因记忆）相比，ERA 的 `PUCT` 在每次扩展时仅把单个父节点源码和标量分数喂给 LLM，不显式沉淀失败教训账本，因此在面对无现成文献可抄的全新开放问题时，搜索效率高度依赖 `300–2000` 次暴力试错与强初始思路输入。

---

## 与 Agent 主线的关系

| 关联论文 | 定位与核心联系 |
|---|---|
| [FunSearch](../%5BNature%202024%5D%20FunSearch%20%28DeepMind%29%20%E2%AD%90/) / [AlphaEvolve](../%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) | 同出 Google 系“LLM + 自动化代码搜索”；`FunSearch`/`AlphaEvolve` 偏重无外部文献探索的数学与算子/调度核“大海捞针”（依靠岛屿+MAP-Elites+diff），`ERA` 则是首篇在 *Nature* 正刊系统论证 **Flat UCB（PUCT）+ 外部文献摘要/两两重组** 解决多学科实证科学软件的代表作 |
| [ShinkaEvolve](../%5BICLR%202026%5D%20ShinkaEvolve%20%28Sakana%20AI%29%20%E2%9C%85%E2%AD%90/) | 开源代码演化框架；用新颖度拒绝采样 + Bandit 选模型压低采样成本，思路上与 ERA 的单节点成本优化（Table S1）互补 |
| [DGM](../%5BArxiv%202505.22954%5D%20DGM%20%28Sakana%20AI%29%20%E2%AD%90/) / [AutoHarness](../%5BArxiv%202603.03329%5D%20AutoHarness%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) / [Meta-Harness](../%5BArxiv%202603.28052%5D%20Meta-Harness%20%28Stanford%29%20%E2%AD%90/) / [RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/) / [SIM](../%5BArxiv%202611.18856%5D%20SIM%20%28Google%20Cloud-DeepMind%29%20%E2%9C%85%E2%AD%90/) | `ERA` 优化的是**面向科学任务的求解软件代码本身**（底层 LLM 提示模板固定）；而 `Meta-Harness` / `RRSI` / `SIM` 进一步把优化对象上移到**外层 Agent Harness 代码、防过拟合正则化与跨迁移自改进记忆**；[RSI-Opt](../%5BArxiv%202610.32026%5D%20RSI-Opt/) 则将演化扩展到优化器自身手册与 PDE 训练节拍 |
| [InsightPro](../../Harness/%5BArxiv%202611.40962%5D%20InsightPro%20%28%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) / [Biomni](../../Domain-Agent/Bio-Science/%5BScience%202026%5D%20Biomni%20%28Stanford-Harvard%29%20%E2%9C%85%E2%AD%90/) | 同样关注科学文献知识与领域工具调用；`InsightPro` 侧重离线浓缩百万篇 AI 文献成研究构想图谱，`Biomni` 侧重生物医学工具调用代理，而 `ERA` 把文献摘要与 Deep Research 假说直接送入闭环可执行的树搜索写实证软件 |
| [NatureBench](../../Domain-Agent/Bio-Science/%5BArxiv%202606.24530%5D%20NatureBench%20%28%E6%B8%85%E5%8D%8E-Harvard%29%20%E2%9C%85%E2%AD%90/) | 可视作评测 ERA 这类科学编码 Agent 的“抗捷径与防泄漏”标准化标尺：用算法-$A$ 边界防火墙与 `Base vs Reproduce` 双模校准测出真实超越 *Nature* 子刊 SOTA 的能力边界 |

---

## BibTeX

### 正式发表版（*Nature* 2026，核自 Crossref `10.1038/s41586-026-10658-6`）

```bibtex
@article{aygun2026aihelpscientists,
  title={An {AI} system to help scientists write expert-level empirical software},
  author={Ayg{\"u}n, Eser and Belyaeva, Anastasiya and Comanici, Gheorghe and Coram, Marc and Cui, Hao and Garrison, Jake and Johnston, Renee and Kast, Anton and McLean, Cory Y. and Norgaard, Peter and Shamsi, Zahra and Smalling, David and Thompson, James and Venugopalan, Subhashini and Williams, Brian P. and He, Chujun and Martinson, Sarah and Plomecka, Martyna and Wei, Lai and Zhou, Yuchen and Zhu, Qian-Ze and Abraham, Matthew and Brand, Erica and Bulanova, Anna and Cardille, Jeffrey A. and Co, Chris and Ellsworth, Scott and Joseph, Grace and Kane, Malcolm and Krueger, Ryan and Kartiwa, Johan and Liebling, Dan and Lueckmann, Jan-Matthis and Raccuglia, Paul and Wang, Xuefei Julie and Chou, Katherine and Manyika, James and Matias, Yossi and Platt, John C. and Dorfman, Lizzie and Mourad, Shibl and Brenner, Michael P.},
  journal={Nature},
  volume={654},
  number={8120},
  pages={909--916},
  year={2026},
  month={may},
  publisher={Springer Science and Business Media LLC},
  issn={1476-4687},
  doi={10.1038/s41586-026-10658-6},
  url={https://doi.org/10.1038/s41586-026-10658-6}
}
```

### 预印本（arXiv `2509.06503v3`，含 78 页完整附录与补充图表；已修正 arXiv API 元数据中 `Renee Johnston`/`Anton Kast` 连写及 `Xuefei Julie Wang` 拆分错误）

```bibtex
@misc{aygun2026aihelpscientists_arxiv,
  title={An {AI} system to help scientists write expert-level empirical software},
  author={Ayg{\"u}n, Eser and Belyaeva, Anastasiya and Comanici, Gheorghe and Coram, Marc and Cui, Hao and Garrison, Jake and Johnston, Renee and Kast, Anton and McLean, Cory Y. and Norgaard, Peter and Shamsi, Zahra and Smalling, David and Thompson, James and Venugopalan, Subhashini and Williams, Brian P. and He, Chujun and Martinson, Sarah and Plomecka, Martyna and Wei, Lai and Zhou, Yuchen and Zhu, Qian-Ze and Abraham, Matthew and Brand, Erica and Bulanova, Anna and Cardille, Jeffrey A. and Co, Chris and Ellsworth, Scott and Joseph, Grace and Kane, Malcolm and Krueger, Ryan and Kartiwa, Johan and Liebling, Dan and Lueckmann, Jan-Matthis and Raccuglia, Paul and Wang, Xuefei Julie and Chou, Katherine and Manyika, James and Matias, Yossi and Platt, John C. and Dorfman, Lizzie and Mourad, Shibl and Brenner, Michael P.},
  year={2026},
  eprint={2509.06503},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2509.06503}
}
```
