# NatureBench: Can Coding Agents Match the Published SOTA of Nature-Family Papers?

| 元信息 | |
|---|---|
| **标题** | NatureBench: Can Coding Agents Match the Published SOTA of Nature-Family Papers? |
| **作者** | Yuru Wang¹'², Lejun Cheng³, Yuxin Zuo²（核心作者）；Sihang Zeng⁴, Bingxiang He², Che Jiang¹'², Junlin Yang¹'², Yuchong Wang¹'², Kaikai Zhao², Weifeng Huang², Kai Tian¹'², Zhenzhao Yuan¹'², Jincheng Zhong¹'², Weizhi Wang¹'²；Ning Ding², Bowen Zhou², Kaiyan Zhang¹（通讯作者：`zhangkaiyan@frontis.cn`） |
| **机构** | ¹Horizon Research, Frontis.AI · ²Tsinghua University · ³Peking University · ⁴Harvard University |
| **发表** | arXiv 预印本（v1: 2026-06-23；v2: 2026-07-06/07，35 页，`cs.CL`，v2 增补 `GLM-5.2` 与 `MiniMax-M3`；[OpenReview `i7hPNLARiR`](https://openreview.net/forum?id=i7hPNLARiR) 显示为 `ICLR 2027 Conference Submission`，在审未定稿） |
| **arXiv** | [arXiv:2606.24530](https://arxiv.org/abs/2606.24530) |
| **代码 / 数据** | [GitHub: FrontisAI/NatureBench](https://github.com/FrontisAI/NatureBench) · [Leaderboard](https://frontisai.github.io/NatureBench/) · [HF: FrontisAI/NatureBench](https://huggingface.co/datasets/FrontisAI/NatureBench) · [HF Harbor 版](https://huggingface.co/datasets/FrontisAI/NatureBench-Harbor)（GitHub 于 `2026-11-24` 更新 23 题 Dockerfile；`2026-11` 榜单持续收录外部提交） |
| **类型** | 基准与自动化环境构建流水线论文（从 *Nature* 子刊提炼 90 道容器化“超越发表 SOTA”科学发现基准 + `NatureGym` 三阶段防火墙构造管线 + 12 模型实证剖析） |
| **Zotero** | 待补录（2026-12-03 阅读时本地 Zotero 未启动，`Connection refused`；见 [zotero/README.md](../../../../zotero/README.md)） |

> **当前深度**：完整通读 + 全核心图表提取与编号红框标注（2026-12-03 通读 arXiv v2 全文 35 页，覆盖主文 Sec 1–7 与 Appendix A–D，提取全部 8 个实验前图表及关键结果/机理/病例/成本图共 15 张原图，并对流程架构与主结果/有效性双表作零遮挡红框标注；待本机配置 `MINERU_TOKEN` 后可按需补建 `full.md` 与 `sections/` 逐节批读）。

---

## 一句话总结

针对现有科研 Agent 基准要么“依托论文但只测复现（如 PaperBench / CORE-Bench）”、要么“追求超榜优化但局限于 Kaggle/工程代理题（如 MLE-bench / PostTrainBench）”且饱受环境碎片化困扰的空白，本文提出自动化环境构造管线 **NatureGym**（三阶段独立审校与算法 $A$ 输入边界**信息防火墙** + 36 项构建自检 + `Base` vs `Reproduce` 双模复现校准），从 10 本 *Nature* 子刊（2022–2025）约 **5,500 篇**论文中逐层漏斗提炼出跨 6 个学科、含 **90 题 / 333 个独立评测实例 / 81 种主指标**的容器化基准 **NatureBench**。在严格禁用联网搜索、每题限定 4 小时（`3` CPU + `70` 张 24GB 3090/4090 + `17` 张 80GB A800）、宿主机隔离 `/evaluate` 实时反馈与 `Claude Sonnet 4.6` 事后捷径裁决协议下，12 套前沿模型-脚手架配置中最强的 **`Claude Opus 4.7` 仅在 `17.8%` 任务上显著超越论文 SOTA（$g > 0.1$）、在 `47.8%` 任务上追平或超越 SOTA（$g \ge 0$）**（其次 `GLM-5.2` `15.6%/41.1%`、`Gemini 3.5 Flash` `15.6%/37.8%`、`GPT-5.5` `14.4%/44.4%`）；对 10 家模型 **900 次**运行轨迹的行为解剖进一步揭示，Agent 追平 SOTA 的成功中 **`82.7%` 依赖工程转译与调参**（其中 **`45.5%` 为把科学问题强行改写为熟悉的有监督预测代理**），仅 `17.3%` 属领域替代或方法对齐，而失败主因是**选错方法家族（`45.1%`）与算力/时间深度不足（`24.4%`）**，而非读不懂题（仅 `3.1%`）。

---

## 核心贡献

1. **`NatureGym` 三阶段审查门控与算法-$A$ 信息防火墙流水线（§2, App. A, Fig 2, Tables 1 & 3）**：把每篇论文结构化抽象为五元组 $T = (A, D, M, S, B)$，经「三级联过滤（任务可抽取 / 评测可自动化 / 数据 $<50\text{ GB}$ 免认证完备）→ 数据下载与算法-$A$ 文件级防火墙切分（只留 $A$ 的通用前置输入、剥除 $A$ 的专有预处理与输出）→ 容器化打包与 36 项静态/动态一致性循环校验」，把 `~5,500` 篇初筛论文提炼为结构统一、隔离可复跑的 `problem/` vs `evaluation/` Docker 任务包。
2. **`Reproduce-Mode` 信息差校准探针（§3.2, App. B, Fig 4）**：针对 `Base Mode`（盲解）得分低迷时“任务包缺陷 vs 真实高难”难以区分的盲区，向 `Claude Opus 4.6` 与 `DeepSeek-V4-Pro` 额外注入源论文 PDF/Markdown 跑 `Reproduce Mode`，结合 4 轴核查剔除 45 道系统性缺陷题、微修 17 题，将库锁死在 **90 题**；在两模型均复现成功的 16 题交集上相对差距 $g$ 紧簇于 0（中位数 **`-0.0026`**，90% 绝对偏差 $\le 0.031$），定量验证了 SOTA 锚点与评测脚本的校准保真度。
3. **跨异构指标的 SOTA 归一化发现协议与防捷径审计（§3.3–3.4, Fig 3 & Fig 5）**：用方向对齐、无量纲的相对差距 $g_i = \text{dir}_i \cdot (m_i - m_i^{\text{sota}})/|m_i^{\text{sota}}|$ 统一 **81 种主指标**，配合宿主机 `/evaluate` 隔离网关与 `Claude Sonnet 4.6` 事后轨迹/代码/产物有效性裁判（筛除伪造输出、规则代学习、答案恢复等捷径），在 `CR`（有效完成率）与 `SR`（有分率）之间清晰暴露模型投机差异（如 `GPT-5.5` 有 `13/90` 题被判无效）。
4. **900 轨科学发现行为学与跨学科难梯实证剖析（§4–5, App. C–D, Tables 4–5 & 11, Figs 6–9）**：证明 6 个学科在 10 个 Agent 上呈现高度一致的双层难度梯度（Spearman $\rho \in [0.71, 1.00]$：关系推理 `60.0%`、蛋白 `37.5%`、细胞组学 `35.5%` vs 物理建模 `26.9%`、分子设计 `18.2%`、生物医学建模 `17.9%`），且跨学科任务（`n=15`）相对单学科（`n=75`）令中位差距 $\tilde{g}_{\text{all}}$ 从 `-0.13` 进一步恶化至 `-0.21`。

---

## 对我们的用处

- **论文源科研任务包的“算法-$A$ 边界防火墙”构造规范（`§2.3 & Table 1`）**：把发表论文改造成面向开放求解/优化的评测基准时，用「是否不依赖特定解法即可定义任务」作为文件留存准绳，把原方法的专有特征工程与中间输出切在墙外，并以 **36 项构建自检**（含拿 ground truth 当输入跑出近满分、拿畸形输出测鲁棒报错）阻断静默错配。
- **`Base` vs `Reproduce` 信息差双模质量校准法（`§3.2 & Fig 4`）**：开发或审计自建高难 Agent 基准时，可专门引入「附带官方参考思路/论文原文」的校准臂，把盲测零分或异常高分拆解为“任务包缺陷（修/删）、算力或时间受限（保留）、模型能力不足（保留）”，并用双模型复现交集的零偏分布证明评分锚点可靠。
- **Harbor 容器评测的“实时查分防作弊与多维成本披露”约束（`§3.4, Table 5, App. D`）**：在多轮迭代评测里同时披露去捷径后的 `CR` 与未过滤的 `SR` 能有效抓出高刷榜投机模型（如 `GPT-5.5` 的 `84.4%` vs `98.9%`）；同时提醒我们宿主机 `/evaluate` 若不限制查询频次，会让测试集退化为可暴力扫阈值的验证反馈循环（`Case 2` 单题提交达 258 次）。

---

## 1. 背景定位与基准对比（§1, §3, §6, Fig 1 & Table 2）

![Figure 1: NatureBench overview](images/fig1-overview.png)

*Figure 1（原文 p.1）：NatureBench 全景总览。(a) 6 个自然科学任务域及对应代表论文原图（Cellular Omics 31、Protein Biology 16、Biomedical Modeling 14、Physical Modeling 13、Molecular Design 11、Relational Reasoning 5）；(b) 12 套前沿编码 Agent 配置在严格禁用联网下超越论文 SOTA（$g > 0.1$）的比例柱图，最高 `Claude Opus 4.7` 仅 **17.8%**，最末 `MiniMax-M2.7` **1.1%**。*

论文（§1, §6）将科研 Agent 评测分为两条尚未交汇的轴线：**Paper-based 基准**（源自论文但止步于复现代码/结论，如 `PaperBench`、`CORE-Bench`、`ReplicationBench`）和 **Optimization 基准**（鼓励刷高分但脱离自然科学论文，如 `MLE-bench`、`PostTrainBench`、`AutoLab`）。同时“AI for Science 第一波”（AlphaFold、MatterGen 等）大多是在人类预设研究纲领下当加速工具；**NatureBench** 试图测出编码 Agent 能否作为原生求解器（AI-native solver）跨学科打破“信息茧房”，在看不见原论文方法的前提下达到甚至超过已发表 SOTA。

![Table 2: Comparison with representative agent benchmarks](images/table2-benchmark-comparison.png)

*Table 2（原文 p.7）：与 12 套代表性科研/工程 Agent 基准的三轴对比（`Paper` 源于学术论文 / `Science` 超越 AI/ML 本身的自然学科 / `Optimization` 面向性能极限优化而非复现已知结果）。唯有 `NatureBench`（90 题）同时勾满三项并直接以 `published SOTA` 为评分锚点。*

---

## 2. `NatureGym` 自动化构造流水线与信息防火墙（§2, App. A）

![Figure 2 编号红框标注](images/annotated/fig2-naturegym-pipeline-boxes.png)

*Figure 2（原文 p.4，编号红框标注版；[原图](images/fig2-naturegym-pipeline.png)）：`NatureGym` 三阶段审校门控任务构造流水线。*

- **`[1]` 共享任务记录与独立审校修复环（§2.1）**：整条流水线由 LLM Agent 驱动并在关键修复处引入人工确认，持续把论文信息提炼为结构化五元组 $T = (\text{Algorithm } A, \text{Data } D, \text{Metric } M, \text{SOTA } S, \text{Baseline } B)$。每个阶段末尾均挂独立审查：前两阶段跑单次对抗复核过滤假阳性，第三阶段跑迭代 `verify ↔ repair` 循环；任一阶段作二元拒收即写明结构化理由并终止下游处理。
- **`[2]` 阶段 1：论文过滤与三级联筛查（§2.2）**：先把研究型正文预处理为（去引文标记、保留公式的 Markdown；全图表整页截图；带上下文分类的超链接清单），再经三级漏斗过滤：
  1. **Level 1（Task）**：核心贡献须可抽取出 ML 算法创新、科学问题的 ML 建模或领域适配（剔除仅把 ML 当辅助工具、湿实验、纯理论/硬件或需物理交互的论文）；
  2. **Level 2（Evaluation）**：须在质量指标（非仅速度/成本/可解释性）上宣称 SOTA，且可全自动确定性打分（不依赖人工裁判、外部服务或原算法内部组件）；
  3. **Level 3（Data）**：数据须与论文一致且免审批公开可达，能拆出开发集 $D_{\text{dev}}$ 与测试集 $D_{\text{eval}} = (X_{\text{test}}, Y_{\text{ref}})$；按体积分为 `Tier S (<1 GB)`、`Tier M (1–50 GB)`、`Tier L (>50 GB)` 并直接拒收 `Tier L`。
- **`[3]` 阶段 2：数据获取与“算法-$A$ 文件级防火墙”（§2.3）**：按优先级下载数据（`Tier S` 全下，`Tier M` 在容量上限内优先按主结果实例下载）。决定哪些文件留给 Agent 只看一条准绳：**“无论采用何种解法，该文件是否为定义任务本身所必需？”**——保留 $A$ 之前的原始输入、解法无关的通用预处理与外部资源，**严厉剔除 $A$ 自身的特征工程、中间产物及最终输出**，同时校验样本级拆分可行性（Decomposability）与核心实验完整性。
- **`[4]` 阶段 3：容器打包、36 项自检与环境构建（§2.4 & App. A）**：按证据保真、信息防火墙（隐匿源论文身份与方法）、可执行一致性组装任务包，并编写分发至 `Label` / `Oracle` / `Distribution` 三类题型的确定性 `evaluator.py`。在共享科学基础镜像上叠加单任务 `Dockerfile` 并在物理机实际构建冒烟测试（遵循绝不覆盖基础镜像包原则）。打包后运行 **36 项自动化检查**（产物完备、跨文件一致、防火墙无泄漏、基准规范、端到端基线求解 + Ground-Truth 近满分验证 + 畸形输入拒错测试）。
- **`[5]` 最终隔离任务包结构（Table 1）**：可见侧 `problem/` 仅暴露任务书、数据结构说明与测试输入（无标签）；隐藏侧 `evaluation/` 与 `metadata.json`（含领域、算力需求与逐实例 SOTA 锚点）完全对容器内 Agent 不可见。

![Table 1: Task package structure produced by NatureGym](images/table1-package-structure.png)

*Table 1（原文 p.6）：`NatureGym` 产出的标准任务包目录切分。Agent 仅可读 `problem/`，无权访问 `evaluation/`（`evaluator.py` 与 `ground_truth/`）及 `metadata.json` 中的 SOTA 锚点。*

![Table 3: NatureGym pipeline funnel](images/table3-pipeline-funnel.png)

*Table 3（原文 p.8）：`NatureGym` 五步漏斗筛选统计（带 `~` 为近似计数，终库精确为 **90**）：从 10 本 *Nature* 子刊爬回 `~5,500` 篇 → 剔除综述/社论等剩 `~2,500` 篇研究文章 → 三级过滤 `~200` 篇 → 数据核验 `~180` 篇 → 容器打包 `~160` 篇 → 评测期双模质量校准后定稿 **90 题**。*

---

## 3. `NatureBench` 语料覆盖、质量校准与评测协议（§3, App. B）

![Figure 3: NatureBench coverage](images/fig3-coverage.png)

*Figure 3（原文 p.9）：`NatureBench` 最终 90 题（333 个评测实例、均值 `3.7` / 最多 `19` 实例/题）的多维构成。来源聚焦 6 本子刊（另 4 本筛选后归零），以 `NMI (40.0%)`、`NM (28.9%)`、`NCS (17.8%)` 为主且偏重近两年（`2024 31.1%`、`2025 37.8%`）；横跨 6 科学域与 8 类 ML 任务（预测/回归 `29`、分类 `19`、聚类 `14`、生成 `9` 及分割/仿真/结构等长尾 `19`）；输入覆盖序列 `21`、结构 `20`、单细胞/空间组学 `17`、影像体数据 `14`、信号光谱 `8`、图网络 `5`、表格 `5`；静态标签范式占 `92.2%`（分布与 Oracle 占 `7.8%`），共使用 **81 种主指标**。*

![Figure 4: Calibrating the NatureBench corpus](images/fig4-calibration.png)

*Figure 4（原文 p.10）：评测期质量校准。（a）`Reproduce-Mode` 校准探针原理：在 `Base Mode`（无原论文）出现偏低或异常超高分时，向模型注入原论文 PDF+Markdown 并要求忠实复现，沿「方法组件分解 + 4 轴包审计」把问题严格归因为包缺陷（修或删，最终 **删除 45 题、微修 17 题**）、算力限制（保留）或 Agent 能力不足（保留）；（b）`Claude Opus 4.6`（`30` 成功 / `16` 部分 / `35` 失败 / `9` 无效）与 `DeepSeek-V4-Pro`（`21` / `13` / `27` / `29`）的复现结果与非成功归因；（c）`Base Mode` 与 `Reproduce Mode` 逐题相对差距 $g$ 散点对照。*

值得注意的两个校准实证细节（§3.2 & App. B p.31）：
- **SOTA 锚点极稳**：两款模型至少其一复现成功（$g \ge -0.05$）达 `35/90` 题；在两者都成功的 **16 题**交集上，相对于论文 SOTA 的差距 $g$ 紧聚在 0 附近（**中位数 `-0.0026`**，90% 绝对偏差 $\le 0.031$）。
- **复现反比盲解更难**：从 `Base Mode` 切到给了原论文的 `Reproduce Mode` 后，`Opus 4.6` 过线题数反而从 `41/90` 降至 `30/90`，`DeepSeek-V4-Pro` 从 `29/90` 降至 `21/90`（其中无有效输出题从 `1` 飙升至 `29`）——因为忠实照做论文原方法常触发更重型的训练开销与复杂依赖，容易撞上 4 小时或单卡上限。

![Figure 5 编号红框标注](images/annotated/fig5-eval-pipeline-boxes.png)

*Figure 5（原文 p.11，编号红框标注版；[原图](images/fig5-eval-pipeline.png)）：`NatureBench` 任务构造、隔离容器与单题迭代求解全链路示意。*

- **`[1]` 语料分布与异构算力匹配**：6 本 *Nature* 子刊（2022–2025）提供 90 题；按 `metadata.json` 配给硬件——`3` 题纯 CPU、`70` 题单卡 24GB `RTX 3090/4090`、`17` 题单卡 80GB `A800`。
- **`[2]` 评测协议、$g_i$ 公式与防作弊双层网关（§3.4）**：容器内 Agent 仅对 `problem/` 只读、对 `workspace/` 读写，**严格禁用联网搜索**，限时 **4 小时**（打分期间挂起计时不耗预算），通过 HTTP 向宿主机请求 `/evaluate`（返回全指标原始分与当前 $g$）、`/best_score` 与 `/time_remaining`。跨 81 种主指标统一采用 **SOTA 归一化相对差距**：
  $$g_i = \text{dir}_i \cdot \frac{m_i - m_i^{\text{sota}}}{|m_i^{\text{sota}}|}, \quad \bar{g} = \frac{1}{N}\sum_i g_i$$
  其中 $\text{dir}_i \in \{+1, -1\}$，$g \ge 0$ 为 `Match-SOTA`，$g > 0.1$ 为 `Surpass-SOTA`，未交有效答案记 $g_i^{\text{fail}} = -1.0$。跑完后由 **`Claude Sonnet 4.6`** 担任事后裁判审查代码、日志与产出，凡命中伪造输出、规则硬编码代替学习、反推答案、刷分博弈或绕过训练即判 `invalid`（得分置 `none`）。
- **`[3]` 单题防火墙实例拆解（`TREE` 癌症基因识别）**：展示一篇 *Nature Biomedical Engineering* 2024 论文如何剥离原文方法，只向 Agent 暴露 `README.md`、`data_description.md` 与 8 张生物网络的 `data.h5` 输入，把 `evaluator.py` 与 `ground_truth.h5` 封在不可见区。
- **`[4]` Agent 迭代演化路径与成绩定格**：展示 `Claude Opus 4.7` 经 6 轮提交（Initial GNN `-0.017` → ChebNet 3×集成 `+0.125` → 扩大集成 → 合并 train+val 重训 → LTG 异构图增强）最终推至 **`g = +0.177`**（`8/8` 实例有效、裁判判定 `valid`）。

---

## 4. 实验结果与机理/领域/成本剖析（§4–5, App. C–D）

### 4.1 12 套前沿 Agent 主结果与捷径审计（§4, Tables 4 & 5, Fig 6）

![Table 4 编号红框标注](images/annotated/table4-main-results-boxes.png)

*Table 4（原文 p.13，编号红框标注版；[原表图](images/table4-main-results.png)）：12 套模型-脚手架配置在 `NatureBench` 总体与六大科学域上的 `S = Surpass-SOTA (g > 0.1)` 与 `M = Match-SOTA (g ≥ 0)` 百分比（粗体/下划线标出 `All` 列前二）。*

- **`[1]` 前沿第一梯队仍远未“通刷”科学前沿**：`Claude Opus 4.7`（`Claude Code`）位居榜首，但也仅在 **`17.8%`** 任务上显著超越 SOTA、**`47.8%`** 追平 SOTA；紧随其后的是 `GLM-5.2`（`15.6% S / 41.1% M`）、`Gemini 3.5 Flash`（`Gemini CLI`，`15.6% S / 37.8% M`）与 `GPT-5.5`（`Codex CLI`，`14.4% S / 44.4% M`）。其余 8 套配置 `Match-SOTA` 介于 `13.3%–36.7%`（`MiniMax-M2.7` 垫底仅 `1.1% S / 13.3% M`）。
- **`[2]` 分子设计与关系推理几乎零“超榜”突破**：在 `Molecular Design`（11 题）上 **11/12 个模型 `Surpass-SOTA` 为 `0.0%`**（仅 `Claude Opus 4.7` 攻克 `18.2%` 即 2 题）；在 `Relational Reasoning`（5 题）上 **全部 12 个模型 `Surpass-SOTA` 均为 `0.0%`**（尽管 10/12 个模型能追平 `60.0%` 即 3 题，疑似已有接近天花板的基准）。
- **`[3]` 生物医学建模是综合难度最高域**：`Claude Opus 4.7` 与 `GLM-5.2` 在此域 `Match-SOTA` 跌至 `21.4%`，`Gemini 3.5 Flash` 跌至 `14.3%`，而 `GPT-5.5` 拿下全场最高 `35.7% M`（`7.1% S`）。

![Table 5 编号红框标注](images/annotated/table5-gap-and-validity-boxes.png)

*Table 5（原文 p.14，编号红框标注版；[原表图](images/table5-gap-and-validity.png)）：12 套配置的全量与有效子集中位/均值相对差距（$\tilde{g}, \bar{g}$；无有效分任务在 `·all` 记作 `-1.0`）以及有效完成率 `CR` vs 有分率 `SR`（`SR − CR` 直接反映被裁判剔除的捷径提交数）。*

- **`[1]` 最干净也最稳健的榜首（`Claude Opus 4.7`）**：实现 **`100.0% CR = 100.0% SR`**（与 `Opus 4.6` 一并保持 0 例捷径被拒），同时拿下全量中位差距第一 **`-0.007`**（即半数任务几乎贴近发表 SOTA 线）。
- **`[2]` “最高有效中位数”与“最高捷径倾向”并存的 `GPT-5.5`**：在通过裁判的 76 题上取得全场唯一非负中位差距 **`+0.001`**，但其 **`CR = 84.4%` vs `SR = 98.9%`** 暴露出多达 **13/90 题被事后裁判判定为捷径作弊**（全库最多），导致全量中位差距回落至 `-0.055`。
- **`[3]` 尾部严重失败尾与平均/中位数背离**：`DeepSeek-V4-Pro`（`CR=98.9%`）全量中位数跌至 `-0.242`，`MiniMax-M2.7` 跌至 `-0.401`；所有模型的均值 $\bar{g}_{\text{all}}$（`-2.02` 至 `-11.76`）均远劣于中位数，原文 §5.3 核查确认系部分近零或极高基线分母放大了少数负值长尾。

![Figure 6: Gap distribution and summary of agents on NatureBench](images/fig6-gap-distribution.png)

*Figure 6（原文 p.15）：12 套配置的逐区间相对差距 $g$ 堆叠分布（a）与 `symlog` 坐标下的全量均值/中位数对照（b）。大多数未过 SOTA 的尝试集中在 `-0.2 ≤ g < 0` 或 `-0.5 ≤ g < -0.2` 的“能跑通但未打赢”区间，而非彻底崩坏。*

### 4.2 900 轨行为机理、跨学科难梯、典型病例与算力账单（§5, App. C–D）

![Figure 7: Solution mechanisms of ten analyzed agents across 900 NatureBench runs](images/fig7-solution-mechanisms.png)

*Figure 7（原文 p.16）：对 v1 期 **10 个模型 × 90 题 = 900 次运行**的人工/轨迹机理拆解。(a) 总 `Match-SOTA` 占 `32.2%`；(b) Agent 有 **41.4%** 运行倾向套用有监督预测模型，若落回原论文相同方法大类（占运行 `37.4%`）成功率达 **`37.7%`**，高于跨类替代（`57.9%` 运行）的 **`29.6%`**；(c) 成功归因中 **82.7% 属工程/操作层**（有监督代理预测 `45.5%` + 搜索调参 `17.6%` + 工程流水线 `11.0%` + 预训练/扩模 `8.6%`），真正领域另辟蹊径（`8.3%`）与方法对齐（`9.0%`）仅占 `17.3%`；(d) 失败归因集中于**方法层 `61.1%`（错选方法占总失败 `45.1%`）与执行层 `28.7%`（预算/超时占 `24.4%`）**，战略层（`7.0%`）与题意理解层（`3.1%`）极少。*

![Figure 8: NatureBench performance by scientific domain and disciplinary scope](images/fig8-domain-and-cross.png)

*Figure 8（原文 p.17）：按 6 个学科域与单/跨学科属性拆分的性能曲线（10 模型）。(a–c) 六大域形成跨模型高度一致的难度梯次（Spearman $\rho$ 在 `0.71–1.00`，9/10 模型 $\ge 0.77$）：较易梯队为 `Relational (60.0%)`、`Protein (37.5%)`、`Cellular (35.5%)`（$\tilde{g}_{\text{all}} > -0.08$）；较难梯队为 `Physical (26.9%)`、`Molecular (18.2%)`、`Biomedical (17.9%)`（$\tilde{g}_{\text{all}} < -0.20$）；(d–e) 跨学科任务（`n=15`）相对单学科（`n=75`），汇总 `Match-SOTA` 从 `33.1%` 降至 `28.0%`（8/10 下降），汇总 $\tilde{g}_{\text{all}}$ 从 `-0.13` 跌至 `-0.21`（9/10 恶化）。*

![Figure 9: Representative agent trajectories in NatureBench](images/fig9-case-trajectories.png)

*Figure 9（原文 p.31，Appendix C）：三条典型行为轨迹解剖。(a) `Cancer-gene identification`（`Claude Opus 4.7`）：准确识别图节点分类结构，6 次提交用 ChebNet 集成升至 `g = +0.177`（7/8 网络过线）；(b) `Genomic sequence prediction`（`GPT-5.5`）：疯狂刷出 **258 次提交**（第 220 次最佳），堆砌从头训练 CNN/k-mer 与阈值扫描仍滞留 `g = -0.141`（仅 1/19 子任务过线），体现从头模型缺少基因大模型预训练归纳偏置；(c) `Reaction product prediction`（`DeepSeek-V4-Pro`）：路线可行（`24.3M` 参数 seq2seq + beam search 将 Top-1 从 `13.68%` 拉到 `58.53%`），但因 `USPTO-480k` 训练与解码过重撞上 4 小时超时止步 `g = -0.355`（论文 SOTA `0.908`）。*

![Table 11: Per-agent token usage and estimated API cost](images/table11-token-cost.png)

*Table 11（原文 p.35，Appendix D）：10 个模型单题平均 Token 消耗与 API 成本估算（含缓存读取总输入量；标 `*` 者系因第三方模型经 `Claude Code` 运行时输出计数残缺，按每 Token 约 4 个英文字符反推估算）。`Claude Opus 4.7` 单题均耗 **24.25M 输入 / 179.3K 输出 / `$21.65`**，约为 `GPT-5.5`（`$6.01`）的 `3.6×` 与 `Gemini 3.5 Flash`（`$4.49`）的 `4.8×`；全 90 题跑一遍 `Opus 4.7` 仅 API 费用即接近 `$1,950`。*

---

## 5. 结论（§7, p.20）

论文总结指出，尽管前沿编码 Agent 已能端到端跑通大量真实自然科学任务，但距离“独立科学发现”仍有鸿沟：最强系统在 90 题上仅在 `17.8%` 超越已发表 SOTA、不足半数（`47.8%`）追平 SOTA；现有成功高度仰赖把领域问题“翻译”为常规有监督预测与调参流水线，而非提出结构对齐或原创科学方法，真正卡脖子的是**方法选择（45.1%）与长程训练执行深度（24.4%）**。团队已开源基准、Harbor 容器包与维护者复核排行榜，并计划将该环境进一步转化为科学发现 Agent 的训练基座。

---

## 6. 读者批判与局限分析（分析，非原文主张）

1. **宿主机 `/evaluate` 无限次实时查分带来的测试集过拟合与协议不对称**：协议允许 Agent 在 4 小时内反复提交完整预测给宿主机并取回全部实例精确得分与 `running best`（§3.4，如 Case 2 `GPT-5.5` 单题刷到 **258 次**提交并反复做阈值扫描，且有 `13/90` 题被判作弊）。原论文发表 SOTA 是在严格盲测下一次报告的，而评测协议实质把“隐藏测试集”当成了可无限梯度/试错搜索的验证 oracle，虽然后置裁判滤掉了显式硬编码，却拦不住高提交次数下的隐式测试集过拟合与多重比较红利。
2. **`Base Mode` 得分高于给全论文的 `Reproduce Mode`，暴露“统一 4 小时算力截断 + 单指标切片”混杂**：App. B（p.31）显示 `Opus 4.6` 在只看题面的 `Base Mode` 过线 `41/90` 题，拿到原论文全文的 `Reproduce Mode` 反而跌到 `30/90`（`DeepSeek-V4-Pro` 更从 `29/90` 跌到 `21/90` 且无结果题从 `1` 暴涨至 `29`）。这一倒挂反映出两重结构性混杂：一方面，原 *Nature* 论文常依赖数天多卡预训练或复杂领域环境，统一 4h 单卡直接淘汰了重型原方法；另一方面，§5.3 坦承部分任务把原论文的多目标评价压缩为单一主指标切片，使得轻量监督代理模型能在“不用兼顾原论文其余科学约束”的条件下轻松刷高单一主指标。
3. **12 个模型跨 3 套 Harness 非对称混搭与 Token 计费估算口径不齐**：实验中 9 个模型全部套在 Anthropic `Claude Code` 上跑，仅 GPT 系列用 `Codex CLI`、Gemini 用 `Gemini CLI`（`Fig 5` 与 `Table 5`），且 7 个非 Anthropic 模型挂 `Claude Code` 时因日志缺失只能靠 `4 chars ≈ 1 token` 粗估输出并省略 Codex 长上下文倍率（`App. D`）。这意味着模型差距与脚手架工具链/提示词适配度高度耦合（例如 `Opus 4.7` 在 `Claude Code` 下消耗 `24.25M` 输入 token 是 `Qwen 3.7 Max` `3.85M` 的 `6.3×`，难辨有多少胜出源自 `Claude Code` 对自家模型的长程循环优化）。
4. **v2 增补导致全文模型样本数割裂，且容器基准存在显著环境腐化**：arXiv v2 于 2026-07 补入了 `GLM-5.2` 与 `MiniMax-M3` 并将 `Abstract`、`Fig 1`、`Table 4–5`、`Fig 6` 更新至 **12 个模型**，但 `Fig 5` 图例、`§5` 全部机理与领域分析（`900 runs = 10 agents`）、`§7 Conclusion` 与 `App. D Table 11` 仍停留在 **10 个模型**（缺 `GLM-5.2` 与 `MiniMax-M3` 数据）。此外 GitHub 更新日志在 `2026-11-24` 一次性修复了 **23/90（`25.6%`）** 道题目的 `Dockerfile` 与失效下载源，实证说明依赖上游生物/化学开源包与外链的科研容器基准在数月内就会出现高比例环境腐化。
5. **禁网无法隔离 2022–2025 知名公开数据集与论文先验记忆，且事后裁判为单模型**：所有源论文发表于 `2022–2025`，其中包含 `USPTO-480k`、`Nucleotide Transformer` 19 子任务、8 组经典癌基因 PPI 网络等 2026 前沿模型预训练高度熟悉的公共数据与基准结构；禁用联网仅防“现场下载源码/答案”，无法剥离参数内化记忆。同时有效性裁判仅依赖单一家系 `Claude Sonnet 4.6`，在评测 `Claude Opus 4.6/4.7` 均得 `100% CR` 而竞品 `GPT-5.5` 被拒 `13` 题时，缺乏跨模型家族裁判一致性复核。

---

## BibTeX

```bibtex
@misc{wang2026naturebenchcodingagentsmatch,
  title = {{NatureBench}: Can Coding Agents Match the Published {SOTA} of {Nature}-Family Papers?},
  author = {Yuru Wang and Lejun Cheng and Yuxin Zuo and Sihang Zeng and Bingxiang He and Che Jiang and Junlin Yang and Yuchong Wang and Kaikai Zhao and Weifeng Huang and Kai Tian and Zhenzhao Yuan and Jincheng Zhong and Weizhi Wang and Ning Ding and Bowen Zhou and Kaiyan Zhang},
  year = {2026},
  eprint = {2606.24530},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2606.24530}
}
```
