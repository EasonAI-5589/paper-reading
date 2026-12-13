# D3-Gym: Constructing Real-World Verifiable Environments for Data-Driven Discovery

| 元信息 | |
|---|---|
| **标题** | D3-Gym: Constructing Real-World Verifiable Environments for Data-Driven Discovery |
| **作者** | Hanane Nour Moussa¹\*, Yifei Li¹\*, Zhuoyang Li¹, Yankai Yang², Cheng Tang¹, Tianshu Zhang¹, Nesreen K. Ahmed³, Ali Payani³, Ziru Chen¹, Huan Sun¹（共同一作 `*`） |
| **机构** | ¹The Ohio State University · ²University of Wisconsin-Madison · ³Cisco Research |
| **发表** | **EMNLP 2026 Outstanding Paper**（*Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, Budapest, Hungary, Oct 24–29, 2026, pp. 34300–34319 · [ACL Anthology 页面](https://aclanthology.org/2026.emnlp-main.1501/) · [正式版 PDF](https://aclanthology.org/2026.emnlp-main.1501.pdf) · DOI: [`10.18653/2026.emnlp-main.1501`](https://doi.org/10.18653/2026.emnlp-main.1501)） |
| **arXiv** | 无独立 arXiv 预印本（以 EMNLP 2026 正式版论文及 Anthology 元信息为准） |
| **代码 / 数据** | [GitHub: OSU-NLP-Group/D3-Gym](https://github.com/OSU-NLP-Group/D3-Gym)（开源 D3-Gym 环境集、自动化构建流水线、采样轨迹与训练脚本；涵盖 239 个开源科学代码库） |
| **类型** | 可验证科学智能体环境与训练基准论文（面向数据驱动科学发现的自动化环境构建 + 双阶段规划/编码评估脚本合成 + RFT 自举/蒸馏训练与 Autoresearch 迭代优化评测） |
| **Zotero** | 待补录（本次为离线深度解读，未连接 Zotero） |

> **当前深度**：完整通读 + 全核心图表提取与编号红框标注（2026-12-13 完整通读 **EMNLP 2026 正式版 20 页**全正文及 Appendix A–G，提取 7 张核心图表并对其中的概览与结果图、环境构建流水线图、主实验结果表作零遮挡编号红框标注；按需可补建 `sections/` 逐节批读）。

---

## 一句话总结

针对科学数据发现任务长期缺乏“带真实数据、预装科学栈依赖与可靠执行验真脚本”的可验证环境（软件工程基准可直接复用仓库单元测试，而科研代码仓几乎没有测试套件且输出高度依赖领域语义），本文提出全自动环境构建流水线及首个面向数据驱动科学发现的真实可验证环境集 **D3-Gym**：从 **5,111** 条 AutoSDT 候选任务经“去模拟/去假数据代理筛选 + 数据集 Schema 预览生成 → `pipreqs` 隔离环境执行与 GPT-5.2 多模态输出验真 → 基于 `Claude Sonnet 4.5` 先规划后编码（Planning-then-Coding）合成**任务特定评估脚本（Silver Evaluation Scripts）**”，最终沉淀覆盖 **4 门学科、239 个开源代码库**的 **565 个**可验证任务（全流程总成本 **$1,699.1**，单任务约 **$3**）。在 50 道耗时 **175 人时**人工编写 Gold 脚本的留出集（424 条候选解）上，Silver 脚本达到 **`87.5%` 判别准确率、`91.0%` 特异度与 `66.1%` 召回率**（远超 Direct Prompting `0.0%` 召回的无差别全拒基线）；用 D3-Gym 上采样通过的轨迹对 Qwen3 系列做拒绝采样微调（RFT-Self），在 **ScienceAgentBench（SAB）** 上将 **`Qwen3-32B` 的 `SR@3` 从 `19.6%` 提升 +7.8 个百分点至 `27.4%`**（在作者修订的 **SAB-Verified** 上从 `20.0%` 升至 **`28.4%`（`+8.4`）**），超越更大参数量的 `Qwen3-80B-A3B`（`21.4%`）与 `Qwen3-235B-A22B`（`22.6%`），并大幅缩小与 `o1-preview`（`34.3%`）及 `Claude Sonnet 4.5`（`35.2%`）的差距；进一步在 **Autoresearch** 40 轮闭环优化测试中，`Codex (GPT-5.4)` 借助连续得分信号将空间插值任务 RMSE 降低 **6.4×**（`0.7806 → 0.1221`），并在 ChebyNet 分子性质预测任务上暴露出开源/前沿模型“盲目堆深网络导致小样本过拟合却不会自我诊断”的典型故障。

---

## 核心贡献

1. **首个自动化构建的真实科研可验证环境集 D3-Gym（§2.1, §3, Fig 1–3, App. A.1–A.2 & B.2）**：突破软件工程仅靠既有单元测试（SWE-Gym / R2E-Gym）的局限，以 `Claude Code` 剔除模拟数据/Mock 桩并提取结构化输入预览（Dataset Previews），经 `pipreqs` 隔离执行与 `GPT-5.2` 多模态裁判验真（92.31% 人工一致率，`κ=0.85`），以约 **$3/任务** 的可控成本将 5,111 条候选浓缩为 **565 个**涵盖计算化学（217）、心理与认知神经科学（173）、生物信息学（111）、地理信息科学（64）的高保真可执行环境。
2. **“先规划、后编码（Planning-then-Coding）”任务特定评估脚本合成范式与严格双维验真（§2.2–2.3, Table 1, App. B.3–B.4）**：论证在无现成单测时，直接提示大模型生成评估脚本会产生“表面准确率 86.1%、特异度 100%、但召回率 0.0%”的退化脚本（几乎全盘拒判正确解）；将任务指令、数据预览、参考输出送入规划阶段生成明确指标、容差与目标产物的评估方案再单步编码，将召回率拉升至 **`66.1%`**（特异度 `91.0%`、准确率 `87.5%`），并在指标选择（`4.00/5`）、阈值容差（`3.82/5`）、产物定位（`4.20/5`）上大幅领先所有消融。
3. **验证可验证环境对开源推理模型（RFT-Self）及小样本高效微调的显著收益（§4, Table 2, Fig 4–5）**：在未污染的外部评测集 SAB 与作者纠偏发布的 **SAB-Verified**（借助 BenchGuard 修复 9 条模糊指令与 3 组 Gold 程序/结果）上，证明基于真实执行与验证过滤的轨迹训练在 `<50%` 样本量下即可相对静态 SFT 数据集 `AutoSDT-5K` 取得约 **+30% 相对提升**（`8.8% vs 6.8%`），且在 14B 及以上规模下 **同策略自举（RFT-Self）显著胜过 32B 教师蒸馏（RFT-Distill）**（14B `SR@3`：`19.6%` vs `13.7%`），错误剖析显示数据 Schema 错（`-44.7%`）与类型/形状错（`-60.4%`）大幅下降。
4. **将合成环境拓展为 Agent 迭代科研优化（Autoresearch）评测床（§5, Fig 6, App. E）**：把二值化 Silver 脚本改为暴露连续物理/统计指标，驱动 `Codex (GPT-5.4)` 配合持久化记忆 `result.tsv` 进行 40 轮自主科学迭代，验证了“规则明确但参数精细”的任务可持续收敛（6.4× RMSE 下降），而“开放式深度学习建模”任务则会因代理忽略数据规模盲目加复杂度而卡在过拟合瓶颈（MAE 降至 `2.2249` 后停滞）。

---

## 对我们的用处

- **“先规划评估方案、再生成评估脚本”与高 Spec / 零 Recall 陷阱防控**：`Table 1` 给了构造无自带单元测试领域（如数据分析、经济计量、科研脚本、开放性推理任务）自动裁判的黄金法则——如果评估脚本生成阶段看不到**输入数据 Schema 预览**与**真实执行参考输出**，或者没有把“科学指标选择/容差设计”从“代码实现”解耦，LLM 极易写出看似严谨（`100% Spec`）实则把合法解全判失败（`0% Recall`）的死板脚本。在自建自动验证器与奖励函数时，应将 **Metric / Threshold / Artifact** 显式拆入 Planning 阶段，并用“留出人工 Gold 集上的 **Recall + Specificity 双指标**”而非仅看总体 Accuracy 验收裁判质量。
- **区分“静态 SFT 题库”与“可验证环境”及 On-policy RFT-Self 缩放边界**：本文对同一课题组此前纯静态指令-代码集（AutoSDT-5K）的直接超越（`<2.2k` 样本即胜过 `5k` 静态样本，并解锁 Thinking 轨迹训练令 4B 从 `6.9% → 11.8%`），以及 `14B` 以后 **RFT-Self 反超 RFT-Distill** 且 NLL/PPL 压倒性更贴合模型自身分布（`§4.2`），提示我们在为中大尺寸推理模型做后训练时，构建**支持本地执行验真的环境并采模型自身成功轨迹（on-policy RFT）**比盲目收集强教师静态语料更具边际收益；但同时要警惕 `Fig 5b` 揭示的残余短板——环境过滤能大幅消除 Schema/Shape 崩溃，却几乎不能降低 **API/库幻觉（55 → 53）**，且会随可执行率上升暴露出更多 **逻辑/算法语义错（21 → 25）**。
- **EMNLP Outstanding Paper 排版与首页单栏 Figure 1 叙事工艺解析（`page_01.png`）**：
  - **首页右栏单栏“上架构 + 下战绩”高信息密度布局**：本文未采用耗费版面的通栏 Teaser，而是将 Figure 1 精准锚定在**首页右栏单栏**（左侧与 Abstract 和 §1 引言开篇并排），用极有限的单栏宽度一次完成“产品定义 + 性能钩子”双交付——**上半部分**用四块柔彩象限（浅绿/浅蓝/浅紫/浅黄）绕中心 `D3-Gym` 胶囊，左上直贴一条真实 circRNA 随机游走任务 Prompt 让读者 3 秒看懂问题形态，右上用图标列模态多样性，左下用 Docker+文件夹点明真实科学包依赖，右下浓缩出核心卖点 `LLM → Solution → Eval Script → ✓/✗ → Downstream`；**下半部分**紧贴同一图框给出 `SAB SR@3` 散点对比图，用右侧浅灰 `N/A` 阴影区隔开未知参数量的闭源模型，绿色亮点 `D3-Gym 32B (27.4%)` 越过 `Qwen3-80B/235B` 直逼 `o1-preview (34.3%)`，视觉叙事一气呵成。
  - **全文版面与图表写作纪律**：① **粗体首句路由（Bold-lead topic sentences）**——几乎每个分析段落均以一句高度凝练的结论句加粗领起，极利于审稿人快速抓取主线；② **低饱和莫兰迪配色 + 原位直接标注**——所有柱图、折线图均把精确数字或 Autoresearch 每次保留的工程改动名直接标在点/柱旁，减少视线在图例与曲线间的跳跃；③ **嵌入式同格增量编码（`Table 2`）**——用双顶栏（`SAB | SAB-Verified`）× 四指标紧凑排布 5 个参数档位，把相对 Base 的涨跌幅以绿/红小号括号 `(+7.8)` / `(-3.5)` 同格跟排，省去冗余差值列并强化视觉对比。

---

## 1. 背景定位与首页全景设计（§1, §6, Fig 1）

![Figure 1 编号红框标注](images/annotated/fig1-overview-and-results-boxes.png)

*Figure 1（EMNLP 2026 p.1 右栏单栏，编号红框标注；[原图](images/fig1-overview-and-results.png)）：D3-Gym 核心概念四象限概览与在 ScienceAgentBench（SAB）上对不同参数规模开源及闭源模型的 `SR@3` 对比。*

- **`[1]` 上半部分：D3-Gym 四位一体环境契约**：
  - **Real-world scientific tasks（左上绿）**：保留真实科研计算指令（例如使用 Random Walk with Restart 算法做 circRNA-疾病关联 5 折交叉验证并输出 `RWR.csv` 与 `RWR_ROC.png`），明确文件输出契约。
  - **Diverse disciplines and datasets（右上蓝）**：涵盖分子结构（SMILES/POSCAR 等）、FASTA 生物序列、GIS 地图、表格数据与 EEG 时间序列等跨学科异构输入。
  - **Executable Environments（左下紫）**：每个任务自带与真实科学包（如 `rdkit`、`ase`、`pysam`、`geopandas`）及仓库依赖文件对齐的隔离可执行环境，解决传统静态代码语料“不可跑”痛点。
  - **Task-specific verification（右下黄）**：核心区别于 SWE 仓（已有 unit tests）或 MLE 竞赛（统一 F1/RMSE）的机制——自动为每道题合成专属 `Eval Script`，对 `LLM` 生成的 `Solution` 给出确定性 `✓/✗` 信号，既服务下游强化/拒绝采样训练，也支撑迭代优化闭环。
- **`[2]` & `[3]` 下半部分：跨量级追赶闭源前沿的实验钩子**：
  - `[2]` 在横轴可比模型尺寸（`14B / 32B / 80B / 235B`）下，经 D3-Gym 训练的 **`D3-Gym 14B`（`19.6%`）直接追平未微调的 `Qwen3-32B`（`19.6%`）**；而 **`D3-Gym 32B`（`27.4%`）** 显著超越 2.5× 大小的 `Qwen3-80B`（`21.4%`）和 7× 大小的 MoE 底座 `Qwen3-235B`（`22.6%`）。
  - `[3]` 右侧浅灰 `N/A` 阴影区放置参数规模未公开的闭源推理前沿基线（`o1-preview 34.3%`、`Claude Sonnet 4.5 35.2%`），直观呈现 D3-Gym 将 32B 开源模型与前沿闭源模型间的差距从 `~15 pp` 收窄至 `7–8 pp`。

相关工作定位（§6, p.9）：作者将既有可验证环境分为两类并指出缺口——① **软件工程环境**（`SWE-Gym`、`RepoST`、`R2E-Gym`、`SWE-smith`）依赖代码仓原生的 Git commits 与单元测试，**MLE 环境**（`MLE-Dojo`、`MLGym`、`MLE-Smith`）依赖通用指标（F1/RMSE），而科研代码仓既几乎没有测试套件，也无法用单一通用指标衡量科学正确性；② **科学发现数据集**中，`AutoSDT`（Li et al., 2025）规模化采集了科研编码指令-解答对但缺乏可运行环境与验真脚本，同期 `DS-Gym`（Nie et al., 2026）主要复用已有基准与 Kaggle/生物信息查询并继承原评估逻辑，而 **D3-Gym** 直接从真实科研仓库采集并从零自动合成领域验证逻辑。

---

## 2. 自动化环境构建与评估脚本验真（§2, App. A–B, Fig 2, Table 1）

![Figure 2 编号红框标注](images/annotated/fig2-construction-pipeline-boxes.png)

*Figure 2（EMNLP 2026 p.3，编号红框标注；[原图](images/fig2-construction-pipeline.png)）：D3-Gym 四阶段自动化构建流水线——从 AutoSDT 候选池过滤与数据预览构建，到隔离执行、多模态产出验收与双阶段评估脚本合成。*

结合正文 `§2.1–2.2` 与附录统计 `Appendix A.1`（p.13）、成本账目 `Table B.2`（p.16），流水线各步漏斗与核心设计如下：

- **`[1]` 阶段一 & 二：候选任务采集、去伪保真筛选与 Schema 预览（`5,111 → 1,586`）**：
  - **候选池来源（§2.1）**：复用 `AutoSDT`（Li et al., 2025）从 GitHub 科研仓库抽取的 **5,111** 个任务（原始人工抽检 93% 具科学意义），**严格排除 ScienceAgentBench（SAB）涉及的所有源码仓库**以防数据泄漏（Task Collection 成本 `$1,094.5`）。
  - **真实数据与去 Mock 过滤 + Preview 生成（`Claude Code`）**：针对 AutoSDT 在缺失输入文件时会自动用合成假数据替代的缺陷，部署 `Claude Code`（提示词见 `App. A.2`）逐一核查程序打开的所有文件路径是否存在、内容非全零/玩具数据，且代码无 `unittest.mock`、`ImportError` 回退伪装或硬编码假数据；仅通过者进入下一阶段（**1,586** 条），同时为每个输入文件生成只暴露结构的 **Dataset Preview**（CSV 表头 + 3–5 行、JSON 1–2 条结构、文本前几行、图像/二进制元描述），成本 `$404.5`。
- **`[2]` 阶段三：隔离执行与多模态输出验真（`1,586 → 1,263 → 565`）**：
  - **独立环境执行**：为每个任务用 `pipreqs` 安装所需依赖并在独立 conda 环境中执行参考程序，**1,263** 个任务成功跑通并写出产物（执行成本 `$0.0`）。
  - **多模态输出质量裁判（`GPT-5.2`）**：为过滤“跑通但产出退化（空文件、全零矩阵、未按指令生成图表或报错堆栈）”的参考解，采用 `GPT-5.2` 联合审阅任务指令、输入预览及 `pred_results/` 实际产出（包括图像等视觉产物），仅全部产物存在且科学语义合理才予放行（成本 `$46.8`）。在 52 道人工复核子集上（`Table A.1`），`GPT-5.2` 裁判取得 **`92.31%` 原始一致率（48/52）、`κ = 0.85`、`1.00` 精确率、`0.87` 召回率（`F1 = 0.93`）**——全部 4 例分歧均为“裁判比人更严格”的假阴性，有效堵住劣质任务漏入训练库。最终仅约 **11.1%（`565 / 5,111`）** 进入 D3-Gym。
- **`[3]` 阶段四：先规划、后编码的 Silver 评估脚本生成（成本 `$153.3`）**：
  - **Planning Phase（`Claude Sonnet 4.5`）**：输入任务指令、Dataset Previews 与已验证的参考输出文件内容，令规划模型先产出**无歧义、单策略的结构化评估方案**（指定任务类型、领域适配指标如不平衡分类用 F1/AUROC/AUPRC、具体科学容差/阈值及 3–5 步检查流），免受编码细节干扰。
  - **Coding Phase（`Claude Sonnet 4.5`）**：在独立调用中将评估方案与参考文件忠实翻译为单文件 Python 脚本（暴露标准无参入口 `eval() -> (bool, str)`，比对 `./pred_results/` 与 `./reference_results/`，含缺失文件拦截与异常兜底，视觉图产出则调用 LLM-as-judge）。全流程总开销 **`$1,699.1`**（合 **`$3.01 / 任务`**）。

### 评估脚本可靠性验证与消融（§2.3, Table 1, App. B.3–B.4）

![Table 1: Quality validation of silver evaluation scripts](images/table1-silver-eval-validation.png)

*Table 1（EMNLP 2026 p.4）：在 50 道由博士生耗时 175 人时手工撰写 Gold 评估脚本的留出验证集上（由 `Claude Opus 4.6` 与 `GPT-5.4` 各采 10 解、经执行过滤得 424 条候选解），对比执行判决一致性（左）与 LLM 裁判评估逻辑对齐度（右，1–5 分制）。*

- **“高特异度 + 零召回”的虚假繁荣陷阱**：在 424 条可运行候选解中，真正通过 Gold 脚本的约占 **13.9%**（约 `59/424`）。因此，**`Direct Prompting`**（直接一步生成评估脚本）和 **`w/o Code Output`**（不给参考输出内容）虽然表观 Accuracy 高达 `86.1%` / `85.1%`、Specificity 达 `100.0%` / `98.9%`，**Recall 却双双为 `0.0%`**——它们实际上写出的是与真实输出格式/阈值脱节、**把所有正确解全数拒杀的废脚本**。
- **三要素缺一不可**：去掉 **Planning 阶段**令 Recall 暴跌至 `3.4%`（Acc `74.8%`，Metric 对齐度从 `4.00` 跌至 `2.00`）；去掉 **Dataset Preview** 引发数据 Schema 预期错误，Acc 狂掉至 `63.2%`（Spec `70.4%`，Recall `18.6%`）；唯独完整流程（**Silver Eval. Scripts**）同时保住 **`91.0%` 特异度**与 **`66.1%` 召回率**，实现最高 **`87.5%` 总准确率**，并在 Metric Choice（`4.00`）、Threshold & Tolerance（`3.82`）、Target Artifact（`4.20`）三项上大幅领先（且评估该逻辑对齐的 `Claude Sonnet 4.5` 裁判本身与人工在 20 例上达到 `85%` 精确一致率、`98%` ±1 分内一致率，见 `Table B.3`）。
- **剩余 12.5% 分歧的实质（`App. B.4`）**：案例对照显示 Silver 与 Gold 往往在科学方向上一致，分歧多发生在阈值边界微调（例如 Delaney 溶解度任务中 Gold 检查 `RMSE ≤ 1.75` 且 `2σ` 覆盖率 `≥70%`，Silver 改为更严的 `RMSE ≤ 1.70` 与 `1.96σ` 95% CI 覆盖 `≥72%`；或在聚合物结晶度 GCN 任务中 Silver 额外增加 `R² ≥ 0.1` 门控以过滤仅预测均值的退化解）。

---

## 3. D3-Gym 数据集构成、工具生态与基准难度（§3, Fig 3, App. B.5 & F）

![Figure 3: D3-Gym statistics](images/fig3-dataset-statistics.png)

*Figure 3（EMNLP 2026 p.5）：D3-Gym 565 个任务的学科分布（a）、多标签任务类型分布（b，平均每题 2.4 个标签）以及输入/输出模态分布（c，输入平均 1.11 / 最多 3 种，输出平均 1.53 / 最多 4 种）。*

- **学科与源码生态（Fig 3a, Table F.5）**：565 道任务源自 **239 个**开源科研代码库，覆盖四大学科——**Computational chemistry（217 题，38.4%）**、**Psychology & cog. neuroscience（173 题，30.6%）**、**Bioinformatics（111 题，19.6%）**与 **Geographic information science（64 题，11.3%）**。仓库许可证以 MIT（99）、GNU GPL/AGPL/LGPL（43）、BSD（29）、Apache（22）为主，另有 39 个无显式协议、4 个 CC、1 个 ISC 及 2 个定制协议（`BrainIAC`、`DeepDelta`）。
- **任务流与模态跨度（Fig 3b–c, §3）**：任务涵盖 Statistical & numerical（381）、Data wrangling（352）、Visualization & reporting（257）、Feature eng. & ML prep（241）、Signal & image proc.（99）与 Machine learning（38）。除通用栈（`numpy`、`pandas`、`matplotlib`、`scipy`）外，深度调用领域专用库 `rdkit`、`ase`、`Bio`、`pysam`、`LFPy`、`dyconnmap`、`geopandas`、`folium` 等；输入输出横跨表格、SMILES/VASP 晶体坐标、FASTA、轨迹 TRAJ、GPS 日志、脑电时序与多类可视化产物。
- **难度校准（§3 & App. B.5 Table B.4, 75 题随机抽样）**：作者在 75 题子集上测试了 4 个典型模型，“能否跑通（Execution Success）”与“能否做对（Evaluation Success）”之间存在巨大鸿沟——即使前沿闭源模型 `GPT-5.4`（`82.66%` 执行成功 / **`38.66%` 评估通过**）与 `Claude Opus 4.6`（`78.66%` / **`36.00%`**）也仅能解出约三分之一任务，而 `Qwen3-235B-A22B` 为 `61.33% / 29.33%`，`Qwen3-32B` 仅 `36.00% / 16.00%`，证明环境具备足够区分度与提升空间。

---

## 4. RFT 训练结果、采样效率与错误机理分解（§4, Table 2, Fig 4–5, App. C–D）

### 4.1 训练与双基准评测设置（§4.1, App. C–D）

- **拒绝采样微调（RFT）**：对 `Qwen3-4B`、`Qwen3-8B`、`Qwen3-14B`、`Qwen3-32B`（Thinking 模式）及非思考版 `Qwen3-4B-Instruct` 在 D3-Gym 上采样并经 Silver 脚本过滤，获得各自通过轨迹数：**4B（1,126 条）、8B（1,306 条）、14B（1,788 条）、32B（2,153 条）**。对比两条路线：**`RFT-Distill`**（学生用 `Qwen3-32B` 的 2,153 条成功轨迹微调；4B-Instruct 仅用其最终代码无推理链）与 **`RFT-Self`**（模型用自身通过验真的推理+代码轨迹微调）。采用 LlamaFactory + LoRA（`r=16, α=32, dropout=0.05`）、`lr=5e-5`、1 epoch、32K 上下文长度，vLLM 推理（`temp=0.2, top_p=0.95, max_tokens=16k`）跑 3 次独立测试报告均值（SR / VER）与 3 次最佳（SR@3 / VER@3）。
- **主测集与 SAB-Verified 修订（App. D）**：外部评估采用完全排除出训练池的 **ScienceAgentBench（SAB）**（102 题科学编程基准），同时作者利用 `BenchGuard`（Tu et al., 2026）排查并人工订正了 SAB 中 9 条歧义/错误指令（Tasks 9, 12, 26, 29, 31, 34, 35, 67, 92）与 3 组存在错误的 Gold 程序/输出（Tasks 21, 32, 78），构建了更干净的 **ScienceAgentBench-Verified**。

### 4.2 主结果与 On-Policy 交叉规律（§4.2, Table 2）

![Table 2 编号红框标注](images/annotated/table2-main-results-boxes.png)

*Table 2（EMNLP 2026 p.6，编号红框标注；[原表](images/table2-main-results.png)）：D3-Gym 上经 RFT-Distill 与 RFT-Self 微调的 Qwen3 全尺寸系列在 ScienceAgentBench 与 ScienceAgentBench-Verified 上的均值与 best-of-3 表现（%）。*

- **`[1]` 4B 小模型：RFT 全面解锁基础可行性与推理收益**：非思考模型 `Qwen3-4B-Instruct` 经 32B 蒸馏后，`VER@3` 从 `35.3%` 跃升 **`47.1%（+11.8）`**、`SR@3` 升至 `8.8%（+2.9）`；思考模型 `Qwen3-4B` 上，**RFT-Self** 将 `SR@3` 从 `6.9%` 抬升至 **`11.8%（+4.9）`**、`VER@3` 暴涨 **`+12.7 pp`（`27.5% → 40.2%`）**，甚至反超教师蒸馏（`8.8% / 37.3%`），且在 SAB-Verified 上保持 `11.8%（+4.5）`。
- **`[2]` 14B 关键分水岭：On-Policy 自举明显胜出强教师蒸馏**：在 8B 档位二者互有胜负（SAB 上 RFT-Self 胜在单次 `SR 10.1% / VER 36.9%`，而 RFT-Distill 胜在 `SR@3 14.7%`；但在 SAB-Verified 上两者均略弱于 Base `SR@3 13.8%`）。到了 **`Qwen3-14B`**，**RFT-Distill 完全停滞甚至损害执行率**（`SR@3` 停在 `13.7%`，`VER@3` 从 `49.0% → 48.1%`，Verified 上 `15.0% → 13.7%`），而 **RFT-Self** 跃升至 **`19.6%（+5.9）`**（Verified 达 **`20.6%（+5.6）`**），以不到一半参数量追平 `Qwen3-32B Base`（`19.6%`）。作者在 64 个随机 prompt 上实测 NLL 与 PPL 证实了 on-policy 对齐假说：8B（`NLL 0.252 vs 0.652`, `PPL 1.29 vs 1.93`）与 14B（`NLL 0.261 vs 0.543`, `PPL 1.30 vs 1.73`）在 100% 样本上均认为自己生成的轨迹分布更自然、更易吸收。
- **`[3]` 32B 缩放峰值：绝对涨幅随模型容量同步放大**：`Qwen3-32B` 经 RFT-Self 后单次 `SR` 从 `14.7% → 18.9%（+4.2）`、`VER` 从 `36.3% → 43.8%（+7.5）`、`SR@3` 飙升 **`27.4%（+7.8）`**、`VER@3` 达 **`58.8%（+7.9）`**；在噪声更少的 SAB-Verified 上，`SR@3` 进一步达到 **`28.4%（+8.4）`**，展现出明显的正向模型尺寸缩放规律（8B `+1.0` → 14B `+5.9` → 32B `+7.8`）。

### 4.3 对比静态 SFT 基线、缩放曲线与失败模式解剖（§4.3, Fig 4–5）

- **对比静态数据集 AutoSDT-5K 与样本缩放（§4.3, Fig 4）**：在 4B-Instruct 上，仅用 D3-Gym 过滤后的 `2,153` 条解做标准 SFT 即达到 **`8.8%`** SR@3，以**不足一半的数据量**相对 5,000 条静态 `AutoSDT-5K`（`6.8%`）取得约 **30% 相对提升**；更关键的是可执行环境允许采样带思维链的完整轨迹，令 `Qwen3-4B-Thinking` 仅用 `1,126` 条自举样本跃升至 **`11.8%`**。在 RFT-Self 样本量缩放（`0 → 200 → 500 → 1k → 2k`）上，**14B 与 32B 随样本增加稳定单调攀升**，8B 在 500 条附近提前平台期，4B 在 200 条极小样本处先短暂退化再恢复。

![Figure 5: Per-category SR@3 and error-type breakdown](images/fig5-category-and-error-breakdown.png)

*Figure 5（EMNLP 2026 p.8）：`Qwen3-32B Base` 与 `D3-Gym-32B` 在 SAB 9 大任务类别的 `SR@3` 对比（a）以及人工归因的 6 类失败模式频次变化（b）。*

- **跨类别泛化与单一负迁移（Fig 5a）**：`D3-Gym-32B` 在 **Computation Analysis（`10.5% → 18.4%`）**、**Data Visualization（`17.8% → 28.9%`）**、**Geospatial（`8.3% → 25.0%`）**、**Map Visualization（`22.2% → 38.9%`）** 与 **Statistical Analysis（`22.2% → 33.3%`）** 上均大幅提分，`Feat. Eng.（25%）`、`ML（33.3%）`、`Mol. Vis.（50%）` 持平，仅 **Deep Learning 类别从 `14.3%` 回落至 `7.1%`**（呼应下文 ChebyNet 案例中深度建模决策脆弱的发现）。
- **错误迁移与残余瓶颈（Fig 5b）**：对比基座与训后模型的 6 类错误计数，执行级缺陷获得大幅削减——**Data Schema 错误下降 `44.7%`（`47 → 26`）**、**Data Type/Shape 错误下降 `60.4%`（`48 → 19`）**、**Visualization 错误下降 `15.0%`（`60 → 51`）**、File Path 微降（`9 → 7`）。但两项核心深层短板暴露无遗：① **API & Library 误用几乎未降（`55 → 53`）**，说明仅靠 RFT 难以根治冷门科学库参数/API 的参数化记忆盲区；② **Logical & Algorithmic 错误反而略增（`21 → 25`）**——当更多程序成功跨过报错、变成“可运行代码”后，底层算法逻辑与数学建模错误随即浮出水面。

---

## 5. 作为 Agentic 迭代优化测试床：Autoresearch 案例解剖（§5, Fig 6, App. E）

![Figure 6: Autoresearch optimization trajectories](images/fig6-autoresearch-trajectories.png)

*Figure 6（EMNLP 2026 p.9）：将 Silver 评估脚本改为连续得分信号后，驱动 `Codex (GPT-5.4)` 在修改版 Autoresearch 框架下运行 40 轮自主迭代的优化轨迹。*

为了检验 D3-Gym 合成的评估逻辑能否扛住长程数值寻优（而非仅作二值筛子），作者适配 Karpathy 的 **Autoresearch** 脚手架到 `Codex (GPT-5.4)` 并增加持久化记录文件 `result.tsv` 作为跨会话记忆，在两类迥异任务上各跑 40 轮（第 1 轮为单次基线）：

1. **有明确方法范式的经典科学计算（Fig 6a — 德国 73 站气温空间插值，Universal Kriging）**：
   - 第 1 轮基线已达到 `RMSE = 0.7806`（远优于原二值阈值 `RMSE < 1.5`），但暴露连续 RMSE 后仍精准引导代理持续保留 **9 次有效改进**（`weighted spherical + GLS` → `Cressie-Hawkins bins` → `shared projection frame` → `geodesic distances` → `full lag range / 36 & 48 lag bins / mean lag centers`），将误差进一步压缩 **6.4×** 至 **`RMSE = 0.1221`**。说明合成脚本捕捉的物理/统计目标高度稳健、未诱发投机刷分（reward hacking）。
2. **开放式深度学习建模（Fig 6b — Tencent Alchemy 分子 12 项量子化学性质预测，ChebyNet）**：
   - 代理在前 10 轮通过 6 次网络工程改进（`bond-aware ensemble`、`node-only normalized`、`+ graph bond summary`、`per-layer bond gates`、`+ node/topo summaries`）将平均 `MAE` 从 `4.8505` 压低 **2.2×** 至 **`2.2249`**，但随后的 30 轮全部被丢弃，始终无法突破目标线 **`MAE = 2.0`**。
   - **根因诊断**：该训练集样本很少，人类参考解仅训练一个极轻量模型跑 **1 个 epoch**；而前端编码代理固执地持续放大模型规模、堆叠注意力/门控并训练数百个 epoch，在验证分长期平台期时**从未怀疑过拟合**，仍机械加码结构复杂度——为“前沿 Agent 缺乏科学归纳偏置与自我诊断能力”提供了极具说服力的过程证据。

---

## 局限性与审视

1. **Silver 评估脚本 `66.1%` 召回率与单次规划/单步编码对 RL 探索的影响**：在 424 条候选解上 Silver 脚本仍有约 1/3 的合法解被误拒（Recall `66.1%`），且作者自己在 `Limitations`（p.10）也坦承受限于稀疏奖励与基座能力，目前仅做了 RFT 而未跑通真正在线 RL。若直接将此类偏严且未经过边界模糊测试的 Silver 脚本用于 GRPO/PPO 在线优化，高假阴性率加上偶尔存在的硬编码容差漏洞（如 `App. B.4` 改阈值），可能会在长程 RL 中诱发策略坍缩或 reward hacking。
2. **RFT 数据总样本数表述与 `565 × 16` 之间的算术微瑕**：`§4.1`（p.5）与 `Appendix C`（p.18）均明确写道“对 D3-Gym 中每道题采样 **16** 条轨迹，每个模型产出 **6,780** 条轨迹（`yielding 6,780 trajectories per model`）”。但按全集 `565 × 16 = 9,040` 计算相差 2,260 条（而 `565 × 12 = 6,780` 恰好整除，或对应排除约 141 题后取 16 条即 `424 × 16 = 6,784`），文中未解释 `6,780` 与 `565 × 16` 的口径来源；同时 50 道留出验证集在 `§2.3` 是否同样参与了 `565` 最终库及训练采样亦未在文内显式切分说明。
3. **外部评测偏单一与部分仓库依赖 `pipreqs`/无协议假设的工程风险**：模型训练收益全部在单一外部基准 **ScienceAgentBench（及其 Verified 版，102 题）** 上验真，且训练侧只测了 `Qwen3` 单一家族、未在闭源/Agentic 多轮交互脚手架下测训练后提升；构建期用 `pipreqs` 静态解析导入建环境在遇到动态导入或 C 扩展隐式依赖时容易失灵（`1,586 → 1,263` 损失约 20% 任务），且 239 个源仓库中有 **39 个无开源许可证**（`Table F.5`）采取“默认研究可用”假设，商用或二次分发前需逐仓排查合规性。
4. **LLM-as-Judge 校验自举闭环的家族同源偏置**：评估逻辑对齐度打分使用 `Claude Sonnet 4.5` 去评判同样由 `Claude Sonnet 4.5` 生成的 Silver 脚本（虽经 20 条人工复核得 85% 精确一致率）；而多模态产出验证用 `GPT-5.2`、75 题难度测试与 Autoresearch 用 `GPT-5.4` 与 `Claude Opus 4.6`，整体构建流水线重度依赖闭源前沿模型（总花费 `$1,699.1`），尚未验证开源强模型替代 Planner/Judge 时的成本-质量帕累托前沿。

---

## BibTeX

```bibtex
@inproceedings{moussa-etal-2026-d3,
    title = "{D}3-Gym: Constructing Real-World Verifiable Environments for Data-Driven Discovery",
    author = "Moussa, Hanane Nour  and
      Li, Yifei  and
      Li, Zhuoyang  and
      Yang, Yankai  and
      Tang, Cheng  and
      Zhang, Tianshu  and
      Ahmed, Nesreen K.  and
      Payani, Ali  and
      Chen, Ziru  and
      Sun, Huan",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.1501/",
    doi = "10.18653/2026.emnlp-main.1501",
    pages = "34300--34319",
    ISBN = "979-8-89176-459-0"
}
```
