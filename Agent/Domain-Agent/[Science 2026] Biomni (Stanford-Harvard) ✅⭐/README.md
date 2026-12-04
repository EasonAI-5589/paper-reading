# Biomni: Autonomous biomedical research with an artificial intelligence agent

| 元信息 | |
|---|---|
| **正式发表标题** | Autonomous biomedical research with an artificial intelligence agent（*Science* 393(6813), eadz4351，2026-08-20；28 位作者） |
| **官网手稿标题** | *Biomni: A General-Purpose Biomedical AI Agent*（`biomni.stanford.edu/paper.pdf`，PDF 构建于 `2025-05-29`，共 88 页；23 位作者；对应 bioRxiv 2025-06-02 预印本） |
| **核心作者与机构** | Kexin Huang\*‡, Serena Zhang\*, Hanchen Wang\*, Yuanhao Qu\*, Yingzhou Lu\*, …, Le Cong, Aviv Regev, Jure Leskovec‡（Stanford University、Genentech、Arc Institute、UC Berkeley、Princeton、UCSF、University of Washington 等） |
| **DOI（正刊 / 预印本）** | [doi:10.1126/science.adz4351](https://doi.org/10.1126/science.adz4351) · [bioRxiv 10.1101/2025.05.30.656746](https://doi.org/10.1101/2025.05.30.656746) |
| **代码 / 官网 / 数据** | [GitHub: snap-stanford/Biomni](https://github.com/snap-stanford/Biomni) · [biomni.stanford.edu](https://biomni.stanford.edu/) · [Harvard Dataverse (CE4ZYG)](https://doi.org/10.7910/DVN/CE4ZYG) |
| **类型** | 垂直领域通用科研 Agent 系统论文（统一生物医学动作空间构建 + 检索增强代码执行架构） |
| **Zotero** | 待补录（2026-12-03 通读时本机 Zotero 未启动；见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整通读 + 全核心图表提取与编号红框核验（2026-12-03 核实 `biomni.stanford.edu/paper.pdf` 为 `2025-05-29` 构建的 **88 页 bioRxiv 完整手稿**，逐页通读正文 p.1–28、Supplementary Notes A–F p.29–48、Supplementary Figures 1–17 p.49–63 及 Supplementary Tables 1–32 p.64–88，并结合 Crossref 正刊元数据与开源代码 commit `7748868` 交叉核对；正刊 *Science* 2026 增补至 28 位作者的排版定稿因订阅墙暂未比对）。

---

## 一句话总结

针对生物医学研究工具链高度碎片化、既有生物 Agent 只服务单一窄任务的瓶颈，**Biomni** 将系统拆分为「动作发现构建的统一生物医学环境 **Biomni-E1**」与「检索增强规划 + 多语言代码执行智能体 **Biomni-A1**」：离线从 bioRxiv 25 学科近期论文挖掘并由专家筛选验证出 **150 个专用生物工具、105 个软件包与 59 个数据库（附录实列 31 个 Web API 查询工具 + 63 个本地数据湖文件）**，在线用独立 LLM 检索器按索引号挑出子集，以动态勾选框计划和 `<execute>`（Python / R / Bash）闭环编排工作流、不做任何任务专项微调或提示调优。在 **LAB-Bench（12.5% 抽样测试集）** 上取得 **DbQA `74.4%`**（追平人类 `74.7%`）与 **SeqQA `81.9%`**（高于人类 `78.8%`），在 **HLE 生物医学 52 题**取得 **`17.3%`**（裸 `Claude Sonnet 3.7` 为 `6.0%`）；在 8 项自建真实任务上较裸 LLM、ReAct+Code 与 Biomni-ReAct 分别取得 **`+402.3%`、`+43.0%`、`+20.4%`** 平均相对提升，并展示了穿戴式 CGM/多组学、33.6 万核人类胚胎骨骼发育调控网络及湿实验 `B2M` 基因克隆（测序验证成功）三个案例。

---

## 核心贡献

1. **文献驱动的统一生物医学环境 `Biomni-E1`（Sec 2, Fig 1a–b, Methods p.19–20, Supp. Tables 1–30）**：以 Action Discovery Agent 扫描 bioRxiv 25 个学科近期论文，初筛 ~1,900 项高频计算任务后经领域专家与软件工程 Agent 按五项准入清单实现与单测验证，沉淀为容器化多语言环境（Python / R / Bash）、150 个专用工具、统一自然语言转查询的 Web API 数据库接口及本地 S3 数据湖 pandas DataFrame 集合。
2. **通用检索-规划-代码执行架构 `Biomni-A1`（Sec 2, Methods p.20, Supp. Notes C）**：抛弃僵化函数签名模板与向量检索，采用「独立 LLM 按编号挑选资源索引 → 显式 `[ ]/[✓]/[✗]` 动态清单规划 → `CodeAct` 单标签互斥 `<execute>`/`<solution>` 闭环」在 8 项异构真实任务上以平均 `6–24` 步（0–4 工具、1–8 软件包、0–3 数据湖项）实现零样本泛化。
3. **跨问答、真实分析与湿实验的三层实证体系（Sec 2, Figs 2–4, Supp. Notes B/D–F）**：覆盖 LAB-Bench/HLE 公开问答、8 项真实生医研究基准、458 份穿戴式 CGM/睡眠/多组学探索、336,162 核胚胎骨骼 `snRNA+snATAC` 调控网络推断，以及盲评追平资深遗传学博后（约 `4.58/5` vs `4.62/5`）并经真实细胞板菌落与 Sanger 测序验证的 CRISPR `B2M` 分子克隆协议。

---

## 对我们的用处

- **领域 Harness 的极简工程参考基线**：`Biomni-A1` 把「全量资源清单编目 → 独立检索 LLM 只回整数索引 → 选定子集注入 System Prompt → `CodeAct` Python/R/Bash 自由胶合」跑成了极低工程耦合度的模板；开源版本（commit `7748868`）已按 22 个模块组织为 `224` 条工具说明、`76` 个数据湖文件与 `113` 个软件，是设计 `Agent/Harness` 资源路由层的直接对照基线。
- **反例警示：严格隔离「通用智能体自由规划」与「人工食谱式指令」**：阅读 `Supplementary Notes E`（p.42–44）可见，论文主文称由 Agent 自主规划的 10 步胚胎骨骼 GRN 管道，实际在 Prompt 里附带了长达两页的 9 节分步代码/阈值清单与既定中间文件目录，且穿戴式病例直接把传感器掉线尖峰（`+15.56 °C`）当作生理均值汇报。做自主科研 Agent 评测（对比 [NatureBench](../../Evaluation-Benchmark/%5BArxiv%202606.24530%5D%20NatureBench%20%28%E6%B8%85%E5%8D%8E-Harvard%29%20%E2%9C%85%E2%AD%90/)）时，必须公开完整原始 Prompt 与输入数据清洗校验。
- **跨三方口径引用须标注版本号**：官网首页与预印本写 `150 工具 / 59 数据库 / 105 软件`，附录表格实列 `150 专用工具 + 31 库查询工具 + 63 数据湖文件 + 105 软件`，开源仓库（`7748868`）则为 `224 工具 / 76 数据湖 / 113 软件`；正刊（*Science* 2026）标题与作者数（28 人）也不同于官网手稿（23 人）。

---

## 1. 定位、痛点与相关工作边界（Abstract & Introduction, p.2–5）

现代生物医学面临「海量实验数据/工具文献」与「专业科学家带宽严重不足」之间的结构性错配：常规工作流高度碎片化，往往同时涉及文献查证、R/Python/CLI 混编统计建模、跨库检索与湿实验设计。

- **既有工作的局限（Sec 1, p.3–4, Refs 13–19）**：
  - 早期 AI 生物助手多为**面向窄域的专用工作流**（`CRISPR-GPT` 做基因编辑设计、`The Virtual Lab` 做 SARS-CoV-2 纳米抗体设计、`BioDiscoveryAgent` 做遗传扰动实验、`TxGemma` 做治疗学、`CellAgent` / `scBaseCamp` 做单细胞分析与库策展），依赖硬编码模板或预设图流程，难以跨子领域迁移；
  - 通用推理框架（`CoT`、`ReAct`、`DeepSeek-R1`）虽具备较强语言推理能力，但缺少一个显式定义生物医学动作空间的统一执行环境，也受限于标准 JSON function-calling 难以表达循环、条件分支与非结构化 CLI 管道的瓶颈。
- **本文思路**：同时构建**环境层 `Biomni-E1`** 与**执行层 `Biomni-A1`**（基于 `CodeAct` 可执行代码动作范式），将领域专有函数、R/Python/CLI 软件包与多模态数据库统一在代码执行沙盒内按需检索与动态组合。

---

## 2. 方法体系：`Biomni-E1` 环境构建与 `Biomni-A1` 智能体（Sec 2 & Sec 4 Methods, Fig 1, Supp. Notes C）

![Figure 1 编号红框标注](images/annotated/fig1-overview-boxes.png)

*Figure 1（原文 p.15，编号红框标注版；[原图](images/fig1-overview.png)）：`Biomni` 统一生物医学动作空间构建流程（`a`）、覆盖 25 学科的集成动作空间地图（`b`）与 `Biomni-A1` 检索—规划—代码执行单次推理示例（`c`）。*

对照红框 `[1]`–`[4]` 拆解全系统架构：

- **`[1]` Action Discovery Agent 文献挖掘与专家策展（Sec 2 p.5, Methods p.19, Supp. Notes C p.34–36）**：
  - **文献采集与分块抽取**：从 bioRxiv **25 个学科分类**各自抓取近期发表的 **100 篇论文**（合计 2,500 篇；注：Methods p.19 文字首句误印为 *“100 recent publications from the year 2024 at biorxiv”*，摘要又泛称 *“tens of thousands of publications”*，详见批判第 1 条），切片后交由 `Action discovery agent`（见附录 p.34–36 Prompt）抽取可跨百篇以上论文复用的具体计算任务（要求明确输入/输出/标准方法，剔除泛泛的 *“Statistical Analysis”* 与纯湿实验步骤）以及常用数据库与软件包。
  - **筛选与五项实现标准（Methods p.19）**：围绕药物发现与临床生医筛选至约 **1,900 项**高频任务，再人工去重并剔除“大模型写几行代码即可临时完成”的简单操作；由人类科学家协同带网页搜索能力的软件工程 Agent 编写实现并通过单测，最终沉淀 **150 个专用工具**。每项工具强制满足 5 条准入标准：① 清晰的描述性命名；② 完整文档；③ 返回值格式化为便于 LLM 阅读的**研究日志（research log）**；④ 配备并通过指定测试用例；⑤ **非平凡性准入**（简单 SQL/表查询不单设独立工具）。
- **`[2]` `Biomni-E1` 统一执行环境与三方规模核对（Sec 2 p.5–6, Methods p.19–20, Supp. Tables 1–30）**：
  - **150 个专用生物工具**（`Tables 1–18`）：覆盖文献检索（7）、生物化学（6）、生物工程（7）、生物物理（3）、癌症生物学（5）、细胞生物学（5）、分子生物学（24）、遗传学（9）、基因组学（13）、免疫学（10）、微生物学（12）、病理学（7）、药理学（15）、生理学（11）、合成生物学（8）、系统生物学（6）与通用支持工具（2，实际代码另含 `run_python` 共 3 个）。
  - **105 个预装软件包**（`Tables 23–30`）：容器化支持 Python（如 `scanpy`、`biopython`、`gseapy`、`pytdc`）、R（通过 `#!R` 或 `subprocess.run(['Rscript', ...])` 调用 `DESeq2`、`clusterProfiler`、`DADA2`）与命令行工具（通过 `#!BASH` 调用 `bedtools`、`macs2`、`bwa`、`iqtree2`）。
  - **59 个生物医学数据库（宣称值）**：分两类接入——① **Web API 关系库**（`Tables 19–20`，实列 **31 个** `query_*` 工具，如 UniProt、AlphaFold、PDB、KEGG、OpenTargets Genetics、ClinVar 等）：每个库封装单一自然语言入口，内部调用 LLM 动态解析数据库 Schema 并生成可执行查询；② **本地数据湖 Data Lake**（`Tables 21–22`，实列 **63 个**托管于 S3 并预处理为结构化 `pandas` DataFrame/JSON/PKL 的文件，如 BindingDB、COSMIC 多表、GeneBass、GTEx、GWAS Catalog、DisGeNET 等）。

| 资源类别 | 论文正文宣称（p.6, Fig 1a） | 附录 `Tables 1–30` 逐项实数（p.64–87） | 开源仓库实盘（commit `7748868`） | 差异解释 |
|---|---|---|---|---|
| **专用生物工具** | `150` | `150`（Tables 1–18，不含 DB 查询） | `181`（另有 `3` 个支持/执行工具） | 开源版本发布后持续增补 |
| **数据库 / 查询工具** | `59 databases` | `31` 个 Web API 查询工具 + `63` 个 Data Lake 文件 | `40` 个库查询工具 + `76` 个 Data Lake 文件 | 多份 COSMIC/GeneBass 文件对应同一数据库 |
| **软件包** | `105 softwares` | `105`（Python + R + CLI） | `113`（Python 79、R 12、CLI 22） | 开源版本新增依赖 |

- **`[3]` 独立 LLM 索引号检索器（Sec 2 p.6, Methods p.20, Supp. Notes C p.33–34）**：
  - 每次查询前，系统把全量 Tools、Data Lake、Software Libraries 编号清单送入**另一个独立 LLM（Tool Retriever LLM）**，提示词明确要求 *“Be generous in your selection”*、*“始终保留所有文献搜索工具，有疑虑时宁留勿删”*，并严格只返回三类整数索引列表（`TOOLS: [...]`, `DATA_LAKE: [...]`, `LIBRARIES: [...]`）——**无向量检索或稠密嵌入索引**。
- **`[4]` `Biomni-A1` 动态规划与单标签代码执行闭环（Sec 2 p.6, Methods p.20, Supp. Notes C p.30–33）**：
  - 选定资源子集及 `s3_datalake_uri` 注入主智能体 System Prompt 后，模型首轮先输出带 `[ ]` 空复选框的编号计划；每轮先产出思考与更新后的清单（`[✓]` 完成、`[✗]` 失败并附原因），然后严格**二选一**输出单个互斥标签：
    - `<execute>...</execute>`：默认 Python，首行加 `#!R` 切 R，加 `#!BASH` 切 Shell；必须将调用工具函数的返回结果赋值给变量并 `print()`，将图像存至 `/tmp/agent_outputs/` 并打印绝对路径，沙盒以 `<observe>...</observe>` 回传输出；
    - `<solution>...</solution>`：最终按规定格式或带编号脚注的研究报告交卷。
  - 特别注意 `Fig 1c` 代码截图里仍保留着研发初期旧包名 `from bioagentos.tool.genomics import annotate_celltype_scRNA`。

![Supplementary Notes C 系统提示词原件](images/supp-notes-c-prompts.png)

*Supplementary Notes C（原文 p.30–34，完整拼接原件）：左栏及右栏上部为 Generalist Agent 系统提示词（强制 `[ ]` 动态规划清单、单标签互斥 `<execute>`/`<solution>`、`#!R`/`#!BASH` 标记、研究日志打印规范与三类环境资源注入槽位）；右栏下部为 Tool Retriever LLM 提示词（基于索引号输出资源子集与 8 条“宁宽勿漏”检索守则）。*

---

## 3. 实验评测与消融分析（Sec 2, Fig 2, Methods p.20–22, Supp. Notes A–B, Supp. Figs 1–3, 6–8）

### 3.1 评测设置与基线谱系（p.6–8, p.20–22, Supp. Notes A p.29）

论文对比了 6 类基线与消融变体（主体骨架为 `Claude Sonnet 3.7`）：
1. `LLM`：无工具裸模型；
2. `ReAct`：标准思维链 + JSON function-calling；
3. `ReAct+Code`：增加 Python 执行能力；
4. `ReAct+Literature`（图注作 `ReAct+Lit`）：挂接 PubMed、Google 搜索、URL 与 PDF 抽取；
5. `ReAct+Code+Lit`：同时具备代码与文献检索工具；
6. `Biomni-ReAct`：共享完整 `Biomni-E1` 环境，但将 `Biomni-A1` 的代码规划接口退化回标准 ReAct 工具链。

评测分两层（全部**不做任务专属微调或提示调优**）：
- **通用多选问答基准（Fig 2a）**：
  - **LAB-Bench（DbQA & SeqQA）**：受 API 成本限制，按子任务等比例抽取完整基准的 **12.5%**（`45` 题作开发集用于迭代打磨数据库与工具接口，`315` 题作独立测试集，取 **3 次独立运行均值**，允许拒答）；
  - **Humanity’s Last Exam (HLE)**：从生物/医学 14 个子学科每科最多抽 5 题，共 **52 题**（零开发集直接盲测）。
- **8 项真实生医场景基准（Fig 2b，Methods p.20–22）**：覆盖遗传变异排序（Open Targets Genetics）、GWAS 因果基因定位（Shringarpure et al.）、CRISPR 扰动筛选面板设计（18,939 基因中选最优基因集，IL-2 筛选后扰动效应均值）、单细胞 RNA-seq 细胞类型注释（20k–50k 抽样细胞，由 LLM 语义匹配判定并经人工复核）、患者因果基因排序与罕见病诊断（MyGene2）、药物重定位（TxGNN，按与 EHR 临床超说明书处方的对齐分评分）以及 5 套宏基因组数据集上的微生物组疾病关联分类群分析。

### 3.2 主实验结果与定量核验

![Figure 2 编号红框标注](images/annotated/fig2-benchmarks-boxes.png)

*Figure 2（原文 p.16，编号红框标注版；[原图](images/fig2-benchmarks.png)）：(a) HLE 与 LAB-Bench DbQA/SeqQA 对比；(b) 8 项未见真实生医研究场景下的零样本泛化对比。*

逐框对照从图上与正文核实的定量结果：

- **`[1]` 公开多选问答基准（Fig 2a，p.6–7）**：
  - **HLE Biomedicine（52 题）**：`Biomni` 达 **`17.3%`**（9/52），显著领先裸 `LLM`（`6.0%`）、`ReAct+Code`（`12.8%`）、`ReAct+Lit`（`12.2%`）与 `Biomni-ReAct`（图高 ~`15.3%`）。
  - **LAB-Bench DbQA**：`Biomni` 达 **`74.4%`**，与人类专家基准线 **`74.7%`** 持平，大幅甩开 `ReAct+Code`（`40.8%`）、`ReAct+Code+Lit`（~`39.6%`）及裸 `LLM`（~`14.6%`），也略高于 `Biomni-ReAct`（`72.2%`，见 `Supp. Fig 2`）。
  - **LAB-Bench SeqQA**：`Biomni` 达 **`81.9%`**，高于人类基准 **`78.8%`** 与 `Biomni-ReAct`（~`80.2%`），但同图柱高显示 `ReAct+Code+Lit`（~`82.4%`）与 `ReAct+Code`（~`80.9%`）同样已超过人类线，说明该任务增益主要来自代码执行对序列操作的基础赋能。
- **`[2]` 遗传与功能基因组组（Fig 2b 上排，p.7–8 & Supp. Notes B p.29）**：
  - **Variant prioritization**：`Biomni` 约 `67%`，相对裸 `LLM`（约 `26%`）提升 **`+162%`**、相对 `ReAct+Code`（约 `38%`）提升 **`+78.9%`**、相对 `Biomni-ReAct` 提升 **`+3.0%`**。*(注：`Supp. Notes B` p.29 行文把 `LLM` 与 `ReAct+Code` 的 `+78.9%` 和 `+162%` 写反了，以 `Fig 2b` 柱形与箭头标值为准。)*
  - **GWAS causal gene detection**：`Biomni` 约 `74%`，相对 `LLM` **`+54.2%`**、相对 `ReAct+Code` **`+19.4%`**、相对 `Biomni-ReAct` **`+2.7%`**。*(注：`Supp. Notes B` p.29 同样将该两项基线百分比写反。)*
  - **Perturbation screen design（18,939 基因）**：Post-perturbation Effect 约 `0.62`，领先 `LLM` **`+9.8%`**、`ReAct+Code` **`+13.2%`**、`Biomni-ReAct` **`+23.0%`**；注意此处 `Biomni-ReAct`（约 `0.50`）反而低于裸 `LLM`（约 `0.57`），体现僵化工具链在开放规划上的退化。
- **`[3]` 临床诊断与药物重定位组（Fig 2b 左下+中下，p.7–8 & Supp. Notes B p.29）**：
  - **Patient gene prioritization**：`Biomni` 约 `74%`，相对 `LLM` **`+8.8%`**、相对 `ReAct+Code` **`+19.4%`**、相对 `Biomni-ReAct` **`+5.7%`**。
  - **Rare disease diagnosis**：`Biomni` 约 `86%`，因裸 `LLM` 仅约 `4%` 而放大为 **`21×`**，相对 `ReAct+Code` **`+19.4%`**、相对 `Biomni-ReAct` **`+10.3%`**。
  - **Drug repurposing（纵轴截断为 5.0–6.0）**：`Biomni` EHR 对齐分为约 `5.96`，仅微弱领先 `LLM`（约 `5.88`）**`+1.3%`**、`ReAct+Code`（约 `5.75`）**`+3.6%`**、`Biomni-ReAct`（约 `5.95`）**`+0.2%`**。
- **`[4]` 生信端到端重分析组（Fig 2b 右列，p.7–8 & Supp. Notes B p.29–30）**：
  - **scRNA-seq cell annotation**：语义准确率约 `53%`，裸 `LLM` 因无法直接读取 `.h5ad`/生信矩阵而为 `0%`（故图上标 **`+inf`**），领先 `ReAct+Code` **`+10.3%`**，并大幅甩开 `Biomni-ReAct`（约 `27%`）**`+93.6%`**。
  - **Microbiome disease-taxa analysis（Recall）**：`Biomni` 约 `0.36`，相对 `LLM`（约 `0.07`）为 **`4.8×`**、相对 `ReAct+Code`（约 `0.13`）**`+180.0%`**、相对 `Biomni-ReAct`（约 `0.29`）**`+25.0%`**。*(跨全部 8 项汇总：`Biomni` 宣称相对 `LLM` 平均提升 `+402.3%`、相对 `ReAct+Code` `+43.0%`、相对 `Biomni-ReAct` `+20.4%`。)*

### 3.3 消融实验与执行轨迹机制分析（Supp. Figs 1–2, 6–8）

![Supplementary Figure 1: HLE 引擎底座消融](images/supp-fig1-llm-engine.png)

*Supp. Figure 1（原文 p.49）：HLE 生物医学 52 题上不同底座引擎对比。关键信息：裸模型下 `o1`（`8.65%`）强于 `Sonnet 3.7`（`6.41%`）与 `Sonnet 3.5`（`5.77%`）；但接入 Biomni 框架后出现反转——`Biomni-Sonnet-3-7` 跃升至 **`17.31%`**，`Biomni-Sonnet-3-5` 升至 `7.69%`，而 **`Biomni-o1` 反而跌至 `4.81%`**（低于裸跑 `o1` 和裸跑 `Sonnet 3.5`），说明 `Biomni-A1` 的长系统提示、XML 单标签规范与动态勾选框模板高度适配 `Claude Sonnet 3.7`，对早期 `o1` 推理模型产生明显负向错配。*

![Supplementary Figure 2: 检索器消融](images/supp-fig2-retriever-ablation.png)

*Supp. Figure 2（原文 p.50）：LAB-Bench DbQA 检索器消融对比（虚线为人类 `74.7%`）。关键信息：去掉 LLM 检索器并将全量资源塞入上下文后，`Biomni` 从 **`74.4%`** 骤降 **9.4 个百分点**至 `65.0%`（`Biomni-NoRetriever`），`Biomni-ReAct` 从 `72.2%` 降至 `68.3%`（`-3.9 pp`），证明精准过滤资源子集不仅压缩上下文，也直接避免了上百条工具说明造成的上下文干扰。*

![Supplementary Figure 6: 真实基准三类资源调用统计](images/supp-fig6-resource-stats.png)

*Supp. Figure 6（原文 p.53）：8 项真实基准中每条轨迹调用的独立数据湖文件（上）、软件包（中）与专用工具（下）均值与标准差。关键信息：资源消费呈明确两极分化——知识综合与推理类任务（`gene_perturb`、`patient_causal_gene`、`gwas_causal_gene`、`repurposing`）高频调用工具（均值 `~3.5–4.2`）和数据湖（`~1.4–3.0`）；纯数据分析类任务（`scRNA_annotation`、`microbiome_analysis`）则大量依赖软件包（分别达 `~8.2` 与 `~6.6` 个），其中 `microbiome_analysis` 专用工具与数据湖调用均为 `0`，全靠写代码调用通用生信包完成。*

![Supplementary Figures 7-8: 轨迹长度与步序动作分布](images/supp-fig7-8-trajectory-stats.png)

*Supp. Figures 7 & 8（原文 p.54）：上为 `Biomni` 与 `Biomni-ReAct` 在各任务上的平均步数（约 `6.4–23.5` 步，仅 `crispr_delivery` 约 `6.4` 步，比多数任务更短）；下为前 22 步中各类动作的频次分布——第 1–2 步几乎全由 `Data Query & Retrieval`（绿）与 `Data Extraction & Parsing`（橙）主导，第 3–10 步逐渐过渡到 `Annotation`（蓝）、`Experimental Data Analysis`（紫）等高阶操作，模拟科研人员“先查库拆数、后建模验证”的节奏。*

---

## 4. 三大真实研究与湿实验案例（Sec 2 p.8–13, Figs 3–4, Methods p.22–24, Supp. Notes D–F）

![Figure 3 编号红框标注](images/annotated/fig3-case-studies-boxes.png)

*Figure 3（原文 p.17，编号红框标注版；[原图](images/fig3-case-studies.png)）：(a–d) 穿戴式 CGM 与体温探索；(e–h) 人类胚胎骨骼发育单细胞多组学转录调控网络解析。*

- **`[1]` 案例 1 · 穿戴式传感器与多组学探索（Fig 3a–d, p.8–10, Methods p.22, Supp. Notes D p.36–42, Supp. Figs 4–5）**：
  - **CGM 与体温**：面对 30 名受试者的 458 份异构 Excel 表格（Methods p.22 作 485 份），执行 10 步流程提取餐前 2h/餐后 4h 窗口，报告餐后平均升温 **`2.19 °C`**、中位数 **`1.10 °C`**、范围 **`-0.11 °C` 至 `15.56 °C`**。
  - **睡眠数据（10 人 227 晚）**：平均睡眠 `7.82h`、睡眠效率 `86.86%`、浅睡 `59.09%` / 深睡 `14.88%` / REM `19.02%`，发现周三睡眠效率最高、周日最低，且作息时间一致性比总睡眠时长更强相关于高睡眠质量（周中周末时长差异无显著性 $p=0.52$，平均社交时差 `0.49h`）。
  - **多组学关联**：整合 `652` 脂质组（147 样本）、`731` 代谢组（147 样本）与 `1,470` 蛋白组（20 样本）做交叉相关性、层次聚类与 PCA（见 `Supp. Fig 5`）。
- **`[2]`–`[3]` 案例 2 · 人类胚胎骨骼发育多组学调控网络（Fig 3e–h, p.10–11, Methods p.22–23, Supp. Notes E p.42–46）**：
  - 在 5–11 孕周肩/髋/膝/颅骨等解剖部位的 **`336,162` 核** `snRNA-seq + snATAC-seq`（To et al., *Nature* 2024）上运行约 5 小时多阶段管道（`pySCENIC` → `GRNBoost2` → `cisTarget` → `AUCell` → `ATAC` 染色质可及性过滤，留存率约 10%，各细胞类型保留 566–589 个 regulon）。
  - 复现了 `RUNX2`/`HHIP` 受 `TWIST1`、`LMX1B`、`ALX4` 平衡调控的已知机制，突出 `LimbMes` 最高整体活性与早期/晚期及跨区域差异 regulon，并提炼 `AUTS2`、`ZFHX3`、`PBX1` 为潜在骨骼转录调控因子。

![Figure 4 编号红框标注](images/annotated/fig4-wetlab-cloning-boxes.png)

*Figure 4（原文 p.18，编号红框标注版；[原图](images/fig4-wetlab-cloning.png)）：(a) 开放式分子克隆盲评；(b–c) 靶向人类 `B2M` 的 `lentiCRISPR v2 Blast` 克隆请求与 7 步设计流程；(d) 自动生成的完整 Golden Gate 协议与 `12,816 bp` 重组质粒图谱；(e) 湿实验选择平板菌落与 2 株挑取菌落的 Sanger 测序完全对齐验证。*

![Supplementary Tables 31-32: 克隆协议盲评细则](images/supp-table31-32-cloning-rubrics.png)

*Supp. Tables 31 & 32（原文 p.88）：用于分子克隆开放式回答盲评的 Completeness（完整性）与 Accuracy（准确性）1–5 分细则表。*

- **`[1]` 案例 3a · 开放式分子克隆基准盲评（Fig 4a, p.11–12, Methods p.23–24, Supp. Tables 31–32）**：对比 `LLM (Claude 3.7)`、`Biomni`、生物学硕士（Trainee）与资深遗传学博士后（Expert，5+ 年经验），按盲评细则（1–5 分）打分。从图 `4a` 读回均值：`LLM` 约 `2.89/5`、`Trainee` 约 `3.68/5`、`Biomni` 约 **`4.58/5`**、`Expert` 约 `4.62/5`，耗时上 `Biomni`（图值 ~`6.1` 单位，图注未明标分钟）远少于 `Expert`（~`14.0`）与 `Trainee`（~`21.1`）。
- **`[2]`–`[4]` 案例 3b · 真实湿实验质粒克隆一步验证（Fig 4b–e, p.12, Methods p.24, Supp. Notes F p.46–48）**：
  - 将靶向人源 `B2M` 的 CRISPR sgRNA（`5'-CGCGAGCACAGCTAAGGCCA-3'`）克隆入 Addgene `lentiCRISPR v2 Blast` 质粒：自动识别 BsmBI 酶切位点、设计带粘性末端的正反 oligo、输出磷酸化退火/Golden Gate 组装（37°C/16°C 10 循环）/Stbl3 转化/U6 测序引物/慢病毒转染全套协议及 `12,816 bp` 最终质粒图谱。
  - 实验员**原样照做未作任何修改**（Methods p.24）：次日氨苄抗性平板长出菌落（平板标号 `363`），随机挑取 2 个单克隆摇菌提取质粒并用 Biomni 设计的 U6 引物做 Sanger 测序，峰图与 `B2M_sgRNA + gRNA scaffold` 参考序列 **100% 精确匹配**。

---

## 5. 结论、局限与读者核验批判（Sec 3 Discussion & Reader Critique）

### 作者自述局限（Discussion, p.13–14）
1. **覆盖面仅为生物医学子集**：仍有大量核心生物医学子领域与实验形态尚未纳入当前环境。
2. **近期文献偏差**：Action Discovery 优先采集最新 bioRxiv 预印本，可能遗漏历史上重要但当下较少提及的基础方法与经典技术。
3. **高阶科学思维仍未及专家**：尽管在数据库查询、序列分析与分子克隆接近人类水平，但在需要微妙临床判断、原创实验构想、新分析方法发明或深层生物学综合推理上仍存在明显差距。
4. **未来方向**：引入基于 RL 的持续自改进、更深入的多模态输入（图像/原始信号）以及让 Agent 自主发现并接入新工具与数据库。

### 读者批判与逐页穿透核验（分析，非原文主张）

通读全部 88 页手稿及附录后，发现 6 项在引用、对比或复现实验时必须警惕的实质口径偏差与瑕疵：

1. **文献挖掘规模与实验题数在全文多处自相矛盾**：
   - **文献规模三级跳**：Abstract（p.2）与 Introduction（p.4）写从 *“tens of thousands of publications”* 挖掘动作；Sec 2（p.5）与 `Fig 1a` 为 25 学科 × 100 篇 = **2,500 篇**；Methods（p.19 行 369）却写成 *“100 recent publications from the year 2024 at biorxiv”*。
   - **克隆题库与人类基线口径打架**：Sec 2（p.11）与 `Fig 4a` 写 **10 道**克隆场景、对比 **2 名**人（1 名硕士生 + 1 名博后）；Methods（p.23 行 522–529）却写 **20 道**任务、招募 **3 名**人类专家并计算全部 20 题均值（p.24 行 545）。
2. **案例 2（骨骼多组学 GRN）并非“零模板自主规划”，且实跑疑似读取既有中间产物**：
   - 主文 Sec 2（p.10）称 Biomni *“autonomously planned and executed a ten-stage analysis pipeline”*；但查 `Supplementary Notes E`（p.42–44）原始用户 Prompt，人类实际上已提供了长达两页的 **9 节带步骤号、阈值（`DE padj < 0.05 AND DA padj < 0.05`、`<20 target genes`、`min depth 20k`、`log2 fold >= 1.5, FDR<0.05`）、输出文件名乃至 Python 代码片段（`adata_ct = adata[...]`; `print(...)`）的详细操作食谱**，且给定了工作目录 `{PATH}/buffer_o3_run6/`。
   - 更关键的是，Agent 输出报告（p.44 行 745 `1. Inventory`）直接写 *“Located all necessary files including adjacency matrices, pruned edges, regulon tables, and AUCell data for 10 distinct cell types”*——表明该次报告生成环节实为读取预先算好/缓存目录里的中间文件再作汇总分析；且 `Fig 3h` 声称 `PBX1` 与骨骼发育“无先前关联”（*“despite no previous association with skeletal development”*），而同一页正文（p.11 行 264–265）却自己引用文献 `[26]` 称 *“PBX1 is a well-established skeletal regulator”*。
3. **案例 1（穿戴式体温）混入传感器脱落伪影且核心/皮肤体温口径混用**：
   - 正文 p.9 称系统从“血糖峰值推断进餐事件”，而附表原始报告（p.36–37）明确写因缺少实际进餐时间，是从**体温上升**反向推断潜在进餐窗口（即用同一温度变量既检出事件又算升温幅度的循环筛选）。
   - `Fig 3c` 左图清晰显示受试者 `61843-024` 体温多次骤降至 `~20 °C` 后瞬间回弹至 `~36 °C`（典型体表贴片摘戴/脱落伪影），直接导致右侧直方图拖出 **`+15.56 °C` 生理不可能的体温跃升长尾**并将均值拉高到 `2.19 °C`（中位数仅 `1.10 °C`）。此外 `Fig 3d` 错把 Methods（p.22）写明的 **皮肤温度（skin temperature）** 表述为 **核心体温（core body temperature）**，文件数正文写 `458`（p.8, Fig 3a）而 Methods（p.22）写 `485`，睡眠任务 Prompt（p.39 行 736）还残留未改干净的 *“explore the omics data”* 粘贴笔误。
4. **“+402.3%” 平均相对提升受近零基线分母放大，且 `Supp. Notes B` 多处数据与 `Fig 2b` 颠倒**：
   - 8 项任务中，裸 `LLM` 在 `scRNA-seq annotation` 得 `0%`（`+inf`，显然未计入均值计算）、`Rare disease diagnosis` 仅 ~`4%`（`21×`）、`Microbiome` 仅 ~`0.07`（`4.8×`），极小分母显著拉高了相对百分比均值；而在接近常识/文献上限的 `Drug repurposing` 上，`Biomni` 仅领先裸 `LLM` **`+1.3%`**、领先 `Biomni-ReAct` **`+0.2%`**。
   - `Supp. Notes B`（p.29–30）在文字复述 `Variant prioritization`、`GWAS causal gene`、`Patient gene`、`Drug repurposing` 与 `Microbiome` 时，多处把 `LLM` 与 `ReAct+Code` 的相对增益百分比写错或互换（须以 `Fig 2b` 图面标值为准）。
5. **底座强弱与 Harness 错配风险及未披露成本账单**：
   - `Supp. Fig 1` 暴露出 `o1` 在裸模型阶段强于 `Sonnet 3.7`（`8.65%` vs `6.41%`），套入 `Biomni-A1` 后反而跌到 `4.81%`（掉分过半），提示长系统提示与严格 XML 标签约束对不同推理模型范式的迁移脆性。
   - 全文未系统汇报单题 API 费用、Token 消耗及运行时长分布（仅因 API 成本把 `LAB-Bench` 截缩至 12.5% 抽样并用 `45` 题做接口调试）。
6. **跨文献横向定位**：
   - 相比 [InsightPro](../%5BArxiv%202611.40962%5D%20InsightPro%20%28%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/)（离线将 25.6 万篇文献蒸馏为跨论文 `insights`/`problems` 图谱驱动科研构想）和 [Google-ERA](../../RSI/%5BNature%202026%5D%20Google-ERA%20%28DeepMind-Harvard-MIT%29%20%E2%9C%85%E2%AD%90/)（`Flat UCB` 树搜索 + 思路两两重组演化科学软件），`Biomni` 主攻“离线把文献拆成可调用函数库 + 在线单一检索规划写代码执行”，缺乏跨任务经验自我演化闭环与如 [NatureBench](../../Evaluation-Benchmark/%5BArxiv%202606.24530%5D%20NatureBench%20%28%E6%B8%85%E5%8D%8E-Harvard%29%20%E2%9C%85%E2%AD%90/) 那样的防泄漏/等算力隔离校准。

---

## BibTeX

### 正式发表版（*Science* 2026，核自 Crossref `10.1126/science.adz4351`）

```bibtex
@article{huang2026biomni,
  title={Autonomous biomedical research with an artificial intelligence agent},
  author={Huang, Kexin and Zhang, Serena and Wang, Hanchen and Qu, Yuanhao and Lu, Yingzhou and Li, Ryan and Roohani, Yusuf and Qiu, Lin and Cao, Shiyi and Li, Gavin and Zhang, Junze and Yin, Di and Wierenga, Rick and Kavi, Deniz and Liu, Sherry and She, Tianwei and Marwaha, Shruti and Carter, Jennefer N. and Zhou, Xin and Wheeler, Matthew T. and Bernstein, Jonathan A. and Wang, Mengdi and He, Peng and Zhou, Jingtian and Snyder, Michael P. and Cong, Le and Regev, Aviv and Leskovec, Jure},
  journal={Science},
  volume={393},
  number={6813},
  pages={eadz4351},
  year={2026},
  month={aug},
  doi={10.1126/science.adz4351},
  url={https://doi.org/10.1126/science.adz4351}
}
```

### 预印本 / 官网完整手稿版（`biomni.stanford.edu/paper.pdf`，88 页，对应 bioRxiv `10.1101/2025.05.30.656746`）

```bibtex
@article{huang2025biomni_biorxiv,
  title={{Biomni}: {A} General-Purpose Biomedical {AI} Agent},
  author={Huang, Kexin and Zhang, Serena and Wang, Hanchen and Qu, Yuanhao and Lu, Yingzhou and Roohani, Yusuf and Li, Ryan and Qiu, Lin and Li, Gavin and Zhang, Junze and Yin, Di and Marwaha, Shruti and Carter, Jennefer N. and Zhou, Xin and Wheeler, Matthew and Bernstein, Jonathan A. and Wang, Mengdi and He, Peng and Zhou, Jingtian and Snyder, Michael and Cong, Le and Regev, Aviv and Leskovec, Jure},
  journal={bioRxiv},
  year={2025},
  month={jun},
  doi={10.1101/2025.05.30.656746},
  url={https://biomni.stanford.edu/paper.pdf}
}
```
