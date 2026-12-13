# SUPER: Evaluating Agents on Setting Up and Executing Tasks from Research Repositories

| 元信息 | |
|---|---|
| **标题** | SUPER: Evaluating Agents on Setting Up and Executing Tasks from Research Repositories |
| **作者** | Ben Bogin¹'², Kejuan Yang², Shashank Gupta¹, Kyle Richardson¹, Erin Bransom¹, Peter Clark¹, Ashish Sabharwal¹, Tushar Khot¹ |
| **机构** | ¹Allen Institute for AI (AI2) · ²University of Washington |
| **发表** | **EMNLP 2024 Outstanding Paper**（*Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pp. 12622–12645 · [ACL Anthology](https://aclanthology.org/2024.emnlp-main.702/) · [Camera-Ready PDF](https://aclanthology.org/2024.emnlp-main.702.pdf) · DOI: [`10.18653/v1/2024.emnlp-main.702`](https://doi.org/10.18653/v1/2024.emnlp-main.702)） |
| **arXiv** | [arXiv:2409.07440](https://arxiv.org/abs/2409.07440)（2024-09-11；注：arXiv 摘要记 Auto 集为 602 题，EMNLP 2024 正式版为 604 题） |
| **代码 / 数据** | [GitHub: allenai/super-benchmark](https://github.com/allenai/super-benchmark) |
| **类型** | 基准与实证剖析论文（面向低星长尾科研代码仓的端到端环境搭建与实验执行基准 + 三层任务体系 + 基线 Agent 错误解剖） |

> **当前深度**：完整精读（通读 EMNLP 2024 正式版 24 页全正文 §1–5、Limitations/Ethics 与 Appendices A–E；提取 7 张高清核心图表并对 Figure 1、Table 1、Tables 5–6 作零遮挡编号红框标注与逐框精讲）。

---

## 一句话总结

针对已有编码基准大多只测单函数合成、已配好环境的高星库补全或 GitHub 修 Issue、却鲜少考察研究者在“文档缺失、依赖过时且无现成环境”的真实长尾科研代码仓（low-profile repositories）中从零搭环境并跑通实验的空白，本文提出 **SUPER** 基准，构建了三层互补题集：**Expert（45 个端到端人工验证任务，均值 `44.3` 非注释代码行 / `14.4` cells）**、**Masked（从金解中掩码抽出的 `152` 个聚焦子问题）** 与 **Auto（GPT-4o 自动筛选生成、抽检可行率 `81%` 的 `604` 个开发任务）**，其源仓库 GitHub 中位 star 仅 **`14 / 14 / 23`**（对比 DS-1000 `35,309`、SWE-bench `12,557`、ML-Bench `9,632`），并在 `Modal` 沙盒中以融合 bash 与有状态 Python 的 Jupyter 引擎结合「最终结果精度（`±10^-2`）+ 阶段里程碑（Landmarks）」双指标评测。实验表明该任务远未解决：**最强模型 `GPT-4o` 在 `Expert` 端到端任务上最高仅 `16.3%` 精度（`SWE-Agent`；`ReAct-SUPER` `14.4%` 但里程碑达 `42.6%`），在 `Masked` 子问题上仅 `46.1%` 精度（里程碑 `74.9%`）**；开源模型（`Llama 3.1 70B` `5.6%–6.1%`、`Mixtral 8x22B` `1.1%–3.3%`）与弱闭源模型（`GPT-4o mini` `3.3%–5.6%`）几乎全面失灵，且错误分析揭露 Agent 在有明确报错信息的子问题上表现尚可（`CPU` `73%`、`Issue` `61%`、`Dependencies` `54%`），而在需要读懂仓内代码结构与定制数据的开放式子问题上急剧跌落（`Data` `27%`、`Configuration` `38%`、`Goal` `43%`）。

---

## 核心贡献

1. **提出面向低星长尾科研代码仓的端到端执行基准 SUPER 及三层任务体系（§3, Figs 2–3, Tables 1–3）**：从 Papers With Code（2021+、Text 模态）抽取中位 star 仅 `14`（均值 `224`）的 45 个真实研究仓，由 Upwork 预筛专家在 Colab 写出确定性解（共投入 `$6,580` 收集 50 题、严格复现筛选保留 45 题）构成 **Expert（45 题）**；仿照完形填空/MLM 提出 **Code Masking** 拆出 7 类共 **`152` 个聚焦子问题**构成 **Masked** 集解决端到端奖励过于稀疏的爬坡难题；并自动流水线从 `5,915` 仓筛出 **`604` 题 Auto 集**（中位 star `23`，抽检 `81%` 可行）支撑后续开发与强化/微调训练。
2. **构建“Bash + 有状态 Python”混合 Jupyter 执行引擎与双轨评价协议（§3, §3.1.2, §3.3.2, App. E）**：区别于只支持纯 shell（SWE-bench）或纯 Python（MLAgentBench）的沙盒，SUPER 以 Jupyter notebook cell 为执行单元同时保留变量状态与系统命令行能力，并引入容错编辑原语（`edit` 工具提供缩进/空白差异提示与多匹配歧义定位）；评测端设计 **Accuracy（对照确定性金解误差 `≤ 10^-2`）+ Landmarks（人工抽取 2–6 个关键日志里程碑输出）** 度量部分进展，并在无金解的 Auto 集上以 `Script-Executed`（无异常且持续运行 `≥ 10s`）作为代理指标（在 Masked 集实证与 `Landmark > 0.5` 一致率达 `90%`、与 Accuracy 一致率 `69%`）。
3. **系统横评 3 套 Agent 脚手架 × 4 类闭/开源大模型，揭露能力上限与强弱模型工具反转（§4.1–4.2, Tables 4–7）**：在 `30 min` / `400k–600k` input tokens 预算下，端到端 `Expert` 最高仅 **`16.3 ± 2.1%`**（`SWE-Agent + GPT-4o`），`Masked` 最高 **`46.1%`**；加装结构化 `edit` 工具令 `ReAct` 升至 `ReAct-SUPER`（Masked `37.0% → 41.6%`、Landmarks `65.7% → 72.5%`），但 `k=3` 次 `Reflexion` 反思重试仅带来微弱增益（`41.6% → 45.4%`）；同时发现弱模型（`GPT-4o mini`、`Llama 3.1 70B`）使用复杂 `SWE-Agent` 文件界面反而明显劣于简洁的 `ReAct-SUPER`（Masked 上 `27.0% vs 31.5%`、`17.4% vs 22.8%`）。
4. **按子问题类型与轨迹行为剖析科研代码 Agent 核心短板（§4.3, Table 3）**：证明模型精于“故障驱动式修复”（CPU `73%`、运行时报错 `61%`、依赖降级 `54%`），却拙于“先读仓再改配置/数据”（`Data` 均需 `22.7` 金解行，准确率仅 `27%`），频繁跳过源码阅读、幻觉命令行参数（如编造 `n_examples=10`）并在选错路径后固执试错至预算耗尽。

---

## 对我们的用处

- **基准构建范式：用「低星长尾仓 + 强制改数据/限算力 + Expert/Masked/Auto 三层切分 + Accuracy/Landmarks 双指标」破除记忆作弊与稀疏信号**：高星流行库极易被预训练语料背诵且文档完善，压低选仓 star 数（中位 `14`）并要求“迁移到新数据集或受限 CPU/10 样本切片”能在单题 `2–3` 美分算力成本下逼出真正的仓库阅读与调试能力；同时把端到端长轨迹按功能块掩码拆成带 `pre-executed` 前缀的 `Masked` 子问题，并辅以里程碑指标与经过真值校准的代理指标（`90%` / `69%` 一致率），为稀疏长程基准提供了可落地的阶梯式诊断框架。
- **Agent 脚手架与工具设计：混合状态执行 + 容错编辑反馈 + 工具复杂度与底座匹配**：`ReAct-SUPER` 相比纯 `sed` 命令行带来的 `+4.6 pp` 增益（`App. E` 针对空白符差异与重复匹配返回具体修改建议）以及 `SWE-Agent` 在 `GPT-4o mini / Llama 3.1 70B` 上的负向反转提示我们：编辑原语的局部纠错反馈极具性价比，但给较弱模型堆叠过多导航/滚动状态工具反而会稀释推理并诱发失败。
- **EMNLP Outstanding Paper 论文写作、版面排布与 Section 2 对比表匠心剖析（方法论借鉴）**：
  1. **首图即任务心智模型（p.1 `Figure 1`）**：摘要尚未读完，右栏首图直接用「研究者需求便签 → 3 段蓝色阶段侧边栏（Setup / Resolving Issues / Executing）→ 真实带错终端输出与 `transformers` 降级」一图交代全部任务挑战，零抽象口号，5 秒让审稿人看懂研究动机。
  2. **Section 2 前置卡位 + 紧凑 `✓/✗` 混合定量表（p.2–3 `§2` & `Table 1`）**：本文不把 Related Work 放到篇末，而是紧跟 Introduction 设为 **Section 2**，并在第 3 页通栏顶部放 `Table 1`——先用 4 行定性 `✓/✗`（`Repo. understanding`、`Requires repo setup`、`Outcome-based evaluation`、`Low-profile repositories`）锁定唯一生态位，紧接着第 5 行用缩进子行 `↳ Median stars` 给出数量级硬证（`14/14/23` vs `9,632–35,309`），再以一道虚线分隔出规模行（`# source repositories` / `# problems`）。这种“定性互斥矩阵 + 关键反驳指标量化 + 虚线分层规模”的紧凑表格把整个 Related Work 的论证压缩到不到半页，审稿人翻过第 3 页即已完全信服工作必要性。
  3. **9.5 页克制叙事与全透明附录账本（p.3–10 & App. A–E）**：正文节奏高度紧致（§3 先用 `Table 2` 一次讲清三套集子定位，再用“降算力约束反而增加工程挑战”预先化解 CPU 设定质疑；§4 用三张短表分清 Expert / Auto / Masked 并附 `Table 7` 反驳“多重试几次就行”；§5 后紧跟诚实具体的 Limitations 引用 `tinyBenchmarks` 等回应 45 题样本量质疑），而把所有可审计细节——45 个仓完整 URL 与 star 截图日（`Table 8`）、专家时薪与 `$6,580` 总账（`App. D`）、完整 Prompt 与 `50k/500` 截断规则（`App. C`）、专家指南原图（`Figs 4–6`）——全部沉入 11 页附录，是高信噪比 Benchmark 论文的典范写法。

---

## 1. 背景、问题定义与相关工作定位（§1–2, Fig 1, Table 1）

![Figure 1 编号红框标注](images/annotated/fig1-task-example-boxes.png)

*Figure 1（EMNLP 2024 p.1 / p.12622，编号红框标注版；[原图](images/fig1-task-example.png)）：以 `MEZE` 优化器仓库为例展示科研任务全链路执行轨迹（每个交互 cell 可同时包含 `!bash` 命令与 Python 代码，且共享状态）。*

- **`[1]` 用户需求与实验配置准备（`Setting up the experiment`）**：顶部研究者给出自然语言目标（使用 MEZE 论文代码在自带数据上训练并汇报验证集精度），Agent 依次执行 `!pip install -r requirements.txt`、用 `!gdown` 下载 Google Drive 数据集到 `/content/dpt/my_data.csv`，并调用 `edit data_utils.py` 将原写死的 `'glue', 'mrpc'` 替换为加载本地 `'csv'` 文件。
- **`[2]` 环境排错与隐性依赖修复（`Resolving issues`）**：直接运行 `!python run.py` 触发 `ImportError: cannot import name 'default_hp_search_backend'`；Agent 根据报错推断是仓内未锁定版本的 `transformers` 过新（刚装了 `4.40.2`），主动降级为 `transformers==4.28.1` 排除版本冲突。
- **`[3]` 复现执行与指标上报（`Executing & Reporting metrics`）**：重跑 `run.py` 后等待日志输出 `{'dev_accuracy': 0.27}`，最终提取并按要求结构化回报结果 `0.27`。

![Table 1 编号红框标注](images/annotated/table1-benchmark-comparison-boxes.png)

*Table 1（EMNLP 2024 p.3 / p.12624，编号红框标注版；[原表](images/table1-benchmark-comparison.png)）：SUPER 与四项最相关代码执行基准在核心挑战维度、仓库流行度及规模上的对比。*

- **`[1]` 能力维度三元闭环对比**：`DS-1000` 仅测流行数据科学库片段无仓级理解与环境搭建；`ML-Bench (Agent)` 虽需读仓与搭环境，但仅看生成命令而不校验最终实验结果是否正确（`Outcome-based evaluation = ✗`）；`MLAgentBench` 聚焦单脚本 ML 调优（不需要读懂并搭建任意外部仓）；`SWE-bench` 则已由基准方预先配好固定环境容器，无需 Agent 从零装环境（`Requires repository setup = ✗`）。唯独 **SUPER** 同时覆盖全部三项。
- **`[2]` 决定性差异轴——低星长尾仓（`Low-profile repositories` & `↳ Median stars`）**：这是 Table 1 最出彩的定量锚点——`DS-1000`（`35,309`）、`SWE-bench`（`12,557`）和 `ML-Bench`（`9,632`）均取自高维护明星仓，文档齐全且预训练命中率高；SUPER 源仓中位 star 仅为 **`14 / 14 / 23`**（`Expert / Masked / Auto`），高度还原科研“in-the-wild”缺文档、缺版本号、环境脆弱的真实常态。
- **`[3]` 三层数据集规模对照**：虚线以下以统一斜杠格式 `45/45/604`（源仓库数）与 `45/152/604`（题数）并列交代三个子集体量，与单层基准形成清晰对照。

---

## 2. 三层基准构建与双轨评测体系（§3, Figs 2–3, Tables 2–3, App. A–B & D）

| Set | # | Solutions | Evaluation | Purpose |
|---|---:|:---:|---|---|
| **Expert** | 45 | ✓ | Solution-based | Benchmark |
| ↳ **Masked** | 152 | ✓ | Solution-based | Benchmark, analysis |
| **Auto** | 604 | ✗ | Proxy | Development |

*Table 2（EMNLP 2024 p.4 / p.12625）：SUPER 基准的三大题集分工。*

- **统一 Jupyter 混合执行引擎（§3 `Environment Setup`）**：此前环境往往割裂系统命令（如 SWE-bench 偏 shell）与 Python 状态（如 MLAgentBench 偏 Python），而科研仓既要 `pip`/`git`/`gdown` 等 shell 操作，又需跨步保持 Python 变量与文件状态。SUPER 改以 **Jupyter notebook** 作为统一执行引擎，每个 cell 可混写 Python 或 `!bash`/`%magic`，状态跨 cell 持久保留并返回字符串观测。

![Figure 2: Construction pipeline](images/fig2-construction-pipeline.png)

*Figure 2（EMNLP 2024 p.4 / p.12625）：Expert 集与 Masked 集的三步构建流水线（PwC/arXiv/GitHub 选仓写题 → Upwork/Jupyter 专家解 → 掩码抽题）。*

- **Expert 集构造与双指标评测（§3.1, Table 9, App. A & D）**：
  - **选仓与出题（§3.1.1）**：从 Papers With Code（2021 年及以后、`Text` 模态）抽样开源仓，人工编写两类任务——复现原论文实验或迁移到**未在文档直接支持的新数据集/模型**（通过 HuggingFace Datasets 或 Google Drive 提供数据），每题明确规定 `(1) GitHub 仓库`、`(2) 任务目标`、`(3) 严格 JSON 返回格式` 与 `(4) 实现细则`（超参等）。
  - **故意压低算力但不降难度**：强制所有任务可在 **CPU 上 ≤ 10 分钟**内跑完（如限定 `gpt2-small`、前 10 条样本、1 个 epoch）——这不仅让评测廉价快速，反而逼迫 Agent 去代码里寻找数据加载器截断位置与移除 `.cuda()`。
  - **专家标注与复现验证（App. D）**：先用试点题过滤 Upwork 候选人，以 **$30–$40/小时**（单题限时 4h + 最多加时 2h）在 Google Colab 收集 50 份解（总花费 **$6,580**），要求提交 notebook、commit hash、全部依赖最终版本及未明说决策；作者逐一复跑验证，淘汰需改系统 Python 版本等无法在 Jupyter 稳定复现的任务，保留 **45 题**（重复多次结果误差 `≤ 10^-2`）。45 题金解平均含 **`44.3` 非注释代码行（LOC）与 `14.4` 个 cells**（脚注 3 指出 Agent 实际交互步数通常远高于此，因人类可用 IDE/浏览器读文件而 Agent 需命令行翻找且专家删去了试错失败 cell）。
  - **双指标评估（§3.1.2）**：① **Accuracy**——对比 Agent 提交结构化答案中各数值/字符串与金解的一致比例（浮点容差 `10^-2`），不限死实现路径；② **Landmarks**——每题人工从金解日志提取 **2–6 个里程碑输出模式**（均值 `3` 个，如 `Loading data... 100%`、`*** training completed ***`），统计运行输出命中的比例，用来刻画“完成大半但最后没交出正确结果”的中间进展。

![Figure 3: Masked sub-problem extraction](images/fig3-masked-extraction.png)

*Figure 3（EMNLP 2024 p.5 / p.12626）：Code Masking 子问题抽取示意——从端到端金解（左）移除某功能对应非连续 cells（中），将无依赖的前置 cells 设为预执行前缀并定义子目标（右）。*

- **Masked 编码子问题抽取（§3.2）**：针对端到端任务链路过长、成功率过低难以区分模型细微进步的痛点，作者仿照完形填空（Cloze）与 MLM 从 45 个金解中手工抽取 **`152` 个独立子问题**：先按职责分组识别出某类 cells（如图中橙色 `Issue solving`），将其整块掩码移除，保留不依赖它的前置 cells 作为 **`pre-executed` 历史上下文**预先在容器内执行（固定思想标记为 `[pre-executed by the user]`，App. C.1），再要求 Agent 完成剩余聚焦目标（沿用原题目标答案与里程碑评分）。

![Table 3: Distribution of sub-problem categories](images/table3-subproblem-categories.png)

*Table 3（EMNLP 2024 p.7 / p.12628）：152 个 Masked 子问题的 7 大类别占比、平均金解代码行数（Gold LOC）与典型操作示例。*

- **Auto 自动生成集与代理指标（§3.3, App. B）**：从 `5,915` 个 PwC 仓库（2021+, Text）先经脚本剔除克隆失败、含 OpenAI/Anthropic 等外部 API 导入或无 README 者，再用 `GPT-4o` 逐仓审校 4 个条件（支持列表内常见数据集、可跑 CPU、支持 BERT/T5/GPT-2 等小模型族、README 含可执行示例）缩至 **`1,006` 仓**；第二步再让 `GPT-4o` 按 README 生成锁定最小模型（如 `t5-small`、`opt-125m`、`pythia-70m`、`gpt2`）与具体入口脚本的任务，过滤无效入口后得到 **`604` 题**（全部来自独立仓库，中位 star `23`）。人工抽查 100 题显示 **`81%` 可行**（其余 19% 主因外链失效、缺代码或生成/判别任务错配）。由于没有金解，使用 **`Script-Executed`**（目标脚本无异常报错且运行至少 `s = 10` 秒，App. B.2）作启发式代理指标。

---

## 3. 实验设置、基线设计、主结果与消融（§4.1–4.2, Tables 4–7, App. C & E）

- **沙盒环境、预算与截断策略（§4, App. C.1）**：所有任务跑在并发沙盒 **Modal** 上，单题计算耗时上限 **30 分钟**（不计 API 延迟），输入 token 上限 Masked 集 **`400k`**、Expert 与 Auto 集 **`600k`**；Modal 算力单题仅 **`2–3` 美分**。为防训练/安装日志（单步可达 `10k–40k` tokens）撑爆窗口，所有 Agent 统一采用截断：最近一步保留末尾 `50k` 字符，更早步骤只保留末尾 `500` 字符（App. C.1）。官方验证金解轨迹连续 3 次重跑在全部指标上均得 `100%`。评测覆盖 `GPT-4o (gpt-4o-2024-08-06)`、`GPT-4o mini (gpt-4o-mini-2024-07-18)` 与经 Together.ai 部署的 `Llama 3.1 70B`、`Mixtral 8x22B`（解码温度 `0.2`）。
- **三类 Agent 基线与容错 `edit` 原语（§4.1, App. C & E）**：
  - `ReAct`：标准 `<thought, action, observation>` 循环，仅允许执行 bash/Python cell（修改文件往往退化为极易出错的 `sed` 单行替换）。
  - `ReAct-SUPER`：在 ReAct 基础上增加受 SWE-Agent ACI 启发的 **`edit` 工具**（接收文件名 + `<BEFORE_EDIT>` 原文 + `<AFTER_EDIT>` 新文）。App. E 专门设计了两层纠错反馈——若因前后空格/缩进差导致原文未命中，工具直接返回带精确空白的实际匹配行提示；若出现 `k > 1` 处重复，则返回前两处含上下文片段提示补充 1–3 行消歧（作者脚注 5 注明早期实验显示基于行号的编辑远不如原文内容替换）。
  - `SWE-Agent`：将原 SWE-Agent 移植到 SUPER 的 Jupyter 环境并对齐提示词Tips（保留窗口式文件查看、滚动、`goto`、编辑与单一命令约束，App. C.3）。

![Table 4: Results on Expert](images/table4-expert-results.png)

*Table 4（EMNLP 2024 p.8 / p.12629）：Expert 集（45 题）主实验结果；`GPT-4o` 为 3 个随机种子均值±标准差。*

![Tables 5 & 6 编号红框标注](images/annotated/table5-6-auto-and-masked-boxes.png)

*Tables 5 & 6（EMNLP 2024 p.9 / p.12630，编号红框标注版；[原表](images/table5-6-auto-and-masked.png)）：Auto 集 250 题子集代理分（上 `Table 5`）与 Masked 集 152 题全量对比（下 `Table 6`）。*

- **`[1]` Auto 代理集对强模型排名一致性（`Table 5`）与 `SWE-Agent` 脆弱性**：在 250 题 Auto 上，`GPT-4o` 下 `ReAct-SUPER`（`18.8%`）与 `SWE-Agent`（`18.0%`）显著高于 `ReAct`（`14.0%`），与人工标注集一致；但在 `GPT-4o mini` 上 `SWE-Agent` 暴跌至 `5.2%`（低于 `ReAct` `16.0%` 与 `ReAct-SUPER` `14.8%`），暴露弱模型难以驾驭复杂文件窗口指令。
- **`[2]` 旗舰模型 `GPT-4o` 在 `Masked`（`Table 6`）与 `Expert`（`Table 4`）上的结构分化**：在 152 题 Masked 上，`SWE-Agent` 拿到最高精确率 **`46.1%`**（Landmarks **`74.9%`**），高出 `ReAct-SUPER`（`41.6% / 72.5%`）`+4.5 pp` 且明显领先 `ReAct`（`37.0% / 65.7%`、`edit` 动作贡献 `+4.6 pp` 精度与 `+6.8 pp` 里程碑）。然而一旦拉回端到端 `Expert` 集（`Table 4`），`SWE-Agent + GPT-4o` 精度骤降至 **`16.3 ± 2.1%`**（Landm. `36.8 ± 2.3%`），反而是工具更轻量的 `ReAct-SUPER + GPT-4o` 取得了更高的里程碑完成度 **`42.6 ± 2.9%`**（精度 `14.4 ± 2.2%`）。
- **`[3]` 次级与开源模型普遍触底及跨模型工具交互反转**：`GPT-4o mini`、`Llama 3.1 70B` 与 `Mixtral 8x22B` 在 `Expert` 集精度全部跌至 **`1.1%–6.1%`**（`Mixtral + SWE-Agent` 里程碑 `0.0%`）；在 `Masked` 上 `GPT-4o mini` 与 `Llama 3.1 70B` 用 `ReAct-SUPER`（`31.5%` / `22.8%`）均稳定反超 `SWE-Agent`（`27.0%` / `17.4%`），说明复杂 ACI 工具只在最前沿推理底座上产生正净收益。

| Agent (`GPT-4o` on `Masked`) | Acc. | Landm. |
|---|---:|---:|
| `ReAct-SUPER`（单次完整预算） | 41.6 | 72.5 |
| `Reflexion`（`k=3` 次尝试，每次 `1/3` token 预算） | 45.4 (`+3.8`) | 76.6 (`+4.1`) |

*Table 7（EMNLP 2024 p.9 / p.12630）：反思重试消融结果——失败后反思再试可略微拉升提交率与精度，但仍远不足以弥补代码理解缺口。*

---

## 4. 错误归因、代理指标核验与成本账本（§4.3, App. A.1 & D）

- **按子问题类别的失败剖析（§4.3 & Table 3）**：结合 `Table 3` 的 7 大类拆解 `Masked` 表现（按文中 §4.3 报告了 6 个主要类别的精度；占 `2.6%` 的 `Other` 类未单列）：
  - **高分“报错驱动型”子问题**：`CPU`（移除 `.cuda()`）达 **`73%`**、`Issue`（修 PyTorch 张量形状/导包错误）达 **`61%`**、`Dependencies`（版本降级等）达 **`54%`**。共同特征是终端有具体、指向明确的异常栈或报错信息，Agent 可直接对照修补。
  - **低分“源码理解与改写型”子问题**：**`Data` 仅 `27%`**（恰是 `Table 3` 中金解最长的一类，均需 **`22.7` 行代码**，涉及自建 reader、改列名与样本截断）、`Configuration` 仅 **`38%`**、`Goal` 仅 **`43%`**。
  - **微观行为缺陷**：面对仓内配置与数据问题时，Agent 常常**跳过仔细阅读仓库源码**，转而直接幻觉不存在的 CLI 参数（例如凭空加上 `--n_examples=10`），或遗漏脚本现成可用的命令行参数而强行硬改源码失败；一旦锁定某条错误思路，几乎不会主动回溯换方案，直至触及预算或超时。
- **`Script-Executed` 代理指标实证有效性（§4.3, App. B.2）**：拿 `ReAct-SUPER` 在 Masked 集上的真实轨迹检验 `s=10s` 无异常执行代理指标，发现其与 **`Landmark > 0.5` 一致率达 `90%`**，与 **`Accuracy` 一致率达 `69%`**。两大分歧来源分别是：① 脚本核心实验已跑完拿到答案，却在收尾画图等无关代码处抛异常（代理判错、实际可得分）；② 脚本虽然无异常运行超过 10 秒，但因配置错误提前退出或未产生所需指标（代理误判通过）。
- **仓库流行度账本与成本透明度（App. A.1 `Table 8` & App. D）**：
  - `Table 8`（p.14）逐一公开 45 个目标仓库的 GitHub URL 与 2024-09-03 实测 star 数（分布极广且高度长尾：从 `0` star 的 `conv_graph` / `UnsupervisedHierarchicalSymbolicRegression`、`1–6` star 的 `quantifying-stereotypes` / `pira` / `upet` 到 `1,016–2,826` star 的 `MeZO` / `PET` / `ColBERT`，45 仓均值 `224`、中位 **`14`**；604 个 Auto 仓均值 `96`、中位 **`23`**）。
  - **成本账本**：在线沙盒跑单题（不含大模型 API 费）仅 `2–3` 美分；而高质量人工端到端解的构造门槛极高，总标注支出 **`$6,580`** 换得 50 份初解与 45 个最终有效任务（约 **`$146`/有效任务**，Upwork `$30–$40/h`），直接证明了构建 `Masked` 放大利用率（45→152）与 `Auto` 自动生成的必要性。

---

## 局限性与审视

1. **原文已披露的三大边界（Limitations, p.10）**：① **评测规模较小**（Expert 45 题、Masked 152 题，但文中对比 HumanEval 164 / ClassEval 100 / Bamboogle 125 并援引 `tinyBenchmarks` 说明高质量百题规模的有效性及 `Auto 604` 对防过拟合的补充）；② **语言与模态单一**（仅 Python 与 PwC `Text` 模态仓库，未覆盖 C++/CUDA 扩展或视觉/多模态仓）；③ **外部网络资源耦合**（执行中实时依赖 GitHub、PyPI 与 Google Drive 可达性，尽管基准固定了 commit hash 与依赖清单及基础 Docker 镜像，仍难以像全离线镜像那样免疫多年后的上游源失效）。
2. **审读补充视角（基于原文方法论与实验口径）**：
   - **CPU + 10 样本切片的保真度权衡**：为把 Modal 计算压缩到 10 分钟、2–3 美分，任务统一禁用了 GPU 并缩小模型/样本量；这一做法虽额外考验了去掉 `.cuda()` 与截断数据加载的能力，却也刻意滤除了多卡分布式通信、NCCL、显存 OOM 调优与混合精度/CUDA kernel 编译等真实科研排错中最棘手的一类问题。
   - **单次运行方差覆盖与提示词信息不对称风险**：`Table 4` 仅对 `GPT-4o` 汇报了 3 个种子的方差（`±1.0` 至 `±2.9 pp`），`GPT-4o mini` 与开源模型在 `Expert` 以及全量 `Masked`/`Auto` 集均为单次运行；同时 `Auto` 集仍有约 `19%` 不可行题且 `Script-Executed` 与真实精度仅 `69%` 一致（`Table 5` 仅测了 604 题中的 250 题），若直接用作 RL 稀疏奖励可能引发“空转 10 秒骗过检查”的 reward hacking（作者在 App. B.2 亦坦承了该漏洞）。
   - **版本口径微差记录**：2024 年 9 月 arXiv 初版（`2409.07440`）摘要写 `602` 个自动生成任务，EMNLP 2024 正式收录版统一为 `604` 题；引用时应以 ACL Anthology 正式版 `604` 为准。

---

## BibTeX

```bibtex
@inproceedings{bogin-etal-2024-super,
    title = "{SUPER}: Evaluating Agents on Setting Up and Executing Tasks from Research Repositories",
    author = "Bogin, Ben  and
      Yang, Kejuan  and
      Gupta, Shashank  and
      Richardson, Kyle  and
      Bransom, Erin  and
      Clark, Peter  and
      Sabharwal, Ashish  and
      Khot, Tushar",
    editor = "Al-Onaizan, Yaser  and
      Bansal, Mohit  and
      Chen, Yun-Nung",
    booktitle = "Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing",
    month = nov,
    year = "2024",
    address = "Miami, Florida, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.emnlp-main.702/",
    doi = "10.18653/v1/2024.emnlp-main.702",
    pages = "12622--12645"
}
```
