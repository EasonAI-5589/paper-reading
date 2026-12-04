# NL2Repo-Bench: Towards Long-Horizon Repository Generation Evaluation of Coding Agents

| 元信息 | |
|---|---|
| **标题** | NL2Repo-Bench: Towards Long-Horizon Repository Generation Evaluation of Coding Agents |
| **作者** | Jingzhe Ding¹\*, Shengda Long¹'²\*, Changxin Pu¹\*, Ge Zhang¹'³\*†, Huan Zhou¹\*（共同一作 `*`）；Hongwan Gao¹, Xiang Gao¹, Chao He¹, Yue Hou³'⁴, Fei Hu¹, Zhaojian Li¹, Weiran Shi¹, Zaiyuan Wang⁵, Daoguang Zan¹, Chenchen Zhang³, Xiaoxu Zhang¹, Qizhi Chen²'³, Xianfu Cheng⁴, Bo Deng⁴, Qingshui Gu¹, Kai Hua¹, Juntao Lin⁶, Pai Liu³, Mingchen Li⁶, Minghao Li⁶, Xuanguang Pan⁴, Zifan Peng⁶, Yujia Qin¹, Yong Shan¹, Zhewen Tan³, Haoran Wang³, Zihan Wang⁶, Weihao Xie³, Yishuo Yuan⁷, Jiayu Zhang³, Yunfei Zhao⁶, He Zhu³, Liya Zhu¹, Chenyang Zou⁶, Ming Ding¹, Jianpeng Jiao⁵, Jiaheng Liu³'⁷, Minghao Liu⁶, Qian Liu¹'³, Chongyang Tao³'⁴, Jian Yang³'⁴, Tong Yang²'³, Zhaoxiang Zhang³, Xinjie Chen¹†, Wenhao Huang¹†（通讯作者 `†`） |
| **机构** | ¹ByteDance Seed · ²Peking University · ³M-A-P · ⁴Beihang University · ⁵Humanlaya Data · ⁶2077-AI · ⁷Nanjing University |
| **发表** | **ICML 2026**（*Proceedings of the 43rd International Conference on Machine Learning*, PMLR 306:25035–25054 · [PMLR 页面](https://proceedings.mlr.press/v306/ding26j.html) · [Camera-Ready PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ding26j/ding26j.pdf) · [OpenReview `wqQam1muOQ`](https://openreview.net/forum?id=wqQam1muOQ)） |
| **arXiv** | [arXiv:2512.12730](https://arxiv.org/abs/2512.12730)（v1: 2025-12-14；v2: 2026-01-08，`cs.CL`，25 页） |
| **代码 / 数据 / 镜像** | [GitHub: multimodal-art-projection/NL2RepoBench](https://github.com/multimodal-art-projection/NL2RepoBench)（104 个 `test_files/<repo>/` 任务包与 OpenHands 批测流水线；测试基础镜像 `ghcr.io/multimodal-art-projection/nl2repobench/<repo>:1.0`） |
| **类型** | 基准与实证行为剖析论文（从零根据自然语言需求文档构建可运行 Python 库的长程编码 Agent 基准 + 12 套模型-脚手架横评与失败模式分析） |
| **Zotero** | 待补录（2026-12-04 阅读时本地 Zotero 未启动，`Connection refused`；见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整通读 + 全核心图表提取与编号红框标注 + 官方仓库代码核验（2026-12-04 对照通读 **ICML 2026 PMLR 306 正式版 20 页**与 **arXiv v2 25 页**全正文及 Appendix A–Q，并实读官方开源仓 `openhands/post_processor.py` 与 `test_files/*/start.md`；提取全部 18 张原图/原表/Prompt 框并对其中的核心架构图、主结果表与行为分解图表作零遮挡红框标注；待本机配置 `MINERU_TOKEN` 后可按需补建 `full.md` 与 `sections/` 逐节批读）。

---

## 一句话总结

针对现有编码基准大多停留在“单函数补全（HumanEval/MBPP）、局部代码填充（RepoBench/Commit0）或已有仓修 Bug（SWE-bench）”等短程或强先验设定、难以测出 Agent 从零规划并构建完整软件系统的空白，本文提出基于真实开源 Python 库逆向构建的长程基准 **NL2Repo-Bench**：从 GitHub 筛选 **104 个**带权威 `pytest` 套件的活跃仓库（覆盖 9 类域、平均需求文档 **`start.md` 约 18,800 tokens**，按原仓代码行数划分为 Easy 26 / Medium 46 / Hard 32），要求 Agent 在空工作区中仅凭单份自然语言文档自主完成多文件实现，再送入隔离 Docker 镜像跑原仓上游 `pytest` 验真。在无轮数限制的 OpenHands、Cursor-CLI 与 Claude Code 评测中，**长程仓库生成远未解决**：12 套主流闭源与开源模型配置中榜首 **`Claude-Sonnet-4.5 (Claude Code)` 平均测试通过率仅 `40.2%`、`Pass@1` 全通仅 `3/104` 题**（全仓最高 `Pass@1` 为 `Claude-Sonnet-4` 的 `5/104`），Hard（`≥4k LOC`）题最高仅 `25.1%`；跨 3 套框架的同模型方差 `< 1 pp`（`40.2% / 39.9% / 39.2%`），而轨迹诊断揭露了两种截然相反的失败模式——推理模型 `Qwen3-Thinking` 因“幻觉自检”呈现 **`49.0%` 过早结束 + `46.2%` 未完成**，`GPT-5` 则因协作等待偏好在无干预环境下创下 **`84.5%` 未完成率**（均仅 70–78 轮）；即使在“作弊模式”向 `Claude-Sonnet-4.5` 暴露全部隐藏 `pytest` 用例，其平均分也只升至 **`59.4%`（`Pass@1 = 18/104`）**，Hard 题仍仅 `35.6%`。

---

## 核心贡献

1. **从零构建、基于上游 `pytest` 强验证的长程基准 NL2Repo-Bench（§3, Figs 1–2, Tables 1 & 4）**：通过「条件筛选 + 人工全测 → AST 静态扫描辅助的 4 段式逆向规格书 `start.md`（均值 `18.8K` tokens）→ 去除了文档/License 等非功能构建约束的独立 Docker 验证镜像 → 专家复核 + AST 覆盖率校验 + SOTA Agent 预实验排歧」四阶段流水线，构建覆盖 9 类领域、3 档难度共 **104 个** Python 库的基准，开发期严格隐藏上游测试文件与源码先验。
2. **揭示闭/开源编码 Agent 在百轮级开发中的真实能力断层与“框架弱、模型强”格局（§4.1–4.2, App. F–H, Table 2, Tables 5–6）**：横评 `Claude-Sonnet-4/4.5`、`Gemini-3-pro`、`DeepSeek-V3.1/V3.2`、`Kimi-k2`、`GPT-5`、`Qwen3-Instruct/Thinking`、`GLM-4.6` 与三套框架（OpenHands / Cursor-CLI / Claude Code），发现最高均值仅 **`40.2%`**，半数模型低于 `22%`；`Claude-Sonnet-4.5` 跨三框架波动 `< 1.0 pp`（且 3 次独立重跑标准差 `3.5–4.2 pp`），说明瓶颈主要在底座长程推理与规划而非外层脚手架。
3. **长程交互行为学的双重失败模式与工具模式解剖（§4.3, App. I–N & Q, Table 3, Figs 3 & 5–7, Tables 7–9）**：定量分离了 **Early Termination（<100 轮主动调用 `finish` 虚报完成）** 与 **Non-Finish（等待用户确认或超时停摆）** 两类故障，测得禁用显式规划工具 `task_tracker` 令 `GPT-5` 与 `Claude-Sonnet-4` 均稳定掉分 `-3.0 pp`（`Table 7`），并总结出高分模型的 **Edit-Test 循环**与低分模型的 **Navigation 陷阱 / Blind Editing** 三种轨迹模式。
4. **轮数预算饱和与“全量暴露测试集”上界诊断（§4.4, App. O–P, Figs 4 & 8, Table 10）**：证明轮数上限拉到 200 轮后性能即趋于饱和，单纯放开预算无法突破架构一致性天花板；而哪怕将全部隐藏 `pytest` 测试暴露给 `Claude-Sonnet-4.5 (Claude Code)`（文档 + 单元测试），Hard 题仍停在 `35.6%`（`Pass@1 = 2`），证明长程多文件协调本身而非仅“需求隐含歧义”才是根本瓶颈。

---

## 对我们的用处

- **评估“长程自主构建”基准时务必核查 `start.md` 先验与 `post_processor.py` 评测口径**：NL2Repo-Bench 的论文叙事强调“自主架构设计与打包成可安装库”，但实读其公开文档与源码发现 `start.md` 已给出完整目录树与 AST 抽出的函数签名（属细粒度实现规格而非零先验需求），且测前会直接删除 Agent 生成的 `setup.py`/`pyproject.toml` 等打包文件并用预装镜像 + `PYTHONPATH` 跑 `pytest`——这提示我们在自建或复核长程 Coding/Harness 基准时，必须显式区分“接口给定度”与“打包/依赖自洽度”。
- **把“过早调用 `finish`（幻觉自检）”与“中途停摆求确认（协作偏置）”纳入 Agent Harness 诊断指标**：`Qwen3-Thinking`（`49.0%` 早停）与 `GPT-5`（`84.5%` 未调用 `finish` 等待确认）证明，在长程无监督 Harness 评测中只看最终 Pass Rate 会掩盖截然不同的失败机理，应按本论文 `App. M` 常规拆分 `Early Termination / Non-Finish / Valid Finish` 三态率，并对思考模型强制要求外部 `pytest` 执行证据才允许触发 `finish`。
- **强依赖“显式任务账本（`task_tracker`）”+ 小步 `Edit-Test` 闭环对抗上下文腐化**：在 `18.8K` 需求 + 百轮级对话中，关闭 `task_tracker` 导致两个不同家族模型均掉分 `3.0 pp`，而高频盲改不测（Blind Editing）或纯找文件循环（Navigation Trap）会快速吞噬上下文；在长程代码/研究 Harness 设计中，将结构化任务清单工具与强制写后即测门控（Edit → Test）绑定是性价比极高的护栏。

---

## 1. 背景、相关工作与任务定义（§1–2, Fig 1）

![Figure 1 编号红框标注](images/annotated/fig1-task-document-boxes.png)

*Figure 1（ICML 2026 p.2 / arXiv v2 p.2 清晰全宽版，编号红框标注；[原图](images/fig1-task-document.png)）：以 `math-verify` 为例展示 Agent 在空工作区中收到的唯一输入文档 `start.md` 结构。*

- **`[1]` 左侧 `Project Overview`（项目概览与环境/目录先验）**：包含三部分——**Natural Language Instructions**（用自然语言总结 `math-verify` 的目标与核心能力）、**Environment Configuration**（直接列出带精确版本号的第三方依赖，如 `antlr4-python3-runtime 4.13.2`、`latex2sympy2_extended 1.10.2`）、**Project Structure**（给出 `workspace/` 下完整的包目录树与模块文件分工，如 `src/math_verify/__init__.py`、`parser.py`、`grader.py`、`pyproject.toml`）。
- **`[2]` 右上 `API Usage Guide`（AST 辅助抽取的精确 API 契约）**：给出所有要实现的公开类、函数签名、参数默认值、返回类型与行为语义（如 `def parse(pred: str, extraction_config: Sequence[ExtractionTarget], parsing_timeout: int = 5) -> list[...]` 与 `def verify(..., float_rounding: int = 6, strict: bool = True) -> bool`），确保测试套件可调用对应符号。
- **`[3]` 右下 `Detailed Implementation Nodes`（关键实现节点与边界示例）**：把关键难点拆成编号节点（如 `Node 1: Number Format Normalization` 含千分位与货币符号示例 `parse("the price is $1,000.99") -> [1000.99]`，`Node 12: Strict Mode and Variable Comparison` 含变量名无关等价性示例 `verify(parse("sin(x) + x"), parse("sin(y) + y"), strict=False) -> True`）。

相关工作（§2.1–2.2, arXiv §2.3）将现有代码评测划分为四块，并给出 NL2Repo-Bench 的差异化定位：
- **单函数级基准（§2.1）**：`HumanEval`、`MBPP` 剥离了跨文件依赖与项目结构约束。
- **仓级修补与补全基准（§2.1）**：`SWE-bench` / `SWE-bench Pro` / `Multi-SWE-bench` / `SWE-lancer` 测在既有仓库上修 Issue；`RepoBench`、`M2RC-Eval` 测既有上下文下的局部补全；`PaperBench`（偏 AI 论文复现且依赖 LLM 裁判而非原仓权威测试）；`Commit0` 最相近但直接提供了脚手架源码骨架与带 docstring/函数签名的空桩文件要求填空，而 NL2Repo-Bench 仅给单份自然语言文档（且通过上游原 `pytest` 硬执行计分）。
- **编码 Agent 与代码大模型（§2.2 & arXiv §2.3）**：以 `SWE-agent`（ACI 接口）和 `OpenHands`（多工具端到端自主开发框架）为代表，但此前均主要在已有代码库内运行。

---

## 2. 基准构建流水线、数据集统计与难度分级（§3, App. A–E, Fig 2, Tables 1 & 4）

![Figure 2 编号红框标注](images/annotated/fig2-construction-pipeline-boxes.png)

*Figure 2（ICML 2026 p.4，编号红框标注版；[原图](images/fig2-construction-pipeline.png)）：NL2Repo-Bench 的四阶段（项目筛选 → 逆向文档撰写 → 环境镜像构建 → 三重验证精修）完整构建流水线。*

- **`[1]` Phase 1：仓库筛选与本地原测基线（§3.1 & App. C.1–C.2）**：从 GitHub 筛选满足 4 项硬准则的 Python 开源库——① **复杂度** `300–120,000` 行代码（LOC）；② **成熟度** `≥10` GitHub stars；③ **可测性**自带 `pytest` 测试套件且原版全量通过；④ **时效性**近 3 年内创建或更新。标注者（50+ 名具备 ≥3 年 Python 经验的硕博及高年级本科生，App. D）先在本地独立环境配齐显隐依赖并全跑通原生 `pytest`，任一无法修复失败即淘汰。
- **`[2]` Phase 2：AST 辅助逆向撰写 `start.md`（§3.1 & App. C.3）**：由人工结合静态 **AST 扫描器**提取非测试目录下的全部类、函数、常量及其签名与文件路径，对照 `tests/` 中的内部 `import` 路径（`App. C.3.3(3)`）写清导入约定，最终汇编为包含 **Project Description / Supports（依赖+目录树）/ API Usage Guide / Implementation Nodes** 四段的标准需求文档 `start.md`（平均长度约 **18,800 tokens**，见 `§3.2`）。
- **`[3]` Phase 3：Docker 测试环境构建与非功能约束脱敏（§3.1）**：为每个项目构建独立 `Docker` 评测镜像（官方开源代码见 `ghcr.io/multimodal-art-projection/nl2repobench/<repo>:1.0`），只通过固定依赖版本或系统包修正环境问题、不改原仓源码；同时**放宽或合成满足非功能构建检查**（如强制文档、License 文件校验），确保测试分数只反映代码功能正确性而非构建清单格式瑕疵。
- **`[4]` Phase 4：三重验证与精修闭环（§3.1 & App. C.4）**：包含（a）**Human Expert Review**（Python 专家核对原仓一致性、参数签名与消除 AI 辅助草拟幻觉）、（b）**Static Coverage Verification**（复用 AST 清单作静态检查 Oracle，确保无遗漏核心类/函数节点，如图中示意 `129 contained / 24 missed`）和（c）**Preliminary Experiment Refinement**（拿 SOTA Agent 仅看 `start.md` 试跑并打容器跑 `pytest`，由资深工程师排查报错根因究竟是“文档漏节点 / 容器目录配置错”还是“模型自身能力不足”，迭代修正前两类基准缺陷直至所有任务达标）。

![Table 1: Task categories and statistics](images/table1-task-categories.png)

*Table 1（ICML 2026 p.5）：NL2Repo-Bench 最终 104 个任务在 9 大应用领域中的分布（System Tools 24、Data Analysis & Processing 18、Testing 13、Utility Libraries 11、Web Development 10、Networking Tools 9、Machine Learning 7、Database Interaction 7、Batch File Processing 5）。*

![Table 4: Difficulty statistics](images/table4-difficulty-stats.png)

*Table 4（ICML 2026 p.12, Appendix A）：按原仓总代码行数（LOC）划分的三级难度分布——`Easy`（≤1,500 LOC，26 题）、`Medium`（1,500–4,000 LOC，46 题）、`Hard`（≥4,000 LOC，32 题），合计 104 题。*

![Appendix E: User Input prompt](images/app-e-user-instruction.png)

*Appendix E（ICML 2026 p.14）：所有实验统一的初始单轮用户提示词（引导 Agent 读 `start.md` 并在当前目录实现可运行项目，遵循 `<API Usage Guide>`，分步自主完成；完全对应的源码位于仓库 `openhands/openhands_app.py`）。*

---

## 3. 实验设置、主结果、分域表现与稳定性（§4.1–4.2, App. F–H）

- **实验设置（§4.1 & App. B/F）**：主评测基于 **OpenHands-CodeAct**（开源实现为 `openhands:0.56` + `runtime:0.56-nikolaik`，开放 9 类工具：`execute_bash`、`think`、`finish`、`browser`、`execute_ipython_cell`、`task_tracker`、`str_replace_editor`、`fetch`、`create_pr`/`create_mr`）测试 10 个模型中的 9 个——闭源 `Claude-Sonnet-4.5`、`Claude-Sonnet-4`、`GPT-5`（注：`Gemini-3-pro` 因在 OpenHands 中频繁死循环改用 `Cursor-CLI`）与开源 `DeepSeek-V3.2`、`Kimi-k2`、`DeepSeek-V3.1`、`Qwen3-235B-Instruct`、`GLM-4.6`、`Qwen3-235B-Thinking`；另用 `Claude-Sonnet-4.5` 横向对比 `Claude Code` 与 `Cursor-CLI`。每题从仅含 `start.md` 的空目录出发、**不限交互轮数**、零人工介入；完成后打包送入专用测试容器跑原仓 `pytest`（开启 `--continue-on-collection-errors` 避免单处导入报错导致全零分），总分为 104 题通过率（`passed / total`）的算术均值，并统计全仓全通的 `Pass@1` 题数。

![arXiv Figure 3: Leaderboard overview](images/arxiv-fig3-leaderboard.png)

*arXiv Figure 3（arXiv v2 p.8，对应正文 Table 2 柱状排行榜）：按总平均分降序展示 12 套模型-脚手架配置，色系区分 OpenHands（蓝）、Cursor（青）、Claude Code（紫），直观显示全榜仍以 40.2% 封顶、长尾骤降至 13.8%。*

![Table 2 编号红框标注](images/annotated/table2-main-results-boxes.png)

*Table 2（ICML 2026 p.6，编号红框标注版；[原表](images/table2-main-results.png)）：12 套模型-脚手架配置的总通过率（Overall Score %）、整库全通数（Pass@1 Count）以及按 Easy / Medium / Hard 拆分的表现。*

- **`[1]` Claude 系列包揽前四且框架方差 `< 1 pp`**：`Claude-Sonnet-4.5` 在 `Claude Code`（`40.2%`）、`OpenHands`（`39.9%`）和 `Cursor`（`39.2%`）之间差距不足 1 个百分点；`Claude-Sonnet-4` 以 `37.0%` 取得全场最高整库全通数 **`Pass@1 = 5/104`**（`Sonnet-4.5` 三配置分别为 `3/3/4`），`Gemini-3-pro (Cursor)` 为 `34.2%`（`Pass@1 = 3`）。
- **`[2]` 开源与其余模型断崖落后，GPT-5 表现反常偏低**：开源最强 `DeepSeek-V3.2`（`27.6%`, `Pass@1=1`）领先第二梯队 `Kimi-k2`（`22.7%`, `Pass@1=3`）与 `DeepSeek-V3.1`（`22.2%`）；而 `GPT-5` 仅获 **`21.7%`（`Pass@1=1`）**，主因是其在无人值守任务中频繁停顿求确认（见后文 `Table 3` / `Fig 7`）；`Qwen3-Instruct`（`17.9%`）、`GLM-4.6`（`17.5%`）、`Qwen3-Thinking`（`13.8%`）垫底。
- **`[3]` 随代码规模难度单调崩塌（Hard `≥4k LOC` 列）**：所有模型从 Easy 到 Hard 呈一致骤降，榜首 `Claude-Sonnet-4.5 (Claude Code)` 从 Easy `51.8%`（OpenHands 下 `55.3%`）跌至 Hard **`25.1%`**，`DeepSeek-V3.2` 跌至 `12.9%`，`GPT-5` `9.6%`，`GLM-4.6` 与 `Qwen3-Thinking` 仅 `6.5%`。

![Table 5 & Table 6: Categories breakdown and 3-run stability](images/table5-6-categories-and-stability.png)

*Table 5 & Table 6（ICML 2026 p.15, Appendix G & H）：上方 `Table 5` 展示 12 套配置在 9 类应用域的通过率——所有模型普遍在 `Utility Libs`（最高 `59.8%`）、`Web Dev`（最高 `56.9%`）、`Sys Tools`（最高 `50.3%`）与 `DB Interact.`（最高 `46.9%`）较强，而在 **`ML`（最高仅 `19.7%`，其余多数 `7%–16%`）与 `Network`（最高 `30.5%`，`GLM-4.6` 仅 `0.6%`）** 全面受挫；下方 `Table 6` 为 ICML 正式版新增的 3 次独立重跑稳定性核查，`DeepSeek-V3.2`（单次 `27.6` vs 3 次均值 `27.3 ± 3.7`）、`Kimi-k2`（`22.7` vs `23.3 ± 4.2`）、`Qwen3-T`（`13.8` vs `13.7 ± 3.5`）表明单次全集跑分与多轮均值高度吻合。*

---

## 4. 长程行为机理剖析：轮数、早停、工具使用与工作流模式（§4.3, App. I–N & Q）

![Table 3 编号红框标注](images/annotated/table3-interaction-turns-boxes.png)

*Table 3（ICML 2026 p.7，编号红框标注版；[原表](images/table3-interaction-turns.png)）：OpenHands 下 9 个模型的平均交互轮数（Avg. Turns）、标准差、最大轮数、得分（Score %）与每分耗轮比（Turns/Score）。*

- **`[1]` 效率与坚持度最优基线（`Claude-Sonnet-4.5`）**：均耗 **`181.6 ± 64.1` 轮**（最大 `394`）拿 `39.9%`，`Turns/Score = 455.1`（注：原文定义为平均轮数除以小数分，即 `181.6 / 0.399 = 455.1`）。
- **`[2]` 高尝试量不等于高成功率（`DeepSeek-V3.2` 及数值异常核查）**：`DeepSeek-V3.2`（`254.3` 轮、`27.6%`）与 `Kimi-k2`（`275.1` 轮、`22.7%`，最高单题飙至 `878` 轮）投入最多轮次，但受限于全局规划与上下文，投入产出比低；同时实算发现该表 `DeepSeek-V3.2` 的 `Turns/Score` 印为 `1145.5`（实系误用 `254.3 / 0.222` 除以 `V3.1` 分数，正确值应为 **`921.4`**，详见下文批判第 4 条）。
- **`[3]` & `[4]` 低轮数双极（`GPT-5` `78.4` 轮 & `Qwen3-Thinking` `70.2` 轮）**：`Qwen3-Thinking`（`70.2` 轮）才是实测轮数最低的模型，`GPT-5`（`78.4 ± 29.1` 轮，上限仅 `165`）位居第二低（而原文 §4.3.2 p.7 正文行文时误将 GPT-5 写作最低）。

![Figure 7 编号红框标注](images/annotated/fig7-early-termination-nonfinish-boxes.png)

*Figure 7（ICML 2026 p.18, Appendix M，编号红框标注版；[原图](images/fig7-early-termination-nonfinish.png)）：各模型在 104 题上的 `Early Termination Rate`（蓝：`<100` 轮内调用 `finish` 过早宣布完工）与 `Non-Finish Rate`（橙：从未调用 `finish` 而停等用户确认或触发系统超时）对比，红虚线标出 `20%` 高风险线。*

- **`[1]` 思考模型的“幻觉自检”早停灾难（`Qwen3-T`）**：`Qwen3-Thinking` 同时出现 **`49.0%` 早停 + `46.2%` 未完成**（合计 `95.2%` 异常终结，仅 `13.8%` 通过率），原文认为显式长 CoT 内部推演替代了真实的外部 `pytest`/终端运行验证，令模型产生了“代码已经写对”的虚假自信。
- **`[2]` & `[3]` 协作偏置导致的被动停摆（`GPT-5` & `GLM-4.6`）**：`GPT-5` 虽仅 `13.4%` 早停，却高达 **`84.5%` 未完成**（`GLM-4.6` 同达 **`56.7%` 未完成**），病例显示即使在“强制自主”指令下，`GPT-5` 一遇规格不确定就暂停生成、向不存在的用户发问求确认。
- **`[4]` 持久执行标杆（`Claude-Sonnet-4.5`）**：实现 **`0.0%` Early Termination** 与仅 **`1.9%` Non-Finish**（`Claude-Sonnet-4` 亦为 `0.0%` Non-Finish、`7.7%` 早停），稳步跑完长程迭代闭环。

![Figure 3 / arXiv Figure 6: Tool usage distribution](images/fig3-tool-usage-distribution.png)

*Figure 3（arXiv v2 p.14 `Figure 6` 清晰版，对应 ICML 2026 p.8 `Figure 3`）：9 个模型在 Code Editing（`47.9%–68.4%`）、Command Exec（`26.0%–36.8%`）、Task Planning（`0%–14.5%`）与 Other 上的比例堆叠分布。*

![Figure 5: Total times using different tools](images/fig5-all-tools-frequency.png)

*Figure 5（ICML 2026 p.16, Appendix I）：8 项工具调用总次数的分面板直方图。值得注意的是，开放容器中 `browser`（`GLM-4.6` 调用 ~34 次，`Kimi-k2`/`Claude-Sonnet-4` ~8 次，`GPT-5` ~5 次）与 `fetch`（`Qwen3-Instruct` ~10 次，`GPT-5` 1 次）均产生了真实调用；同时 `Qwen3-T` 与 `GLM-4.6` 从未调用 `think`，`Qwen3-T` 从未调用 `task_tracker`。*

![Table 7 & Figure 6: Disabling task_tracker and efficiency scatter](images/table7-fig6-tracker-and-efficiency.png)

*Table 7 & Figure 6（ICML 2026 p.17, Appendix J & K）：上方 **Table 7（ICML 新增消融）** 直接禁用显式规划工具 `task_tracker` 后，`GPT-5` 从 `21.7%` 跌至 `18.7%`、`Claude-Sonnet-4` 从 `37.0%` 跌至 `34.0%`（均掉 `-3.0 pp`），提供因果证据证明显式计划拆解不可或缺。下方 **Figure 6** 展示总工具调用数 vs 通过率散点（注意：图中蓝点 `0.399` 与绿点 `0.370` 的 `Claude-Sonnet-4` / `Claude-Sonnet-4.5` 文字标签被作者画反，见批评第 4 点）。*

![Table 8: Tool usage statistics across models](images/table8-tool-usage-counts.png)

*Table 8（ICML 2026 p.17, Appendix I）：104 题总工具调用明细（每题平均调用从 `Qwen3-T` 的 `30.13` 次、`GPT-5` 的 `34.30` 次到 `DeepSeek-V3.2` `120.59` 次、`Kimi-k2` `126.42` 次）。*

![Table 9: Correlation between tool invocation frequency and performance](images/table9-tool-correlation.png)

*Table 9（ICML 2026 p.18, Appendix L）：工具调用频次与模型分数的皮尔逊相关性，`think`（`0.816`，但 4/9 模型未用）与 `task_tracker`（`0.711`，仅 1 模型未用）正相关最强，`browser`（`-0.264`）与 `fetch`（`-0.1917`）呈负相关。*

此外，**Appendix N（§4.3.6）** 分析相邻工具转移概率识别出三种典型轨迹模式：**Edit-Test 循环**（`Claude-Sonnet-4.5` 在 `str_replace_editor` 与 `execute_bash` 跑 `pytest` 间高频往返形成 TDD 闭环）、**Navigation 陷阱**（弱模型在 `ls`/`cd` 与 `read_file` 间打转浪费上下文）和 **Blind Editing**（连续多次编辑不测导致错误堆积）。**Appendix Q（§4.3.7）** 归类失败代码根因，发现不同于单函数基准的逻辑 `AssertionError`，仓库级失败大量集中于 **`ImportError`/`ModuleNotFoundError`**（漏 `__init__.py` 或跨文件相对导入/打包错）以及**与隐藏测试集签名/属性期待的细微错配**。

---

## 5. 消融研究：轮数上限、上下文窗口与测试集暴露（§4.4, App. O–P）

![Figure 4 / arXiv Figure 9: Effect of interaction round limits](images/fig4-round-limit-ablation.png)

*Figure 4（arXiv v2 p.17 `Figure 9` 全宽清晰版，对应 ICML 2026 p.8 `Figure 4`）：`Claude-Sonnet-4.5` 在不同最大轮数限制（`50 → 100 → 200 → 500 → Unlimit`）下的得分变化。50 轮到 200 轮大幅攀升，200 轮（略高于其无限制均值 `181.6` 轮）后几乎完全平台饱和（500 与 Unlimit 重合），证明瓶颈在长程规划与跨文件语义而非步数预算卡死。*

![Figure 8: Impact of context window size](images/fig8-context-window.png)

*Figure 8（ICML 2026 p.19, Appendix P）：按上下文长度分组的均值对比（`1M` 组均值 `0.385` vs `256K+` `0.217` / `256K` `0.181` / `200K` `0.175` / `128K` `0.249`）。论文认为平均 18.8K 文档 + 10–100K 生成代码 + ~100K 交互历史使大窗口成为保持全局一致性的必要前提，但并非充分条件（如 `Kimi-k2` 256K `0.227` 低于 `DeepSeek-V3.2` 128K `0.276`）。*

![Table 10: Comparison when revealing all test cases](images/table10-reveal-tests-ablation.png)

*Table 10（ICML 2026 p.19, Appendix O）：向 `Claude-Sonnet-4.5 (Claude Code)` 直接开放全部上游单元测试（`Document + unittest`）的“上界作弊对照”。虽然总分从 `40.2%` 显著跳升至 **`59.4%`**、`Pass@1` 从 `3` 升至 **`18`**（Easy `51.8→73.2`、`Pass@1=9`；Medium `44.5→67.5`、`Pass@1=7`），但总分仍不过 60%，且 Hard 题（`≥4k LOC`）即使看得到全部测试用例也只到 **`35.6%`（`Pass@1 = 2`）**——强有力证明核心难点在于大规模多文件协同合成能力本身，而非仅源于自然语言需求写得不够细。*

---

## 6. 结论与发表版本差异（§5）

论文（ICML 2026 §5, p.9）总结认为，尽管前沿 Agent 能端到端推进软件任务，距离可靠地从自然语言零基构建完整可运行仓库仍有巨大鸿沟；未来突破不仅依赖扩上下文，更需要结构化规划、自主运行验证闭环与跨文件一致性机制，以及克服“思考模型盲目自满早停”与“助手模型依赖人类交互停摆”两类行为偏差。

**ICML 2026 正式版 vs arXiv v2 关键差异核对**：① ICML 正式版补充了 **Table 6（3 次独立运行稳定性，std 3.5–4.2）** 与 **Table 7（禁用 `task_tracker` 因果消融，均掉 3.0 pp）**，并修正了 arXiv v2 结论部分误写的 `39.6%` 过时数字；② arXiv v2 在附录正文顺序与多出 `Figure 3`（柱状总榜）的基础上，存在 `10,000-50,000` vs ICML `10,000-100,000` tokens 等口径微调。

---

## 读者批判与局限分析（分析，非原文主张）

1. **“零脚手架从头设计”叙事 vs `start.md` 详尽设计书及 `post_processor.py` 删包重测的实质落差**：原文摘要与引言反复强调 Agent 须“自主设计架构、管理依赖并交付完全可安装的 Python 库（fully installable Python library）”。但核查 `Figure 1` 与官方仓库实际任务文件（如 `test_files/math-verify/start.md`、`bleach/start.md`、`aiofiles/start.md`）可见，`start.md` 不仅把**精确到版本号的依赖列表**和**原仓完整文件夹与文件树**直接喂给模型，还通过 AST 抽取了全部公开类、函数签名及导入路径——任务实质更接近“按逆向工程详细设计书做跨文件实现”，而非开放域软件架构设计。更关键的是，审阅官方开源评测脚本 [`openhands/post_processor.py`](https://github.com/multimodal-art-projection/NL2RepoBench/blob/main/openhands/post_processor.py)（L117–161, L197–228）发现，在评估前系统调用 `remove_package_files()` **直接删除了 Agent 工作区内的 `setup.py`、`pyproject.toml`、`requirements.txt` 等全部 15 类打包与依赖配置文件**，随后基于已预装好原仓完整依赖的镜像 `ghcr.io/.../<repo>:1.0` 通过 `ENV PYTHONPATH=/workspace:$PYTHONPATH` 强行导入运行 `pytest`。这意味着评测本身**根本不检验 Agent 能否正确打包或解决真实环境依赖**，与正文宣称的“dependency management / installable library”存在显著协议错位。
2. **实名知名开源仓预训练记忆与评测容器开放 `browser`/`fetch` 联网的污染风险**：104 个目标项目（如 `bleach`、`aiofiles`、`autopep8`、`boltons`、`boto`、`cerberus`、`math-verify` 等）均为公开高星 GitHub/PyPI 库且未做包名、目录或 API 脱敏处理，绝大多数已进入 2025 下半年大模型预训练语料；同时 OpenHands 实验配置（`App. B`）不仅未强制断网，还主动提供了 `browser` 与 `fetch` 工具，而 `Figure 5`（p.16）实测显示 `GLM-4.6` 调用了 ~34 次 `browser`、`Qwen3-Instruct` 调用了 ~10 次 `fetch`、`Kimi-k2` 与 `Claude-Sonnet-4` 各调用 ~8 次 `browser`，评测期可直查目标开源库真实源码或 PyPI 文档，且文中（`Table 9`）只统计了工具频次负相关而未对轨迹做防检索泄漏审计。
3. **上下文窗口归因（`Figure 8` & `Appendix P`）漏绘 `Gemini-3-pro` 且非 Claude 分组呈反向单调性**：正文将榜首优势大力归因于 `≥1M` 长上下文（`Figure 8`），但存在三处硬伤：① `Figure 8` 直接**漏掉了主榜同属 1M 窗口且仅得 `34.2%` 的 `Gemini-3-pro`**（仅因它在 OpenHands 死循环换用了 Cursor-CLI）；② 其余 4 个非 Claude 分组的组均值从 **`128K`（`0.249`）→ `200K`（`0.175`）→ `256K`（`0.181`）→ `256K+`（`0.217`）** 根本不随窗口单调提升，反而 128K 的 DeepSeek 系列显著胜过 200K/256K 模型；③ 文中未披露 `Claude-Sonnet-4/4.5` 在 OpenHands 中是否显式开启了 1M-context beta API 头及各自的实际 token 消耗与超时成本对比。
4. **跨图表与正文的多处算术及口径错配（核验实证）**：
   - **`Table 3` `Turns/Score` 列跨行错除**：`DeepSeek-V3.2` 平均 `254.3` 轮、得分 `27.6%`，表内 `Turns/Score` 印为 `1145.5`——实算 `254.3 / 0.276 = 921.4`，而 **`254.3 / 0.222 = 1145.5` 正好是误除了上一行 `DeepSeek-V3.1` 的得分 `22.2%`**；同表 `Claude-Sonnet-4`（报 `505.4` vs 实算 `488.4`）、`Qwen3-Instruct`（`1225.4` vs `1189.4`）、`GLM-4.6`（`825.0` vs `792.0`）亦存在未能对齐表内 `Score` 的旧值残留。
   - **正文与表矛盾**：`§4.3.2`（ICML p.7）称 `GPT-5`（`78.4` 轮）是“all evaluated models 中最低轮数（the lowest）”，但同页 `Table 3` 中 `Qwen3-Thinking` 为 **`70.2` 轮**且 p.6 自己刚写过 GPT-5 是“second lowest”。
   - **`Figure 6` 散点标签互换**：在 ICML p.17 `Figure 6`（及 arXiv p.15 `Figure 7`）中，纵轴位于 `0.399` 的顶层蓝点被错标成 `Claude-Sonnet-4`，而位于 `0.370` 的绿点被错标成 `Claude-Sonnet-4.5`（与 `Table 2`/`Table 3` 正好颠倒）。
   - **`Figure 3` 与 `Table 8` 工具计数不一致**：`Table 8` 中 `Claude-Sonnet-4` 合计 `8880`（编辑占比 `52.1%`、命令 `31.1%`、规划 `13.3%`），而在 `Figure 3` 中却印成 `N=8980`（`56.1% / 26.0% / 14.2%`）；`GLM-4.6` 在 `Table 8` 四行加和 `3955 + 1781 + 735 + 79 = 6550` 与表底 `Total = 6530` 相差 20。
5. **消融覆盖受限与 `pytest` 计分解析脆弱性**：全套行为与效率图表（`Tables 3, 7, 8, 9` 与 `Figs 3, 5–8`）完全缺少 `Gemini-3-pro` 与 `Claude Code / Cursor-CLI` 轨迹对比；轮数消融（`Fig 4`）与“暴露测试用例”消融（`Table 10`）均只跑了单模型 `Claude-Sonnet-4.5`，而 `task_tracker` 因果消融（`Table 7`）只跑了 `GPT-5` 与 `Claude-Sonnet-4` 未测榜首 `Sonnet-4.5`。此外 `post_processor.py:392–411` 的 `analyze_pytest_results()` 通过逐行正则 `r'(\d+) passed'` 累加匹配数再除以静态 `test_case_count.txt` 并用 `min(..., 1)` 截断，若 `test_commands.json` 含多条 `pytest` 命令或输出中混入子进程总结行，存在被重复累加抬高通过率的隐患。

---

## BibTeX

```bibtex
@inproceedings{pmlr-v306-ding26j,
  title     = {{NL2Repo-Bench}: Towards Long-Horizon Repository Generation Evaluation of Coding Agents},
  author    = {Ding, Jingzhe and Long, Shengda and Pu, Changxin and Zhang, Ge and Zhou, Huan and Gao, Hongwan and Gao, Xiang and He, Chao and Hou, Yue and Hu, Fei and Li, Zhaojian and Shi, Weiran and Wang, Zaiyuan and Zan, Daoguang and Zhang, Chenchen and Zhang, Xiaoxu and Chen, Qizhi and Cheng, Xianfu and Deng, Bo and Gu, Qingshui and Hua, Kai and Lin, Juntao and Liu, Pai and Li, Mingchen and Li, Minghao and Pan, Xuanguang and Peng, Zifan and Qin, Yujia and Shan, Yong and Tan, Zhewen and Wang, Haoran and Wang, Zihan and Xie, Weihao and Yuan, Yishuo and Zhang, Jiayu and Zhao, Yunfei and Zhu, He and Zhu, Liya and Zou, Chenyang and Ding, Ming and Jiao, Jianpeng and Liu, Jiaheng and Liu, Minghao and Liu, Qian and Tao, Chongyang and Yang, Jian and Yang, Tong and Zhang, Zhaoxiang and Chen, Xinjie and Huang, Wenhao},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {25035--25054},
  year      = {2026},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  month     = {06--11 Jul},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/ding26j.html},
  eprint    = {2512.12730},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```
