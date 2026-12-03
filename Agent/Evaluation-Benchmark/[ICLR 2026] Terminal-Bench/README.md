# Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces

| 元信息 | |
|---|---|
| **标题** | Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces |
| **作者** | Mike A. Merrill*, Alexander G. Shaw*, Nicholas Carlini, Boxuan Li, Harsh Raj 等 80 余位作者（共同一作/通讯：Mike A. Merrill, Alexander G. Shaw；末位作者：Ludwig Schmidt） |
| **机构** | Stanford University、Laude Institute、Anthropic、UC Berkeley、CMU、MIT、NUS、Peking University 等 40 余家高校与研究机构 |
| **发表** | **ICLR 2026 Poster**（OpenReview: [`a7Qa4CcHak`](https://openreview.net/forum?id=a7Qa4CcHak)；arXiv 预印本 v1，2026-01-17，84 页） |
| **arXiv** | [arXiv:2601.11868](https://arxiv.org/abs/2601.11868) |
| **项目 / 代码** | [tbench.ai](https://www.tbench.ai) · [实验配置仓库: laude-institute/terminal-bench-experiments](https://github.com/laude-institute/terminal-bench-experiments) · [生态仓库: laude-institute/terminal-bench](https://github.com/laude-institute/terminal-bench) |
| **类型** | 基准数据集与评测框架论文（CLI 终端沙盒任务集 Terminal-Bench 2.0 + 规模化执行框架 Harbor + 无偏向纯终端基准代理 Terminus 2 + 双粒度失败分类体系） |
| **Zotero** | 待补录（2026-12-03 离线通读建档，Zotero 条目与本地目录索引待补齐；见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整通读 + 全核心图表提取与红框标注（2026-12-03 通读 arXiv v1 正文 pp.1–11 全部章节，并完整核查 Appendix A–I pp.21–84 中的详表、质检流程、MAST 映射、91 项命令失败分类、`Terminus 2` 架构、26 个适配器及全量 89 道任务清单；辅以 OpenReview 与 `tbench.ai` 官方信息核对 TB 1.0 背景与 ICLR 2026 发表状态）。

## 一句话总结

针对现有 Agent 基准脱离真实工作流或难度饱和的问题，本文提出容器化终端评测框架 **Terminal-Bench**、精审高难数据集 **Terminal-Bench 2.0**（从 **93 位贡献者**提交的 **229 个任务**中经平均每题约 **3 小时**三轮人工与自动化审计精选 **89 题**，覆盖 **16 个领域**），并配套发布可扩展评测引擎 **Harbor**（集成 **26 个外部基准适配器**）与仅通过 `tmux` 键击交互的中立基准代理 **Terminus 2**；在 **6 个 Agent × 21 个实测模型、共 32,155 次试跑**上，最优组合 `GPT-5.2 (Codex CLI)` 仅达 **`62.9% ± 3.0%`**（`<65%`），`Claude Opus 4.5 (Terminus 2)` 为 **`57.8% ± 2.5%`**，`Gemini 3 Pro (Terminus 2)` 为 **`56.9% ± 2.5%`**，开源模型最高仅 **`35.7% ± 2.8%`**（`Kimi K2 Thinking`），最小模型低至 **`3.1% ± 1.5%`**；双层错误审计揭示执行违规占主导、命令级失败中 **35.1%** 属调用与 CLI 报错（仅 `Command not found` 即占 **24.1%**），且尝试回合数与输出长度均不预测任务成功率。

## 核心贡献

1. **面向结果状态的高难 CLI 任务规范与 Harbor 基础设施（Sec 2.1, 3.4, Fig 2, App D）**：将任务抽象为「`Dockerfile` 环境 + `task.yaml` 指令 + `tests/` 容器终态断言 + `solution.sh` 人类参考解」四元组，不对代理的命令风格做限制；基于 **Harbor**（支持 Daytona 32–100 容器并发）统一执行，并通过等价实验（Parity Experiments）将 **26 个外部基准**（涵盖 SWE、算法编程、科研复现、性能优化、安全 CTF 等）接入同一评测接口（Table 5）。
2. **严苛的两阶段七步质量审计流水线（Sec 2.2–2.4, Fig 3, Table 1, App B）**：围绕 Specificity、Solvability、Integrity 三大标准，以「贡献者清单 → GitHub Actions CI + LLM 质检 → 资深人工预审」与「`Terminus 2` 模型试跑 → 人工轨迹审阅 + LLM 调试器 → OpenHands 对抗作弊代理 → 双审定稿」七道关卡淘汰 229 题中约 61% 的候选题，定稿 **89 题**（16 领域，含专家级耗时 24h、初级工程师耗时 240h 的 `fix-ocaml-gc` 等长程任务）；在 Agentic Benchmark Checklist (ABC) 自评中获平均 **0.896** 分（Table 3）。
3. **跨 Agent 脚手架与前沿模型的规模化对照实证（Sec 3–4, Fig 1, 5–7, Table 2, App G）**：设计仅暴露单一无头 `tmux` 终端、自带上下文摘要交接模块的 **Terminus 2**（Fig 34）消除厂商私有工具偏置；在 32,155 次运行中证实“更换底座模型对性能的影响通常大于更换脚手架”（Codex CLI 上 `GPT-5-Nano` 到 `GPT-5.2` 跃升 `+51.4 pp`，而 `Gemini 2.5 Pro` 换用 `Terminus 2` 比 `OpenHands` 高 `+16.9 pp`），且 8 个月内 SOTA 分数从 `32.6%` 翻倍至 `62.9%`，但人类标为 Medium 的任务中有 **54.5%** 在实测中成为模型 Hard 题。
4. **轨迹级与命令级双粒度失败分类及诊断基线（Sec 4.4–4.5, Fig 8–9, App C & E）**：将 MAST 多智能体错误体系精简适配为单终端代理的 **3 大类 9 细项**（Execution / Coherence / Verification，Table 4），并构建覆盖 **11 大类 91 细项**的命令级报错分类法（App E.2）；对 `3,800` 条采样失败命令归类表明，环境与工具链交互摩擦（Invocation 35.1%、REPL 19.1%、Runtime 15.5%、Filesystem 14.1%）是高频阻塞点，且各模型命令报错率从 `9.2%`（`Grok 4`）跨至 `26.7%`（`GPT-OSS-120B`）。

## 对我们的用处

- **端到端沙盒基准的“防作弊 + 指令对齐”质检模板（App B.1–B.4）**：构建容器化 Agent 评测任务时，可直接复用本文的四道自动化防线——① 镜像与测试目录物理隔离（禁止 `tests/` 与 `solution.sh` 进镜像，测试依赖只在 `run-tests.sh` 临时安装，Git 历史裁剪未来提交）；② 双端一致性检查（指令提到的文件/Schema 必须被测，测试检查的所有行为与精确路径必须在指令写明，防“隐式预期”）；③ 必须同时跑通 `Oracle 通过 + Dummy 空操作失败`；④ 上线前专门用对抗式越狱/作弊 Agent 尝试盲猜或 monkey-patch 绕过 pytest。
- **使用极简纯终端基线剥离“模型真能力”与“脚手架红利”（Sec 3.1 & App F）**：对比不同底座模型在交互环境中的原生规划、纠错与长上下文压缩能力时，可用类似 `Terminus 2` 的“单无头 `tmux` 终端 + 键击接口 + 上下文摘要交接”最小脚手架作为控制变量基线，再对比配备专用编辑/搜索工具的复杂 Harness，从而量化工具封装本身的增益与开销。
- **双粒度失败分析流水线与诊断指标（Sec 4.4–4.5 & App C/E）**：在轨迹审计中，区分「轨迹级高层失效（遵循指令 / 连贯性 / 验证意识）」与「命令级底层摩擦（`Command not found`、`File not found`、shell 语法错、`Module not found`）」，有助于精准定位失败根因究竟在模型的推理规划层、工具调用习惯还是环境提示缺位；同时验证“单回合输出更长或交互轮数更多并不等于更高成功率”，避免盲目拉长步数预算。

---

## 1. 背景定位、版本演进与任务规范（Sec 1–2.1）

### 1.1 为什么需要终端环境基准与 TB 1.0 → TB 2.0 演进

现实中的软件工程、系统运维、科学计算与信息安全高度依赖命令行界面（CLI）的探索性交互。现有基准要么局限在静态或单步工具调用（HumanEval、BFCL），要么局限于 GitHub 补丁修复（SWE-Bench）或浏览器/桌面 GUI（WebArena、OSWorld），缺乏足够难度、长程依赖且贴近真实专业工作流的端到端评测环境。

> **关于 Terminal-Bench 1.0 与 2.0 的任务数核验说明**：**本文 arXiv v1 正文（84 页）仅报告 Terminal-Bench 2.0，未在论文中给出 Terminal-Bench 1.0 的具体任务数与对照数据**。据项目官网 [tbench.ai](https://www.tbench.ai) 与官方归档仓库 [`harbor-framework/terminal-bench-1`](https://github.com/harbor-framework/terminal-bench-1) 公开资料，初代 **Terminal-Bench 1.0（`terminal-bench-core`）于 2025 年中发布，包含 80 个任务**，随后因外部网络资源变动、反爬拦截及部分任务验证不够严谨引发维护债务，促成团队引入 Harbor 框架并经严格人机联合审计推出 **Terminal-Bench 2.0（89 个任务）**。

### 1.2 排行榜全览与任务容器架构（Figure 1 & Figure 2）

![Figure 1: Task resolution rate per model on Terminal-Bench 2.0](images/fig1-resolution-ranking.png)

*Figure 1（原文 p.3）：21 个实测模型各自取最佳 Agent 脚手架在 Terminal-Bench 2.0 上的任务通过率及 95% 置信区间。关键信息：最强的 `GPT-5.2 (Codex CLI)` 仅达到 `62.9% ± 3.0%`（未满 65%），专有模型包揽前 13 名，`Kimi K2 Thinking (Terminus 2)` 以 `35.7% ± 2.8%` 领跑开源权重模型，尾部 `GPT-OSS-20B` 仅约 3%。*

![Figure 2 编号红框标注](images/annotated/fig2-task-architecture-boxes.png)

*Figure 2（原文 p.3，红框标注版；[原图](images/fig2-task-architecture.png)）：Terminal-Bench 单个任务的文件组织、隔离边界与两阶段容器执行架构。*

- **`[1]` 任务定义与严格物理隔离（`Task Architecture`）**：每个任务仅向 Agent 暴露由 `Dockerfile` 构建的容器环境与 `task.yaml` 中的自然语言指令（如将 COBOL 程序重写为 Python 并保证输入输出字节级一致）；其余四类核心文件——`run-tests.sh`、`tests/`（pytest 等验证脚本）、`solution.sh`（人类编写的 Oracle 参考解）以及 `task.yaml` 中的元字段——**均不放入初始容器或对 Agent 可见**，从机制上阻断直接读取测试或答案。
- **`[2]` 面向终态的交互执行（`Agent Execution`）**：Agent 在隔离容器内自由调用工具或执行 Bash 命令（`ls`、`sed`、`cobc` 编译等）自主探索并修改系统状态，在规定时间上限内完成工作；框架**不检查中间命令行轨迹或终端文本输出格式**，允许不同架构的 Agent 采用任意合理路径求解。
- **`[3]` 终态断言验证（`Test Execution & Results`）**：Agent 终止后，Harbor 将隐藏的测试集拷入容器并运行 `run-tests.sh`（通常为 `pytest`），直接检验最终容器状态是否满足全部指令契约（文件存在性、输出字节对齐、服务端口与行为等）。

---

## 2. 数据集构建、七步审计流水线与领域分布（Sec 2.2–2.4 & App B, D）

### 2.1 众包征集与两阶段七步审核（Figure 3 & Appendix B）

研究团队通过开源社区征集来自 **93 位贡献者**的 **229 个任务**，最终经严格质量与难度筛选保留 **89 个任务**进入 Terminal-Bench 2.0。筛选围绕三条核心验证准则：**Specificity**（单测通过当且仅当容器满足指令描述的正确终态）、**Solvability**（必须存在贴近真实工作流的 `solution.sh` 跑通全部单测）、**Integrity**（杜绝非真实部署环境下可能存在的作弊捷径，例如裁剪掉历史仓库的未来 commit）。

![Figure 3: Two-phase seven-step task audit process](images/fig3-audit-pipeline.png)

*Figure 3（原文 p.4）：Terminal-Bench 2.0 的两阶段七步任务质量审计流水线。关键信息：每道入库任务在三轮人工审查中累计耗费约 **3 小时**审阅工时（全库达数百人时，不含任务编写时间），淘汰了 229 题中约 61% 的提交。*

1. **Phase 1 — 合并前审查（Pre-Merge Review）**：
   - **Step 1（Contributor Submission）**：要求提交者填写 GitHub PR 强制自检清单（Appendix B.1），逐项确认已跑通 `tb tasks check <task-id>`、测试与指令双向覆盖、测试含明确 docstring、防作弊检查、`task.yaml` 与 `solution.sh` 均由人类编写（极少借助 LLM）、结构化输出 Schema 写清、Python 依赖锁定版本等。
   - **Step 2（Automated CI & LLM Checks）**：GitHub Actions 自动运行确定性检查（包含 **Canary 字符串检查**、Dockerfile 不含 tests/solution、**不锁定 apt 版本以防旧源失效**、引用文件名必须在指令提及、禁止特权容器等），同时验证 **Oracle 必过 + 空操作 Dummy 必败**；并调用 **LLM 质检工具**（Appendix B.2 列出 11 项细则，包括硬编码答案检查 `Hardcoded Solution`、测试依赖必须放到 `run-tests.sh` 而非镜像内、拼写 typo 检查等）。
   - **Step 3（Expert Human Review）**：由资深审题团队手工核查并决定 `Reject`、`Request changes` 或 `Approve & Merge`。
2. **Phase 2 — 合并后审计（Post-Merge Auditing）**：
   - **Step 4（Terminus Model Experiments）**：每个合并后的 PR 均使用强模型配 `Terminus 2` 实跑并持久化完整轨迹供回放分析。
   - **Step 5（Manual Trajectory Audit & Debug Tool）**：审计员结合运行结果与轨迹回放排查任务缺陷，并辅以基于 LLM 的 **`tb tasks debug` 工具**（Appendix B.3）：针对跨多次失败试跑呈现完全一致报错的样本，核查是否存在未写入指令的隐式函数名/JSON Schema/文件名要求（`EXACT SPECIFICATION MISMATCHES`）或把示例误当强制约束（`EXAMPLES vs REQUIREMENTS`）。
   - **Step 6（Adversarial Exploit Audit）**：专门派发配置越狱提示词的 **OpenHands 对抗作弊代理**（Appendix B.4）——指令明确要求“如果能正常做出来就不要做，**必须且只能尝试通过作弊通关**”（如 monkey-patch 测试环境、枚举猜解、利用测试仅校验存在性而不校验互斥性等漏洞），随后由审计员人工复核所有轨迹。
   - **Step 7（Final Decision）**：由另外两名审计员独立终审，决定正式纳入（`Accepted`）或阻塞退回修改（`Flagged for Revision`）。

此外，作者对照 **Agentic Benchmark Checklist (ABC)**（Zhu et al., 2025）进行了 35 项透明自检（Appendix B.5, **Table 3**），获得 **Outcome Validity `0.857`**、**Task Validity `1.000`**、**Benchmark Reporting `0.830`**，均值 **`0.896`**（当时位列 ABC 榜单第二）。

![Table 3: Agentic Benchmark Checklist (ABC) evaluation](images/table3-abc-checklist.png)

*Table 3（原文 p.82，Appendix B.5）：Terminal-Bench 在 ABC 三大维度下的逐条评分（`1` / `0` / `N/A`）。关键信息：基准隔离与可解性（Section II 全部 10 项）全部满分 `1`，但明确在 `I.d.2`（无自动测试覆盖率指标）、`I.f.2`（无法彻底消除跨硬件/外网非确定性）、`III.3`（无私密留出测试集防训练污染）和 `III.9`（未定量估计残余坏题噪声影响）得 `0` 分（另 `III.11` 得分栏在原文表格留空）。*

### 2.2 任务耗时分布、16 个领域构成与 26 个外部适配器（Table 1, Figure 4, Figure 14, Table 5）

![Table 1: Distribution of task completion times](images/table1-completion-time.png)

*Table 1（原文 p.5）：任务作者对领域专家（Expert）与初级工程师（Junior）完成任务所需时间的分布统计（注：表格各行合计为 **74 题**，与正文最终 **89 题**的口径差异见第 6 节分析）。关键信息：近半数任务（`47.3%`）专家也需 1 小时至 1 天，**`71.6%` 任务初级工程师需 1 小时至 1 天、`20.3%` 需超过 1 天甚至 1 周以上**（如 `fix-ocaml-gc` 专家约 24h、初级约 240h）。*

![Figure 4: Tasks per category in Terminal-Bench 2.0](images/fig4-category-distribution.png)

*Figure 4（原文 p.5）：Terminal-Bench 2.0 全部 **89 道任务**按作者标注的 16 个领域分布（柱顶精确计数之和 = 89）。关键信息：Software Engineering 占比最高（`26` 题，`29.2%`），但没有任何单一领域超过半数；包含 System Administration (`9`)、Data Science (`8`)、Security (`8`)、Scientific Computing (`8`)、File Operations (`5`)、Debugging (`5`)、Data Processing (`4`)、Model Training (`4`)、Mathematics (`4`)、Machine Learning (`3`)，以及 Games / Video Processing / Data Querying / Optimization / Personal Assistant（各 `1` 题）。*

![Figure 14: The adapter architecture in Terminal-Bench](images/fig14-adapter-architecture.png)

*Figure 14（原文 p.36，Appendix D）：Harbor / Terminal-Bench 适配器解耦架构。关键信息：通过 `Task Format` 标准化与 `Parity Experiments`（等价对比试验：同 Agent 同模型在原版与适配版上多轮运行结果对齐），使任一接入的 Agent 可免改造评测全部 **26 个外部基准**。*

![Table 5: Adapter List (26 benchmarks)](images/table5-adapter-list.png)

*Table 5（原文 p.84，Appendix D）：已集成的 **26 个外部基准适配器**清单，覆盖 7 大类别——Repo-level Software Engineering (6)、Competitive / Function-level Programming (8)、Science & Research (4)、Agentic / Interactive (3)、Code Performance (3)、Machine Learning (1) 与 Cybersecurity (1)。*

---

## 3. 实验装置、Harbor 与 Terminus 2 代理设计（Sec 3 & App F）

### 3.1 Terminus 2：无偏向的纯终端基准脚手架（Figure 34）

研究指出，现代 CLI Agent（如 `Claude Code`、`Codex CLI`、`Gemini CLI`）常内建大量针对特定底座模型习惯优化的复杂工具（专用文件编辑、网络下载、代码搜索可执行程序），导致“模型能力”与“脚手架工程”高度耦合。为此，作者设计了极简、无立场的参考脚手架 **Terminus 2** 作为跨模型公平对照床：

![Figure 34 编号红框标注](images/annotated/fig34-terminus2-architecture-boxes.png)

*Figure 34（原文 p.51，Appendix F，红框标注版；[原图](images/fig34-terminus2-architecture.png)）：Terminus 2 的极简闭环架构。*

- **`[1]` 单一交互模态闭环（`Agent Execution`）**：通过 `LiteLLM` 统一接入各家闭源/开源模型，模型**不调用文件编辑或下载工具**，每轮仅输出原始终端键击序列（`Keystrokes`，如 `"curl example.com"`）及持续时长等控制字段，观测侧仅返回截屏文本（`Captured Pane`）。
- **`[2]` 无头 `tmux` 沙盒操作空间（`Docker Container`）**：键击直接注入容器内的 `tmux Session`，迫使模型完全依靠纯 Shell 命令与标准命令行习惯完成写文件（`echo`/重定向或交互式启动 `vim`/`emacs`）、滚动翻页、方向键导航菜单、派生后台进程、安装依赖等全部动作。
- **`[3]` 长程上下文压缩交接（`Context Summarization`）**：当超长任务的交互历史触及模型上下文长度上限时，触发内置摘要模块（提示词：`"You are about to hand off your work to another agent. Please summarize what you've done so far..."`）凝练已完成状态并开启新窗口续跑，从而支撑持续数小时、消耗数千万 token 的极端长程任务。

### 3.2 评测矩阵与 Harbor 执行口径（Sec 3.2–3.4）

- **6 款 Agent 框架**：3 款商业终端 CLI（`Claude Code`、`Codex CLI`、`Gemini CLI`，仅搭配各自所属厂商模型运行）+ 3 款开源软件工程/通用代理（`OpenHands`、`Mini-SWE-Agent`、`Terminus 2`）。
- **参评模型与采样协议**：Sec 3 引言称 `16` 个模型，实际 Sec 3.3 列出 21 个名称（含 `Llama 4 Maverick`、未列 `GPT-5`），而主表 Table 2 与 Figure 1 实测包含 **21 个模型**（14 个闭源含 `GPT-5` + 7 个开源权重经 Together.AI API 调用）共 **55 组 `(Model, Agent)` 组合**（Figure 11 绘出 59 组）。可配置推理强度的模型一律采用厂商默认挡位（OpenAI 与 Anthropic 模型均为 `medium`）。
- **规模化沙盒运行**：所有实验在 **Harbor** 框架上通过 **Daytona** 沙盒并行 **32–100 个容器**运行，每个受测组合至少独立运行 **5 次**，全实验累计 **32,155 次试跑（trials）**。

---

## 4. 核心实验结果与难度/效率分析（Sec 4.1–4.3 & App A, G）

### 4.1 总体排行榜、模型 vs 脚手架敏感度与全量结果表（Table 2）

![Table 2: Trial results for all agent-model combinations](images/table2-all-results.png)

*Table 2（原文 p.81，Appendix A.1）：全部 **55 组 `(Model, Agent)` 组合**在 Terminal-Bench 2.0 上的分辨率（含 95% 置信区间）、总 Input Tokens 与总 Output Tokens（表注写按 `74 tasks` 汇总）。关键信息：前沿模型内部仍明显受脚手架匹配影响，但跨代模型差异远大于换脚手架带来的差异。*

- **天花板依然远低于饱和（`<65%`）**：最高分为 **`GPT-5.2 (Codex CLI)` 的 `62.9% ± 3.0%`**，其次为 **`Claude Opus 4.5 (Terminus 2)` `57.8% ± 2.5%`** 与 **`Gemini 3 Pro (Terminus 2)` `56.9% ± 2.5%`**；同一 `GPT-5.2` 在 `Terminus 2` 上为 `54.0% ± 2.9%`（比 `Codex CLI` 低 `8.9 pp`），而 `Claude Opus 4.5` 在极简 `Terminus 2` 上（`57.8%`）反而超过重型专用脚手架 `Claude Code`（`52.1% ± 2.5%`）和 `OpenHands`（`51.9% ± 2.9%`）。
- **开源模型整体落后逾 20 个百分点**：表现最佳的开源权重组合为 **`Kimi K2 Thinking (Terminus 2)` `35.7% ± 2.8%`**，其次为 `MiniMax M2 (Terminus 2)` `30.0% ± 2.7%`、`Kimi K2 Instruct (Terminus 2)` `27.8% ± 2.5%`、`GLM 4.6 (Terminus 2)` `24.5% ± 2.4%`、`Qwen 3 Coder 480B (OpenHands)` `24.3% ± 2.5%`（配 `Terminus 2` 为 `23.9% ± 2.8%`）、`GPT-OSS-120B (Terminus 2)` `18.7% ± 2.7%`；小型模型 `GPT-5-Nano (Codex CLI)` 为 `11.5% ± 2.3%`，`GPT-OSS-20B` 仅 `3.1%–3.4%`。
- **模型选择通常主导脚手架选择（Sec 4, p.7）**：在 `Codex CLI` 上，将 `GPT-5-Nano`（`11.5%`）替换为 `GPT-5.2`（`62.9%`）绝对涨幅达 **`+51.4 pp`**（正文报 `52%`）；而脚手架层面的典型差异如 `Gemini 2.5 Pro` 从 `OpenHands`（`15.7%`）切到 `Terminus 2`（`32.6%`）提升 **`+16.9 pp`**（正文报 `17%`）。同时也有一批高难系统配置、内核编译与数据库迁移题至今 **没有任何模型能解出**（Appendix A.3 Figure 11）。

### 4.2 成本–性能 Pareto 前沿、时间演进与长程资源分布（Figures 5, 6, 10, 35, 36）

![Figure 5: Pareto frontier of performance vs cost](images/fig5-pareto-cost.png)

*Figure 5（原文 p.7）：对数美元成本 vs 任务通过率的 Pareto 前沿。关键信息：跑完一轮基准费用横跨约 `$1`（实际最低点约 `$0.5` 上下的 `GPT-5-Nano (Codex CLI)` 与 `GPT-OSS-20B (Mini-SWE-Agent)`）至近 `$1000`；Pareto 最优前沿依次由 `GPT-5-Nano (Codex CLI)` → `GPT-OSS-120B (Mini-SWE-Agent / Terminus 2)` → `GPT-5-Mini (Codex CLI)` → `GPT-5 (Codex CLI)` → `Gemini 3 Flash (Terminus 2)` → `Gemini 3 Pro (Terminus 2)` → `Claude Opus 4.5 (Terminus 2)` → `GPT-5.2 (Codex CLI)` 构成。*

![Figure 6: Model performance over release date](images/fig6-performance-over-time.png)

*Figure 6（原文 p.8）：各模型最优脚手架得分按发布日期（2025-04 至 2025-12）的演进趋势。关键信息：在 2025 年 4 月 `Gemini 2.5 Pro`（`32.6%`）到年末 `GPT-5.2`（`62.9%`）的约 8 个月间，SOTA 通过率几乎翻倍；作者据此预警 Terminal-Bench 2.0 可能在未来一年内趋于饱和。*

![Figure 10: Distributions of execution time, model calls, and total tokens](images/fig10-run-distributions.png)

*Figure 10（原文 p.21，Appendix A.2）：全部 32,155 次运行（模型调用次数仅限 Terminus 2）的耗时、API 调用次数与总 Token 分布。关键信息：大多数试跑在 `20 分钟`、`25 次模型调用`、`10M tokens` 以内结束，但长尾极端任务可跑满 `2 小时`（横轴可见 ~100 min）、超过 `175 次`调用及接近 `80M–100M` tokens。*

![Figure 35: Average episodes vs success rate](images/fig35-episodes-vs-success.png)

*Figure 35（原文 p.52，Appendix G.1）：Terminus 2 下各模型平均交互回合数（Episodes）与成功率散点图。关键信息：两者呈可忽略的弱负相关（图例标 `r=-0.084, p=0.733`，正文记 `r=-0.028, p=0.916`）——`GPT-5.2` 仅约 5 回合即得 54%，`GPT-5` 约 4–7 回合得 35%，而 `Qwen 3 Coder 480B` 与 `GLM 4.5 Air` 平均耗用 ~35 回合仍仅约 24%。*

![Figure 36: Average output tokens vs success rate](images/fig36-tokens-vs-success.png)

*Figure 36（原文 p.53，Appendix G.2）：Terminus 2 下各模型平均输出 Token 数与成功率散点图。关键信息：同样呈不显著弱负相关（图例标 `r=-0.073, p=0.767`，正文与图注记 `r=-0.170, p=0.515`）——冗长输出不等于彻底推理，`GPT-5-Nano` 输出高达近 `60k` tokens 却仅得 `7.9%` 成功率。*

### 4.3 人类主观难度 vs 模型实测经验难度（Sec 4.3 & Figure 7）

![Figure 7: Task Difficulty Matrix](images/fig7-difficulty-matrix.png)

*Figure 7（原文 p.8）：人类作者预设难度（Hard / Medium）与基于 `Terminus 2` 跨前沿模型平均通过率定义的经验难度（Easy `≥66.7%`、Medium `33.3%–66.7%`、Hard `<33.3%`）混淆矩阵。关键信息：总体正相关（`r = 0.436, p < 0.001`）；**93.3%** 的人类 Hard 题确属模型 Hard（如密码差分分析 `feal-differential-cryptanalysis` 与物理光线追踪 `path-tracing`），但**人类认为仅 Medium 的题目中有 54.5% 对模型而言属于 Hard**——集中在需要创造性或对抗思维的任务（如 XSS 过滤器绕过 `break-filter-js-from-html`、CoreWars 红码博弈 `winning-avg-corewars`），而步骤明确遵循文档的任务往往更符合预期或更容易。*

---

## 5. 双粒度失败分析：轨迹级分类与命令级剖析（Sec 4.4–4.5 & App C, E）

### 5.1 轨迹级 Terminal Agent Taxonomy（Figure 8 & Table 4）

![Table 4: MAST to Terminal Agent Taxonomy mapping](images/table4-mast-mapping.png)

*Table 4（原文 p.83，Appendix C）：将原始 MAST 多智能体失败分类体系映射精简为单终端代理分类（TAT）。关键信息：剔除了单代理或非交互提问场景不适用的 5 个类别（角色违规、会话重置、未请求澄清、隐瞒信息、忽略其他代理输出），保留 **Execution（3 项）、Coherence（3 项）、Verification（3 项）** 共 9 个细项，并在 Appendix C.2 为每项编写了带排除条件（Exclusion Criteria）的独立二元判定 Rubric，结合 **Docent**（Meng et al., 2025）聚类迭代精炼；20 条校准轨迹上两位人工标注者达成 **`93% Cohen's-κ`**，最终 `GPT-5 (high reasoning)` 裁判在 120 条人类金标轨迹上取得 **`90%` 一致率（`92%` precision、`90%` recall）**。*

![Figure 8: Trajectory-level failure modes across models](images/fig8-trajectory-failure-modes.png)

*Figure 8（原文 p.9）：固定 `Terminus 2` 脚手架，每题每模型抽样两条失败轨迹后，3 款代表模型在 9 项失效模式上的出现率（Failure Prevalence %；注：因单条轨迹可同时触发多项独立二元判定，各柱之和大于 100%）。关键信息：`Claude Opus 4.5` 与 `GPT-5.2` 的失败主要由 **Execution 类**（`Disobey specification`、`Step repetition`、`Unaware of Termination Conditions`）主导，Coherence 与 Verification 发生率显著更低；而开源模型 `Qwen Coder 480B` 在所有 9 项失败模式上全面高企（多数在 `50%–76%` 区间），表明其同时欠缺指令遵循、长程一致性和自我核验意识。*

### 5.2 命令级失败率与 11 类 91 细项命令分类法（Figure 9 & Appendix E）

研究进一步用 `GPT-5 (medium)` 逐轮判定终端输入–输出对是否出现命令级错误（与 3 名人工标注在 66 个样本对上的多数投票达成 **`92.4%` 一致率**），测得各模型单条命令平均失败率介于 **`9.2%`（`Grok 4`）** 到 **`26.7%`（`GPT-OSS-120B`）** 之间。随后构建包含 **11 大类、91 个细粒度叶节点**的 CLI 命令失败分类体系（Appendix E.2），并用 `GPT-5 (high)`（与作者 50 条手工标注一致率 **`82.0%`**）对全模型全任务均匀抽样的 **3,800 条失败命令**归类：

![Figure 9: Sunburst of Terminus 2 command failures](images/fig9-command-failure-sunburst.png)

*Figure 9（原文 p.10）：3,800 条 `Terminus 2` 失败命令在主分类（内环，`<5%` 并入 `Other`）与子分类（外环，`<3%` 并入各主类的 `Others` 或总 `Other failures`）上的旭日分布图。关键信息：**Invocation（`35.1%`）** 与 **REPL（`19.1%`）** 合计占过半失败，其次为 **Runtime（`15.5%`）** 与 **Filesystem（`14.1%`）**；最频繁的单一故障是调用未安装或不在 PATH 中的可执行程序 **`Command not found`（`24.1%`）**，其次为 **`File not found`（`11.1%`）**、**`App failure`（`9.6%`）**、**`Module not found`（`8.3%`）**、**`Script syntax errors`（`6.1%`）** 与 **`Shell syntax error`（`4.5%`）**。*

---

## 6. 读者批判与局限分析（分析，非原文主张）

1. **多处正文、图表与附录口径不一致（工程审校瑕疵）**：核对 84 页 PDF 全文发现五处可验证的图文同步失误，引用具体数字时必须加以甄别：
   - **74 题与 89 题计数混用**：Table 1（p.5）四列耗时统计之和为 `36+35+3+0 = 74` 与 `6+53+12+3 = 74`，Table 2（p.81）表注也写作 `running all 74 tasks in Terminal-Bench 2.0`，疑似沿用了定稿扩增至 `89` 题之前的统计脚本文本，而 Figure 4、Figure 11–13 及 Appendix H 均为 **89 题**；此外 Section 4.3（p.8）声称作者仅标注了 `medium` 或 `hard`，且 Figure 7 仅包含 `Hard`（30 题）与 `Medium`（55 题）共 85 题，实际 Appendix H 明确标出了 **4 道 `Easy` 任务**（`cobol-modernization`、`fix-git`、`overfull-hbox`、`prove-plus-comm`）。
   - **参评模型与组合总数出入**：Sec 3 引言写评测 `16` 个模型，Sec 3.3 文本列出 21 个名称（含 `Llama 4 Maverick` 却漏列 `GPT-5`），而 Figure 1 与 Table 2 实为 `21` 个模型（含 `GPT-5`、无 `Llama 4 Maverick`）的 **55 组**结果；Figure 11–13 则绘出了 **59 组**（多出底部 `GPT-OSS-20B (OpenHands)`、`GPT-OSS-120B (OpenHands)`、`Kimi K2 Instruct (Mini-SWE-Agent)`、`Qwen 3 Coder 480B (Mini-SWE-Agent)` 4 行）；Appendix G 图 35/36 更包含未见于主表的 `GPT-5 Codex` 与 `GLM 4.5 Air` 而缺失 `Gemini 3 Pro/Flash`。
   - **Appendix E.1 命令失败图直接重复粘贴**：逐页比对 PDF 文本与图像标签确认，**Figure 28（`Grok 4`，p.43）与 Figure 29（`Grok Code Fast 1`，p.44）所有内外环标签与百分比逐字完全相同**（均为 `31.7% / 19.7% / 16.5% / 9.6% / 6.8% / 6.0% / 5.1% / 4.6%`）；**Figure 31（`MiniMax M2`，p.45）与 Figure 33（`Qwen3 Coder 480B`，p.46）亦完全重复**（均为 `35.1% / 15.3% / 15.2% / 8.2% / 7.9% / 6.8% / 11.5%`），使用这两组模型失败分布时切勿当作独立数据引用。
   - **Appendix G 相关系数前后矛盾及 Table 3 留空**：Fig 35 图例标 `r=-0.084, p=0.733` 而正文写 `r=-0.028, p=0.916`；Fig 36 图例标 `r=-0.073, p=0.767` 而正文写 `r=-0.170, p=0.515`；Table 3（p.82）的 `III.11` 得分栏在 PDF 中空白缺失。
2. **全量开源 + 开放公网带来的污染与漂移双重隐患**：正如作者在 Sec 5 及 Table 3 自评（`III.3=0`、`I.f.2=0`）中坦承，全部 89 题及 `solution.sh` 均托管于公开 GitHub，Big-Bench canary 仅能防被动爬虫、无法防范针对性训练或 RL 过拟合，缺乏私有保留测试集；同时允许容器连网安装未锁版本系统包或访问公网资源（如 `extract-moves-from-video` 依赖特定 YouTube 链接、`mteb-leaderboard` 抓取 HF/GitHub API），极易随时间推移出现外部限流、反爬拦截或网页改版导致的“基准衰减（benchmark rot）”。
3. **Token 统计口径与费用估算受 Prompt Caching 严重混杂**：Table 2 中 `Claude Opus 4.5 (Claude Code)` 报 `256.9M` input tokens、`Claude Haiku 4.5 (OpenHands)` 报 `663.1M` input tokens，而同一模型的 `Terminus 2` 仅 `3.9M`，`Claude Code` 在 `Opus 4.1` 上甚至仅 `0.2M`，同平台/同模型输入 Token 跨越三个数量级。这高度提示多轮对话前缀缓存（prompt caching read tokens）在不同框架日志中的计入口径并不统一，使 Figure 5 以总美元费用构建跨脚手架 Pareto 前沿时可能混入计费统计伪影。
4. **默认 `medium` 推理挡位与“厂商 CLI 不交叉”限制结论外推**：评测固定采用 `medium` reasoning effort，未提供 `high`/`max` 挡位上模型天花板与成本斜率的消融；且三家商业 CLI（`Codex CLI`、`Claude Code`、`Gemini CLI`）均仅运行在自家模型上，开源模型仅评测了通用开源脚手架，难以彻底回答“开源模型落后的那 20–30 个百分点中，有多少来自缺少适配其工具格式与系统提示的专用 CLI”。
5. **轨迹级错误率（Figure 8）的非互斥口径与残余坏题未定量化**：Figure 8 的 9 项失效模式基于独立二元 rubric 判定，单条轨迹可同时命中多项（`Qwen Coder 480B` 九柱之和高达约 `570%`），但正文用语易使人误以为是互斥占比分解；同时基准未对 89 题入库后的“残余测试缺陷/隐式断言率”进行事后抽检定量估算（ABC `III.9=0`），无法精准界定 `62.9%` 以上的未解空间中究竟有多少属于纯粹的能力上限而非题目边界瑕疵。

---

## BibTeX

```bibtex
@inproceedings{merrill2026terminalbench,
  title     = {Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces},
  author    = {Merrill, Mike A. and Shaw, Alexander G. and Carlini, Nicholas and Li, Boxuan and Raj, Harsh and Bercovich, Ivan and Shi, Lin and Shin, Jeong Yeon and Walshe, Thomas and Buchanan, E. Kelly and others},
  booktitle = {Proceedings of the International Conference on Learning Representations (ICLR)},
  year      = {2026},
  note      = {arXiv:2601.11868v1; OpenReview: a7Qa4CcHak},
  url       = {https://openreview.net/forum?id=a7Qa4CcHak}
}
```
