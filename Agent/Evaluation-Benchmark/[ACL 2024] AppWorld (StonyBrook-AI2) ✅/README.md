# AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents

| 元信息 | |
|---|---|
| **标题** | AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents |
| **作者** | Harsh Trivedi†, Tushar Khot‡, Mareike Hartmann⋄, Ruskin Manku†, Vinty Dong†, Edward Li†, Shashank Gupta‡, Ashish Sabharwal‡, Niranjan Balasubramanian† |
| **机构** | †Stony Brook University · ‡Allen Institute for AI · ⋄Saarland University |
| **发表** | **ACL 2024 Best Resource Paper**（*Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*，2024 年 8 月，Bangkok，pp. 16022–16076 · [ACL Anthology 页面](https://aclanthology.org/2024.acl-long.850/) · [官方 PDF](https://aclanthology.org/2024.acl-long.850.pdf)） |
| **DOI** | [`10.18653/v1/2024.acl-long.850`](https://doi.org/10.18653/v1/2024.acl-long.850) |
| **arXiv** | [arXiv:2407.18901](https://arxiv.org/abs/2407.18901)（`cs.SE`，2024-07-26，ACL'24 Camera Ready，55 页） |
| **代码 / 数据** | [GitHub: stonybrooknlp/appworld](https://github.com/stonybrooknlp/appworld) · [项目主页: appworld.dev](https://appworld.dev/) |
| **类型** | 资源与基准论文（高保真多应用 API 执行沙盒 `AppWorld Engine` + 交互式代码生成智能体基准 `AppWorld Benchmark`） |

> **当前深度**：完整通读 + 全核心图表提取与编号红框标注（2026-12-13 通读 **ACL 2024 正式版** 10 页正文及 45 页附录 `App. A–L` 共 55 页，核验官方 `.bib` 与 ACL Anthology 获奖记录；提取 7 张核心原图/原表，并对 Figure 1、Figure 2 架构图与 Table 3 主结果表完成零遮挡编号红框标注）。

---

## 一句话总结

针对现有工具调用基准大多停留在 `1–4` 次线性 API 调用、缺乏真实执行反馈与强状态校验的短板，本文历时 14 个月由作者团队手写构建 **>100K 行代码**的 **AppWorld** 体系：其中 **AppWorld Engine（60K LOC）** 基于 FastAPI 与 SQLite 模拟 **9 个日常应用**、**457 个 API**（1,470 个参数，含 1,780 条单元测试、**98% 代码覆盖率**）与 **106 名虚拟用户**的跨年社交/生活数据（`101` 张表、`~370K` 行），提供可冻结时间、可无服务器单进程秒级重置的 IPython 交互式代码沙盒；**AppWorld Benchmark（40K LOC）** 包含 **250 个场景 × 3 组对照变体 = 750 个高交互任务**（平均需调用 **`9.5` 个唯一 API**、编写 **`41–57` 行**含循环与条件控制流的代码），采用**基于数据库哈希差分（`D^\Delta_i`）的单元测试**同时验证目标达成与“零附带损伤（collateral damage）”。在 `Test-N`（168 题）与含未见应用 `Amazon`/`Gmail` 的 `Test-C`（417 题）上，最强基线 **`GPT4O + ReAct` 的任务完成率（TGC）仅 `48.8%` / `30.2%`**，要求同一场景 3 个变体全通的**场景完成率（SGC）更跌至 `32.1%` / `13.0%`**；其余开源模型 `LLaMA3-70B`、`DeepSeek-Coder-33B` 最高仅 `24.4%` / `13.1%`（`Test-C` 仅 `7.0%` / `5.8%`），微调专模 `CodeAct` 与 `ToolLLaMA` 全零分，且给予 **Oracle API** 后 `GPT4O + ReAct` 也仅微升至 `54.8%` / `35.2%`，证明瓶颈在于**交互式推理、复杂代码控制流与错误自适应**而非单纯的 API 检索。

---

## 核心贡献

1. **可控、高保真且“无服务器单进程”的多应用生态沙盒 AppWorld Engine（§2, Fig 2, App. C–D/I/L）**：手工实现 `Amazon`、`Spotify`、`Venmo`、`Gmail`、`Todoist`、`SimpleNote`、`Splitwise`、`FileSystem`、`Phone` 9 大日常应用及 `ApiDocs`、`Supervisor` 2 个辅助应用（共 **457 个 API**，约 `142K` tokens 文档），用 FastAPI `TestClient` + 内存 SQLite FTS + `freezegun` 将 Web 服务、数据库和搜索整合进单 Python 进程，任务加载 **< 0.5 秒**、状态对比 **< 0.6 秒**，同时提供 1,780 条 API 单元测试（98% 覆盖率）确保鲁棒性。
2. **由场景生成器驱动、带对照集与真实障碍的 750 题基准 AppWorld Benchmark（§3, Figs 1 & 3, Tables 1–2, App. A–B/H/J）**：每套场景编写 `Setup`、`Validation Solution` 与 `Evaluation` 三段程序（总计 >40K LOC），系统性保证任务 **Well-Defined（前提成立）**、**Has Distractors（干扰项丰富）**、**Has Hurdles（如默认银行卡过期等现实障碍）** 并构成 **Contrast Set（每场景 3 个变体）**；专门划出要求调用未见应用（`Amazon`、`Gmail`）的 **417 题挑战集 `Test-C`**（`Test-N` 168 题，共 750 题）。
3. **进程无关（Process-Agnostic）的数据库状态 Diff 与零副作用评估协议（§3.2, Fig 2, App. D）**：不比对固定轨迹或调用 LLM 裁判，而是通过行级 `record_hash` 与表级计数器高效提取末态与初态的数据库差异 $D^\Delta_i$，用程序化断言同时验证**必要变更集**（$C^{\text{expect}}_i \subseteq D^\Delta_i$）与**禁止未授权变更集**（$D^\Delta_i \subseteq C^{\text{expect}}_i \cup C^{\text{allow}}_i$），并提出兼顾准确度与鲁棒性的双指标 **TGC**（单题通过率）与 **SGC**（场景 3 变体全通过率）。
4. **系统性基线横评与瓶颈拆解（§4, Table 3, Fig 4, App. E–F）**：评测 `GPT4O`、`GPT4Trb`、`LLaMA3`、`DeepSeek` 搭配 `ReAct`、`PlanExec`、`FullCodeRefl`、`IPFunCall` 以及 `CodeAct`、`ToolLLaMA`（实验总 API 开销约 **$10K**）。用 **Oracle API 消融**证明 API 召回（`87 / 71 F1`）并非核心障碍，真正制约 Agent 的是不交互幻觉、Schema 误读、指令遗漏、常识错位及长轨迹遗忘。

---

## 对我们的用处

- **评估沙盒与“零附带损伤”状态 Diff 评测范式**：构建涉及读写真实状态的工具使用/代码智能体基准时，直接照搬 AppWorld 的 **$(C^{\text{expect}}_i \subseteq D^\Delta_i \land D^\Delta_i \subseteq C^{\text{expect}}_i \cup C^{\text{allow}}_i)$** 双边集合检查思想极其重要——既允许 Agent 用多种等价路径完成任务（如从邮件或订单接口查收据），又强制审计“不准改动的表/文件/条目”，防止 Agent 用暴力清空或误操作侥幸过关；同时“每场景 3 个变体构成 Contrast Set + SGC 场景全通率”能直接把虚高单题蒙对的分数压回真实鲁棒性水平。
- **把“强交互需求（Strong Interaction Requirement）”与未见工具划分纳入基准设计**：AppWorld 将任务划分为可单轮写死的“弱交互”与**理论上必须先读环境文本/当前时间再决定后续分支**的“强交互”（App. A），并以 `Amazon`/`Gmail` 作为测试集限定未见应用（`Test-C`）防止模型背诵训练集接口。这套分层设计可以直接用来检验一个任务集是否真正测出了交互闭环能力，还是只测了单轮 API 记忆。
- **ACL 2024 Best Resource Paper 版式、Figure 1、结果表与叙事工艺分析**：
  1. **双线架构与视觉识别**：论文首页主标题直接配定制彩色聚合图标，通篇将系统明确拆分为 **Engine（60K LOC 环境底座）** 与 **Benchmark（40K LOC 任务与断言）** 两半，使贡献列表（§1）、总览架构图（Fig 2 左右双栏）与正文章节（§2 vs §3）形成严格的一一映射，评委一眼就能看清资源工作的工程厚度与可复用边界。
  2. **Figure 1 的高密度“微剧场”构图**：首页右栏 Figure 1 仅占半栏篇幅，却通过“顶部任务头（9 个应用图标 + 用户头像 + 竖排标签 `Personal Temporal Multi-App Task`）→ 思维气泡 → 黑色代码框 → 蓝色环境返回条 → 右侧三段颜色编码竖条（红 `APIs` / 绿 `Environment Interaction` / 青 `Rich Code`）”的交互式对话流，在 15 秒内直观对比出“为什么常规 1–4 步工具调用远远不够”。更巧的是，正文 §1 第 2 段直接按 `1st / 2nd / 3rd code block` 逐块引用，同一例子在 §2.2、§3.3（App. J Listing 1–3）和 App. A 反复深化，形成极强的主线贯穿感。
  3. **紧凑的双层分组结果表（`Table 3`）**：针对多底座模型 × 多 Agent 方法 × 多测试集 × 双指标的复杂矩阵，作者将 `Base LLM` 作为左列大块分组（用横线分隔 `GPT4O`、`GPT4Trb`、`LLaMA3`、`DeepSeek` 与微调专模），`Method` 居次，右侧列头设为 `Test-N (TGC | SGC)` 与 `Test-C (TGC | SGC)`，组内最优值直接加粗。整张主结果表塞进单栏且留白舒适，纵向呈现模型代差、横向暴露 `Test-N → Test-C` 与 `TGC → SGC` 的双重断崖。
  4. **9 页正文 + 45 页可复现附录的论证节奏**：正文严格把叙事收敛在“动机（Fig 1）→ 底座（§2/Fig 2）→ 基准构造与验证（§3/Fig 3/Table 2）→ 震撼低分（§4.2/Table 3）→ 主动反驳‘只是 API 检索难’质疑（§4.3 Fig 4 + Oracle API 消融表）→ 4 类错误归纳”的紧凑闭环里，同时把完整的 Setup/Gold/Eval 源码样例（App. J）、全套 Prompt（App. K）、数据过滤金丝雀串与接口清单（App. L）全部规范放入附录，兼顾了可读性与审稿可信度。

---

## 1. 动机、强交互任务定义与 Figure 1 解析（§1, §5, App. A & G）

![Figure 1 编号红框标注](images/annotated/fig1-example-task-boxes.png)

*Figure 1（ACL 2024 p.16022 右栏，编号红框标注版；[原图](images/fig1-example-task.png)）：AppWorld 中的典型跨应用日常任务（“播放一首时长足够今天锻炼的 Spotify 歌单，锻炼计划在 SimpleNote 中”），用竖排标签高亮了任务对交互与复杂代码的硬性要求。*

- **`[1]` 个人化、强时间依赖的多应用任务入口（Personal Temporal Multi-App Task）**：用户 `Joe` 拥有 9 个日常应用账号，向助手发出指令：“*Play my Spotify playlist with enough songs for the entire workout today. My workout plan is in SimpleNote.*”注意指令本身**既没有给出今天是星期几，也没有给出今天的锻炼时长，更没有说明笔记标题与内容格式**。
- **`[2]` API 调用与环境交互双闭环（`APIs` + `Environment Interaction`）**：Agent 无法单靠静态知识写完代码，必须先用代码登录 `SimpleNote` 搜索并打印笔记（得到非结构化文本 `... Monday: ... 25 minutes ... Tuesday ... 45 minutes ...`），看到笔记按星期几排期后，再主动在沙盒中执行 `print(datetime.now().strftime("%A"))` 探测系统冻结时间，获知环境当天是 `Tuesday`，由此推理出目标时长 `workout_mins = 45`。
- **`[3]` 含复杂控制流与多跳聚合的“富代码”（`Rich Code`）**：拿到 `45` 分钟后，Agent 仍需登录 `Spotify`、拉取歌单列表、在**嵌套 `for` 循环**中逐首累加 `show_song(song_id)["duration"]`、用 `if total_duration >= workout_mins` 判定并调用 `play_music` 后 `break` 退出。

在 **Appendix A** 中，作者将此类任务形式化定义为**强交互需求（Strong Interaction Requirement）**——与“播放名为 `Workout` 的歌单”这种知道 Schema 就能一气呵成写出的**弱交互**任务不同，强交互任务即便拥有完美 API 文档，**在理论上也不可能不经环境探测与自然语言解析而一次性编码完成**。相比之下，现有工具调用基准（Gorilla、ToolLLM、API-Bank、RestGPT、ToolTalk）通常只要求 `1–4` 次线性 API 调用，且依赖 LLM 或人工比对单条参考路径（§1, §5）；而 Web/GUI 导航基准（WebArena、Mind2Web、OSWorld、AndroidWorld）聚焦视觉/HTML 界面点击，AppWorld 则填补了**“大跨度 API 组合 + 交互式 Python 编程 + 严格数据库状态评估”**的空白（App. G）。

---

## 2. AppWorld Engine：可控执行环境与模拟人类生态（§2, App. C–D/I/L, Fig 2）

![Figure 2 编号红框标注](images/annotated/fig2-architecture-boxes.png)

*Figure 2（ACL 2024 p.16024 通栏，编号红框标注版；[原图](images/fig2-architecture.png)）：左半为 AppWorld Engine 底座世界（9 大应用 + ApiDocs + 本地数据库与人际关系网络），右半为 AppWorld Benchmark 的有状态交互执行与程序化状态断言流程。*

- **`[1]` AppWorld Engine 模拟世界（9 应用 + 2 辅助应用 + 106 人关系图谱）**：
  - **应用与 API 规模（§2.1, App. L）**：9 个真实风格应用——`Amazon`、`Spotify`、`Venmo`、`Gmail`、`Todoist`、`SimpleNote`、`Splitwise`、`FileSystem`、`Phone`，共 **457 个 API**（平均每应用 ~50 个）、**1,470 个参数**。另配 2 个系统辅助应用：**`ApiDocs`**（4 个 API：`show_app_descriptions`、`show_api_descriptions`、`show_api_doc`、`search_api_docs`，供 Agent 自主按需检索共 ~142K tokens 的全量文档）与 **`Supervisor`**（6 个 API：获取委托人姓名/邮箱、收货地址、银行卡、各应用账号密码，以及读取当前任务 `show_active_task` 和提交终态 `complete_task`）。
  - **高保真联动与单元测试（§2.2, App. I）**：API 实现共 **26K LOC**，支持认证鉴权、权限隔离、分页检索、结构化 422 校验报错，以及同应用/跨应用级联状态变更（如 Amazon 下单后同时清空购物车并发送 Gmail 确认邮件）。全套 API 经 **~1,780 条单元测试（34K LOC）**验证，平均每 API ~4 条测试，代码覆盖率达 **98%**；参数约束与返回 JSON Schema 由 FastAPI 自动生成以杜绝文档与实现脱节。
  - **Base DB 与虚拟人类生态（§2.3）**：底层数据库含 **101 张表、726 列、~370K 行**。为避免直接写 SQL 破坏一致性，作者先生成 **106 名年龄 19–60 岁的虚拟居民**，在 `Phone` 通讯录中建立 `Friend`、`Roommate`、`Partner`、`Son`、`Mother`、`Brother`、`Coworker`、`Manager` 等人际关系，再**通过实际调用历史时间戳的 API**（`freezegun`）按常识生成两年跨度的生活记录（如室友间分摊房租，同事间不平摊房租），仅对少量无关精确语义的文本（如 Venmo 转账备注）用 ChatGPT 辅助生成并人工审核，对关键语义条目（如锻炼笔记）坚持手写。
- **`[2]` 基于 IPython 的有状态“无服务器”交互执行流（§2.1, App. C）**：
  - Agent 在类似 Jupyter Notebook 的 **IPython 执行壳**中多轮编写并运行 Python 代码（复用前一轮变量），可调用封装函数 `apis.spotify.login(...)` 或标准 REST 请求（支持任意语言 HTTP 访问）。
  - **工程亮点——单进程无服务器化（App. C）**：借助 **SQLite（内存模式 + FTS 全文检索）** 与 **FastAPI `TestClient`**，Web 服务端、搜索引擎、数据库与客户端全部运行在**同一 Python 进程**内，省去多服务启停与端口管理，单题环境加载平均耗时 **< 0.5 秒**（常规 MacBook Pro）。默认禁用 `os.write`、`shutil.rmtree`、`subprocess.call` 等危险系统调用，并附带支持 gVisor 的 Docker 镜像；通过 `freezegun` 锁定任务时间点 `t^s_i`，保证任意多次重跑结果严格可复现。
- **`[3]` 面向数据库 Diff 的状态断言（`EvalTests(S1, Sn)`）**：待 Agent 调用 `supervisor.complete_task(answer=...)` 结束交互后，评测器对比起始状态 $S_1$（即 $D^s_i$）与终止状态 $S_n$（即 $D^f_i$），如图中示例校验：`Venmo Requests / Transaction / User` 之外的表无变化（防副作用）、新更新请求均来自室友、来自本月（图中红叉示错）、且均为同意而非拒绝。

---

## 3. AppWorld Benchmark：场景生成器与状态差分评估（§3, App. B/D/H/J, Fig 3, Table 2）

![Figure 3: Task Generator Overview](images/fig3-task-generator.png)

*Figure 3（ACL 2024 p.16026 通栏，[原图](images/fig3-task-generator.png)）：单一 Task Scenario 下的 Task Generator 全流程，涵盖 Setup 变体生成（构建 Contrast Set）、Gold Solution 验证闭环与基于数据库表的程序化评估。*

### 3.1 Task Generator：四条硬性质与三段式代码工程（§3.1, §3.3, App. J）

围绕 250 个日常任务蓝图（Task Scenario），作者历时 5 个月编写超过 **40K LOC**（不含空行与注释，`ruff` 格式化）的任务生成器模块（完整代码示例如 App. J Listings 1–3），每个生成器包含三部分：
1. **`Setup`（§3.1）**：以 `(Base DB, Base Date Time)` 为输入，为同一场景实例化出 **3 个不同监督者/占位符/初始状态的任务变体（Contrast Set）**，并在代码层强制确保四条性质（更多场景案例见 Tables 1, 8, 9）：
   - **Well-Defined（前提良定义）**：如“复购上次买的 T 恤”，确保该用户在历史上确实买过且目标颜色有货。
   - **Has Distractors（强干扰项）**：同一用户存在多次不同颜色/尺码的历史订单、无关好友邮件或近似时长歌单，迫使 Agent 真正检索并推理筛选。
   - **Has Hurdles（现实障碍）**：如默认银行卡已过期需切换可用卡、首选物流商不可用需回退备选（`Listing 1` 中还故意限制其它歌单时长落在 `[workout-15, workout-5]` 区间以制造近似干扰）。
   - **Forms Contrast Set（构成对照集）**：同一场景的 3 个变体在条件分支上取不同路径（如变体 $T_1$ 首选颜色有货、变体 $T_2$ 缺货必须退回原色）。
2. **`Validation Solution`（§3.3）**：作者为每个场景手工编写可运行的“Gold 求解代码”（借助少量关于笔记分隔符等内部结构先验绕开自然语言歧义），在端到端测试中验证 `Setup` 生成的每个任务都可被程序化解决，防止后续修改底层 DB 或 API 时静默破坏任务可解性。
3. **`Evaluation`（§3.2, App. D）**：结合 `Expected` 隐含真值 $E_i$（其中 **15%** 为 QA 类任务，带非空 `answer` 字段）运行单元测试断言。

### 3.2 哈希差分评估与数据集划分（§3.2, §3.4, Table 2）

针对大型数据库（101 表、`~360K–370K` 行）逐行做 Diff 过慢的问题，引擎在内存中为每行维护不含 ID 的 `record_hash` 并为每张表维护递增变更计数器（App. D）：评估时跳过计数未变的表，快速提取增删改集合 $D^\Delta_i$，单题评测仅需 **< 0.6 秒**。判定逻辑同时约束**完成目标**（$C^{\text{expect}}_i \subseteq D^\Delta_i$）与**无附带损伤**（$D^\Delta_i \subseteq C^{\text{expect}}_i \cup C^{\text{allow}}_i$，其中 $C^{\text{allow}}_i$ 容许如下单后清空购物车等合理副产物）。

评价指标定义两条标尺：
- **TGC（Task Goal Completion）**：全部评测单元测试均通过的任务百分比；
- **SGC（Scenario Goal Completion）**：某任务场景下**全部 3 个 Contrast Set 变体均通过**的场景百分比，用于剔除“碰巧蒙对一种分支”的脆弱策略。

![Table 2: Per-task statistics](images/table2-dataset-stats.png)

*Table 2（ACL 2024 p.16028 左栏，[原表](images/table2-dataset-stats.png)）：AppWorld Benchmark 常规分布（`Test-N*` 为 `Train / Dev / Test-N` 同分布并集，共 333 题）与挑战集 `Test-C`（417 题）的逐任务复杂度均值与最大值统计。*

全集 **750 题（250 场景）** 划分为 **`Train`（105 题 / 35 场景）**、**`Dev`（60 题 / 20 场景）**、**`Test-N`（168 题 / 56 场景）** 与 **`Test-C`（417 题 / 139 场景）**。其中 `Test-C` 囊括**所有至少涉及指定未见应用 `Amazon` 或 `Gmail` 中任一 API 的任务**，强制模型现场阅读接口文档而非背诵训练集常见动作；其余场景随机切分至 Train / Dev / Test-N。从 `Table 2` 可见，`Test-C` 在平均应用数（`2.0` vs `1.5`，最多 `6` 个）、唯一 API 数（`10.5` vs `8.2`，最多 `26` 个）、总调用次数（`46.8` vs `42.5`，最多 **`649` 次**）、参考代码行数（`56.9` vs `41.3` 行）、断言数（`8.0` vs `5.9` 条）和手工难度等级（`2.3` vs `1.9`）上全面高于常规分布；全库 **86%** 的任务使用互异的 API 集合，横跨 **52** 种应用组合。

---

## 4. 评测实验、难度曲线、Oracle API 消融与错误解剖（§4, App. E–F）

### 4.1 评测基线与上下文策略（§4.1, App. E）

作者测试了 6 类代表性编码/决策 Agent 方法，全部采用贪心解码（`temperature=0`），以调用 `supervisor.complete_task` 或触达最大步数上限终止：
- **自主查文档探索类**（不在 prompt 塞入预测文档，而是引导 Agent 调用 `ApiDocs` 按需查档；轨迹超过 `20,000` 字符时保留最近 2 步观测，由旧到新把早先 JSON 输出替换为 `[NOT SHOWN FOR BREVITY]` 或整段删为 `[TRIMMED HISTORY]`）：**`ReAct`**（1-shot，最多 100 次 LLM 调用）与 **`PlanExec`**（3-shot 先一次性规划 + 5-shot ReAct 分步执行，带已执行变量上下文）。
- **API 预测 + 文档前置注入类**（用同底座 LLM 作为 API Predictor 从全库 API 描述中挑出相关接口，再把文档注入提示词；`CodeAct` 与 `ToolLLaMA` 的 API Predictor 使用 `GPT4O`）：**`FullCodeRefl`**（3-shot 一次性生成完整脚本，报错时按 Reflexion 反思重试最多 5 轮）、**`IPFunCall`**（3-shot 批量并行 Function Calling，最多 15 轮）、**`CodeAct`**（基于 CodeActInstruct 微调的 `Mistral-7B`，最多 10 轮）与 **`ToolLLaMA`**（基于 ToolBench 微调的 `LLaMA`）。

底座模型覆盖闭源 **`GPT4O`（`gpt-4o-2024-05-13`）**、**`GPT4Trb`（`gpt-4-turbo-2024-04-09`）** 与开源 **`LLaMA3`（`Llama-3-70b-chat-hf`）**、**`DeepSeek`（`deepseek-coder-33b-instruct`）**（`GPT4` 与 `Gemini Pro 1.5` 因早期 Test-N 效果明显落后或贵 6 倍 / 限流严重而被排除在全集外，见 App. F.5 Table 7）。全部实验 API 费用约 **$10,000**（App. E.8：`Test-N` 上 `GPT4O` 单题成本 `PlanExec` `$1.33` > `ReAct` `$0.70` > `IPFunCall` `$0.33` > `FullCodeRefl` `$0.02`）。

### 4.2 主结果剖析（§4.2, Table 3）

![Table 3 编号红框标注](images/annotated/table3-main-results-boxes.png)

*Table 3（ACL 2024 p.16029 左栏，编号红框标注版；[原表](images/table3-main-results.png)）：6 种方法配多款闭源/开源底座在 `Test-N` 与 `Test-C` 上的 `TGC | SGC` 得分（%）。*

- **`[1]` 榜首 `GPT4O` 仍远未过半，且 SGC 鲁棒性剧烈腰斩**：`GPT4O + ReAct` 取得全场最高 **`48.8%` TGC / `32.1%` SGC（Test-N）**，但到了含未见应用的 `Test-C` 暴跌至 **`30.2%` TGC / `13.0%` SGC**。注意从 `TGC` 到 `SGC` 普遍出现 **30–50%**（甚至更深）的折损，表明即便是榜首模型，也常在同一场景下对某种变体有效、对相邻变体失灵。同底座下 `PlanExec`（`44.6 / 19.7`）与 `FullCodeRefl`（`33.9 / 19.2`）、`IPFunCall`（`32.1 / 18.0`）明显弱于交互细粒度的 `ReAct`。
- **`[2]` 次强 `GPT4Trb` 落后逾 16 个百分点**：`GPT4Trb` 在 `Test-N` 最高为 `PlanExec` `32.7%` TGC（`IPFunCall` 拿最高 `21.4%` SGC），在 `Test-C` 最高 `ReAct` 仅 `17.5%` TGC（`IPFunCall` `9.3%` SGC），与 `GPT4O` 拉开巨大代差。
- **`[3]` 开源与微调工具模型在交互式长程代码任务上几乎失效**：`LLaMA3-70B` 与 `DeepSeek-Coder-33B` 在需多轮交互查档的 `ReAct`/`PlanExec` 上表现极差（`LLaMA3 + ReAct` 在 `Test-C` 仅 `3.4% | 0.0%`，`PlanExec` 仅 `2.4% | 0.7%`），反而在一次性写完整代码再改错的 `FullCodeRefl` 上拿到各自最高分（`LLaMA3` `24.4% | 17.9%` / `7.0% | 4.3%`；`DeepSeek` `13.1% | 8.9%` / `5.8% | 2.9%`）。而针对狭窄格式微调的 **`CodeAct`（Mistral-7B）与 `ToolLLaMA` 全程 `0.0% | 0.0%`**。

### 4.3 难度梯度、Oracle API 消融与错误剖析（§4.3, Fig 4, App. F）

![Figure 4: Hardness indicators vs TGC](images/fig4-hardness-trends.png)

*Figure 4（ACL 2024 p.16029 右上，[原图](images/fig4-hardness-trends.png)）：`Test-C` 任务在手工难度（1–3）、参考代码行数、唯一 API 数与跨应用数上的分布占比（左轴柱状）与 `GPT4O` 四种方法的 TGC 得分趋势（右轴折线）；完整 `Test-N`/`Test-C` × `TGC`/`SGC` 对比见附录 `Figure 9`。*

随任务难度上升，所有方法均呈单调崩塌：`GPT4O + ReAct` 在 `Test-C` 上从 **Difficulty 1 的 `58.3` 跌至 Difficulty 3 的 `21.0`**；当参考实现超过 **`60` 行代码**时，所有方法的 `TGC` 均跌破 **`20`**。

![API Retrieval Pred vs Oracle](images/table-oracle-api.png)

*上表（ACL 2024 p.16029 右下，[原表](images/table-oracle-api.png)）：将各方法的 API Predictor 替换为参考解中真实用到的 **Oracle APIs** 后，`GPT4O` 在 `Test-N` 与 `Test-C` 上的 `TGC` 变化对照。*

为了验证低分是否仅仅因为“457 个 API 里找不到对的接口”，作者做了两项关键检验：
1. **API Predictor 本身召回率已经较高（App. F.1 Table 4）**：`GPT4O` 的 API 预测在 `Test-N` 达 **`87 F1`（P=89, R=86）**，在未见应用 `Test-C` 也达 **`71 F1`（P=74, R=71）**。
2. **Oracle API 消融提升有限（上表）**：即便是把参考解使用的精确 Oracle API 清单直接喂给 `GPT4O`，`ReAct` 在 `Test-N` / `Test-C` 也只从 `48.8 → 54.8`（`+6.0`）和 `30.2 → 35.2`（`+5.0`），`FullCodeRefl` 最高涨 `+7.8 / +9.8` 仍远逊于 `ReAct`（而 `PlanExec` 在 `Test-N` 上甚至倒退 `44.6 → 35.7`）。此外，增加 `FullCodeRefl` 的训练样例数（`3 → 5 → 10`）或按 API 重叠度选最近邻样例只在 `Test-N` 带来最多 `+6.6` TGC（`33.9 → 40.5`），对 **`Test-C` 零提升**（App. F.2 Table 5）；重排样例顺序亦无稳定增益（App. F.3 Table 6）。

作者对 `GPT4O` 失败轨迹的手工诊断总结出四大共性顽疾（§4.3）：
- **不交互直接编造（Does not Interact）**：不去查通讯录或历史邮件，直接凭空猜室友邮箱。
- **API 理解与 Schema 错用（API Understanding & Usage）**：捏造不存在的入参或返回键（如在不返回 `song_id` 的字段里硬取），或选错语义相近的接口（误用 `sent_payment_requests` 替代 `received_payment_requests`）。
- **指令局部遵循遗漏（Instruction Following）**：如“仅批准室友发来的收款请求”却把所有收款请求全部批准。
- **常识错位与长程状态遗忘（Commonsense & State Forgetting）**：如混淆“歌曲加入歌单日期”与“歌曲发行日期”；或在长对话中被旧错误拖累，反复重做已完成步骤直至耗尽 `100` 次 LLM 调用上限。

---

## 局限性与审视

1. **原文明确指出的三大边界（§7 Limitations）**：① **纯 API 模态限制**：仅覆盖后端 REST/Python API 交互，未涵盖仅暴露 GUI/浏览器的任务（不过由于状态评估器与执行过程解耦，未来可在同一数据库与断言上叠加前端 UI）；② **单助手设定**：当前只评测单个 Supervisor 对单个 Assistant 的任务委派，未测试跨用户多智能体邮件/日程协同；③ **偏评测轻训练规模**：因坚持高门槛手工工程构建，`Train` 集仅 `105` 题（`35` 场景），不足以直接支撑大规模微调训练。
2. **开源专模测试口径与历史截断阈值对弱模型的潜在压制（审视，基于 App. E）**：文中为节省成本与抑制干扰，对 `ReAct` 和 `PlanExec` 设定了 **`20,000` 字符**的强硬观测替换/历史裁剪阈值（App. E.2）；同时开源专门模型 `CodeAct`（仅 Mistral-7B 且上限 10 轮）与 `ToolLLaMA` 因缺乏原生 `ApiDocs` 多轮大上下文适应而直接归零，若后续研究者将它们与 `LLaMA3` 等强底座放在更公平的上下文与多轮训练分布上比较，零分结论更多反映早期小微调模型的窄域过拟合而非“开源工具微调路线无解”。
3. **测试集仅 2 个应用被设为“未见”及对比基准生态演进（审视，基于 §3.4 & Table 2）**：`Test-C` 的“未见应用”严格对应 `Amazon` 和 `Gmail` 这两个高频日常应用（其余 7 个应用的文档风格与认证模式均已在 `Train/Dev` 出现过），随着 2024 年后新一代具备工具学习与长上下文能力的模型涌现，真实环境下跨异构 SaaS 接口与非标准错误码的泛化难度还会进一步分化。

---

## BibTeX

```bibtex
@inproceedings{trivedi-etal-2024-appworld,
    title = "{A}pp{W}orld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents",
    author = "Trivedi, Harsh  and
      Khot, Tushar  and
      Hartmann, Mareike  and
      Manku, Ruskin  and
      Dong, Vinty  and
      Li, Edward  and
      Gupta, Shashank  and
      Sabharwal, Ashish  and
      Balasubramanian, Niranjan",
    editor = "Ku, Lun-Wei  and
      Martins, Andre  and
      Srikumar, Vivek",
    booktitle = "Proceedings of the 62nd Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = aug,
    year = "2024",
    address = "Bangkok, Thailand",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.acl-long.850/",
    doi = "10.18653/v1/2024.acl-long.850",
    pages = "16022--16076"
}
```
