# 重点学者与顶级实验室追踪清单（Watchlist）

采用 **「国内 5+1 × 国外 7 家（L1 掌门定方向 + L2 一线高频署名 TL / 集体署名抓论文）× 高校实验室 PI」** 结构化追踪：
- **L1 掌门**（如姚顺雨、吴永辉、梁文锋、Demis Hassabis）**只要本人署名或发旗舰技术报告就必读**，但日常极少在 arXiv 挂名；
- **L2 一线带队 TL & 集体署名锚点**（如 Google `Chen-Yu Lee`/`Ali Behrouz`、腾讯 `Haitao Mi`/`Yonglong Tian`、MSRA `Chong Luo`/`Yuqing Yang`）才是真正能每周稳定搜出新论文的入口；
- **结构化配置与一键扫描脚本**：[scripts/watchlist_anchors.json](./scripts/watchlist_anchors.json) · [scripts/radar_arxiv.py](./scripts/radar_arxiv.py)；小红书社媒同步词表见 [`agent-skills/.../scholars-watchlist.md`](https://github.com/EasonAI-5589/agent-skills/blob/main/H-research-writing/xiaohongshu/references/scholars-watchlist.md)。

### ⚡ 一键雷达命令速查

```sh
python3 scripts/radar_arxiv.py --list-orgs                              # 查看 13 家机构 + 跨机构团队与分组别名（零网络）
python3 scripts/radar_arxiv.py --org google --since 2026-01-01          # 拉取 Google 全年 5 条 L2 线并与本地库对账
python3 scripts/radar_arxiv.py --org domestic --days 30 --uncollected-only   # 扫描国内 5+1 近 30 天未收录新文
python3 scripts/radar_arxiv.py --org teams --days 30 --uncollected-only # 重点团队（混元 / Seed / Terminal-Bench）近 30 天未收录新文
python3 scripts/radar_arxiv.py --org all --days 14 --uncollected-only   # 全池（13 家机构 + 团队）近 14 天新增未收录巡检
```

---

## 0. 核心大厂两层追踪树（L1 掌门 → L2 可检索署名锚点 · 2026-12 核验）

> **核心逻辑**：**学术 PI 决定方法谱系，大厂 L1 掌门决定战略赌注，L2 带队 TL 决定 arXiv 实际产出流**。凡标 `🟡` 的短名存在跨学科重名，脚本已在 [watchlist_anchors.json](./scripts/watchlist_anchors.json) 内置领域与关键词消歧过滤；标 `🔵` 为企业集体署名（0 噪音）。

### 0.1 国内核心 5 家 + 蚂蚁观察（腾讯 / 字节 Seed / 阿里 / Kimi / DeepSeek + 蚂蚁 InclusionAI）

| 机构 | L1 掌门（本人挂名必读） | L2 一线高频署名 TL / 集体署名锚点（arXiv 实际抓论文入口） | 主攻方向与代表作 | 本仓库对应目录 |
|---|---|---|---|---|
| **腾讯 Tencent** | **姚顺雨（Shunyu Yao / Vinces Yao）**<br/>首席 AI 科学家，兼任基础模型 + AI Infra + AI Data 三部（`Shunyu Yao` 🟡需排机器人同名） | • **混元多模态**：**田永龙（`Yonglong Tian`）**（直报姚顺雨，主攻 VLM/全模态：`2610.17080`、`$T^5$`）<br/>• **`Tencent HY LLM Frontier`**：**密海涛（`Haitao Mi`）** & **`Leowei Liang`** 🟢（终端 RSI / LHTB / 环境演化：`Terminal-RSI`、`RiseHarness`、`LHTB 2.0`、`Recursive Self-Rewrite`、`More Memory, Worse Agents`）<br/>• **AGI 多模态 & Memory/TEG**：**冯佳时（`Jiashi Feng`）**、`Xiang Yu`（`Hy-Memory-30B-A3B`）、TEG（`SKILLTIDE`） | Context Learning（`CL-bench`）、长程终端自改进闭环、多模态底座与跨协议记忆写入 | [Foundation-Models](./Foundation-Models/)、[Harness-RSI](./Agent/Harness-RSI/)、[Memory](./Agent/Memory/)、[Evaluation-Benchmark](./Agent/Evaluation-Benchmark/) |
| **字节跳动 ByteDance Seed** | **吴永辉（Yonghui Wu）**<br/>Seed 一号位，统筹 Seed Edge（日常不个人署名，看集体号） | • **旗舰报告**：`Bytedance Seed` 🔵（`Seed2.0`、`Seed1.8`）、`Team Seedance` 🔵（`Seedance 2.0`、`Seedance 1.5 pro`）<br/>• **Agent / RL / Harness / Memory**：**`Ge Zhang`** 🟢（`DeliverBench`、`OSWorld-Science`、`HarnessDev`、`EdgeBench`）、**郭达雅（`Daya Guo`）**、**秦禹嘉（`Yujia Qin`）**、**`Jiecao Chen`**（`Context-Folding`）、**王明轩（`Mingxuan Wang`）**（`MemAgent`）、`Cortex` 组 | 环境学习 Scaling Law、原生音视频世界生成、LLM 自建/演化 Harness、主动上下文折叠与参数记忆巩固 | [Foundation-Models](./Foundation-Models/)、[Harness-RSI](./Agent/Harness-RSI/)、[Memory](./Agent/Memory/)、[Evaluation-Benchmark](./Agent/Evaluation-Benchmark/) |
| **阿里 Alibaba** | **周靖人（Jingren Zhou）**（集团首席科学家）& **刘大一恒（`Dayiheng Liu`）**（Qwen LLM 项目负责人） | • **Qwen 底座与后训练**：**`Dayiheng Liu`** 🟢（`DMTP`、`FlashQLA`）、**`Bowen Yu`**、**`Binyuan Hui`**、`Qwen Team` 🔵<br/>• **通义实验室 Agent / Memory / RL**：**蒋勇（`Yong Jiang` 🟡）** + **`Fei Huang`** + **`Pengjun Xie`**（`Tongyi DeepResearch`、`OmniMemBench`、`HarnessRL`、`FinEvo-Bench`、`DeepPlanning`） | Qwen 基座架构、DeepResearch 合成闭环、训练期 Harness×RL 协同演化 | [Foundation-Models](./Foundation-Models/)、[Harness-RSI](./Agent/Harness-RSI/)、[Evaluation-Benchmark](./Agent/Evaluation-Benchmark/)、[Memory](./Agent/Memory/) |
| **Kimi (Moonshot AI)** | **杨植麟（`Zhilin Yang`）** & 周昕宇 / 吴育昕 | • **集体署名 0 噪音**：`Kimi Team` 🔵（`Kimi K3 2607.24653`、`Kimi K2.5 2602.02276`、`Kimi Linear 2510.26692`、`Attention Residuals 2603.15031`）<br/>• **核心作者锚点**：**苏剑林（`Jianlin Su`）**（`KDA+ 2611.34051`） | 线性混合注意力（KDA/KDA+）、AttnRes 残差重构、Agent Swarm 并行强化学习（PARL） | [Foundation-Models](./Foundation-Models/)、[Harness-RSI](./Agent/Harness-RSI/) |
| **DeepSeek（深度求索）** | **梁文锋（Wenfeng Liang）** | • **集体署名 0 噪音**：`DeepSeek-AI` 🔵（`DeepSeek-V4 2606.19348`、`V4.1-Flash 2609.19969`）<br/>• **核心架构班底**：**`Damai Dai`**、**`Zhenda Xie`**、**`Huazuo Gao`**（mHC / 百万上下文 CSA+HCA / DSec） | 极稀疏 MoE、超长上下文压缩注意力、流形约束超连接（mHC）与沙盒 Infra | [Foundation-Models](./Foundation-Models/)、[Harness-RSI](./Agent/Harness-RSI/) |
| **蚂蚁集团 Ant Group** *(观察)* | **InclusionAI**（通用智能前沿体系） | • **模型与运行时**：`Ling Team` / `InclusionAI`（`Ling` / `Ring`）、**庄晨毅（`Chenyi Zhuang`）**（`AWorld`）<br/>• **RL 基础设施**：**吴翼（`Yi Wu` 🟡需绑 `AReaL`）**（异步 RL `AReaL`、`Code-to-Harness 2609.09468`） | 异步解耦 RL 系统（`AReaL 2.0 / Hermes`）、多智能体环境编排 `AWorld` | [Foundation-Models](./Foundation-Models/)、[Harness-RSI](./Agent/Harness-RSI/) |

---

### 0.2 国外核心 7 家（Google 为首 × arXiv 高产 4 家 + 闭源博客风向标 2 家）

| 机构 | 定位 & L1 掌门 | L2 一线高频署名 TL / 论文检索锚点（按真实出文线拆分） | 核心方向与代表作 | 本仓库对应目录 |
|---|---|---|---|---|
| **1. Google** *(近期优先看)* | **arXiv 最高产**（拆 3 部门 5 条 L2 实战线）<br/>L1：Demis Hassabis / **Koray Kavukcuoglu** / Noam Shazeer / Oriol Vinyals | ① **Google Cloud AI（Harness RSI 第一高产）**：**`Tomas Pfister` & `Chen-Yu Lee` & `Yanfei Chen` & `Rujun Han`**（`Chen-Yu Lee` 🟡排光学同名）→ `ReasoningBank`、`RRSI`、`Harness²`、`Harmony Harness`、`SIM`、`GUARD`、`Object-Oriented Harness`、`VeriHarness`、`EnvHarness`、`SkillOS`、`RubricEM`<br/>② **Google Research（记忆 / TTT / 睡觉巩固）**：**`Vahab Mirrokni` & `Ali Behrouz`** 🟢 → `Titans`、`Nested Learning`、`Language Models Need Sleep`、`Titan-Llama`、`Toaster`<br/>③ **GDM 代码演化线**：**`Matej Balog` & `Bernardino Romera-Paredes` & `Pushmeet Kohli`** → `FunSearch`、`AlphaEvolve`、`Google-ERA`、`ArchAgent v2`<br/>④ **GDM 贝叶斯 & 代码 Harness**：**`Kevin P. Murphy` & `Xinghua Lou` & `Miguel Lázaro-Gredilla`** → `AutoHarness`、`Agentic Forecasting`<br/>⑤ **GDM 推理/验证与 Coding**：**`Denny Zhou` & `Xinyun Chen` & `Adams Wei Yu`** → `Aletheia`、`Mind Evolution`、`SCoRe` 谱系 | Harness 自进化正则/记忆/门控、序列睡眠巩固与神经记忆、源码演化算法、测试时推理与形式验证 | [Harness-RSI](./Agent/Harness-RSI/)、[Memory](./Agent/Memory/)、[Foundation-Models](./Foundation-Models/) |
| **2. Microsoft Research (MSRA / MSR)** | **极简 Harness 与科研代理**<br/>L1：Peter Lee / Lidong Zhou | • **MSRA AgentOpt / 极简 Harness**：**`Chong Luo` & `Yuqing Yang`** 🟢（10/10 极高纯度）→ `Freehand`、`EvalOpt`、`AGL-SKILL`、`Unsupervised Tool Evolution`、`Self-HPO`、`EnvOpt`<br/>• **MSR 自主科研**：**`Jianfeng Gao`**（`Épi` 持久科研记忆代理） | Bitter Lesson 极简 Harness、代码级 Skill/工具自动演化、持久研究树 | [Harness-RSI](./Agent/Harness-RSI/)、[Domain-Agent](./Agent/Domain-Agent/) |
| **3. Meta FAIR** | **元自修改与 RLVR**<br/>L1：Joelle Pineau | • **`Jakob Foerster`** 🟢 → `Hyperagents (DGM-H)`、零样本协同 Coding Agent<br/>• **`Yuandong Tian`** 🟢 → `TreeFlex`（Agent 自主管理搜索树）、`ISO`（RLVR）<br/>• **`Jason Weston`** / **`Bailin Wang`** → 连续记忆与自修正（`ReHarness`） | 元认知自修改、Agentic 搜索/记忆协同、RLVR 算法栈 | [Harness-RSI](./Agent/Harness-RSI/)、[Foundation-Models](./Foundation-Models/) |
| **4. Sakana AI** | **开放式 RSI 先驱**<br/>L1：David Ha / Llion Jones | • **`Robert Tjarko Lange`** / **`Jeff Clune`** / **`David Ha`**（常联手 UBC）→ `ADAS`、`DGM`、`ShinkaEvolve`、`RHI`、`MASS`、`The Agentic Scientist` | 开放式踏脚石演化、低预算自适应递归改写 | [Harness-RSI](./Agent/Harness-RSI/)、[Domain-Agent](./Agent/Domain-Agent/) |
| **5. NVIDIA Research** | **TTT / 推理加速 / 具身**<br/>L1：Bill Dally / Sanja Fidler | • **TTT 与效率基础设施**：**`Yu Sun`** 🟡（`LaCT`、`TTT-E2E`、`TTT-Discover`）、**`Song Han`**、**`Yejin Choi`**、NOOA 上下文组（`2611.34147`）<br/>• **Physical AI / 具身 Harness**：**`Jim Fan (Linxi Fan)`**、**`Marco Pavone`**（`Cosmos`、`ATLAS`） | 大块 Test-Time Training、测试时 RL、自主上下文管理、具身世界模型 | [Memory](./Agent/Memory/)、[Harness-RSI](./Agent/Harness-RSI/)、[Foundation-Models/Infra](./Foundation-Models/Infra/)（含 [Token-Compression](./Foundation-Models/Infra/Token-Compression/)）、[Embodied-AI/VLA-WM](./Embodied-AI/VLA-WM/) |
| **6. OpenAI** | **闭源 · 主追博客与基准**<br/>L1：Jakub Pachocki / Mark Chen | **不靠高管名扫 arXiv**：直接追 [OpenAI Research](https://openai.com/research/) 与 `au:"OpenAI"` 集体号（仅公开发表重点基准：`SWE-Lancer`、`GDPval`、`PaperBench`、`BrowseComp`、`MLE-bench`） | 长程真实经济与科研基准、Research Interns、Codex 系统边界 | [Evaluation-Benchmark](./Agent/Evaluation-Benchmark/)、[Foundation-Models](./Foundation-Models/) |
| **7. Anthropic** | **闭源 · 主追工程博客与标准**<br/>L1：Jared Kaplan / Sam McCandlish | **主要看工程博客与长文**：[Anthropic Engineering](https://www.anthropic.com/engineering) + **`Boris Cherny`**（`Claude Code`）、**`Barry Zhang`**（`Agent Skills`）、**`Addy Osmani`**（`Claude Code` 团队 · Agentic Engineering / Verification / Skill Decay 系列长文，`addyosmani.com` / `@addyosmani`）、**`Felix Rieseberg`**（`Claude` / `Cowork` / `Claude Code Desktop` 工程负责人，`felixrieseberg.com`）；arXiv 仅抓 `au:"Anthropic"` / `Ethan Perez` / `Evan Hubinger` 对齐与可解释性文 | `Claude Code` 极简原生 Harness 范式、`Agent Skills` 开放契约与安全门控、Agentic Verification / Anti-Slop Harness | [Harness-RSI](./Agent/Harness-RSI/)、[Evaluation-Benchmark](./Agent/Evaluation-Benchmark/) |

### 0.3 2026 关键人事异动避坑备忘（截至 2026-12-04）

| 时间 | 人物 | 实际去向 / 职务变化 | 检索与标记避坑 |
|---|---|---|---|
| **2025-08** | 冯佳时（Jiashi Feng） | 离开字节 Seed 视觉基础研究 → 2025 底加盟**腾讯 AGI 研究中心**任多模态负责人 | 2026 新论文不再归入字节 Seed |
| **2026-03** | 林俊旸（Junyang Lin） | 卸任阿里 **Qwen** 技术负责人（周靖人短暂代管后，2026-09 由**刘大一恒**接任 Qwen LLM 负责人） | 追踪当前 Qwen 路线优先看**刘大一恒**与**周靖人** |
| **2026-04** | 郭达雅（Daya Guo） | 离开 DeepSeek（V3/R1 核心作者）→ 加盟**字节跳动 Seed**（Agent / 代码 / RL 方向） | 新一代字节 Seed Agent/RL 工作需重点关注其团队署名 |
| **2026 中** | 胡瀚（Han Hu） | 离开腾讯混元多模态 → 投身**具身智能**创业（`PhoneHarness` `2606.14832` 为混元代表收官作之一）；混元多模态由**田永龙**接棒 | 具身方向可单追其新动态，混元多模态主线看田永龙 |
| **2026-08** | Demis Hassabis / Koray Kavukcuoglu | Hassabis 转任 Alphabet 首席科学家 & GDM 主席 → **Koray Kavukcuoglu** 接管 GDM 日常前沿研发与 Gemini | 追踪 Gemini/GDM 战术风向标看 Kavukcuoglu 与 L2 组 |
| **2026 下半年** | 周畅（Chang Zhou / 花名时光） | 离开字节 Seed 多模态生成线 → 转向 **Physical AI** 方向创业 | 字节 Seed 视觉/世界模型工作需核查作者署名时间点 |
| **2026-10** | 黄文灏（Wenhao Huang） | 离开字节 Seed（原评测 Evals 与规划负责人）→ 离职创业 | 评测路线已随 Seed 2026-08/10 架构重组调整（Evals 注意结合 `Ge Zhang`） |

### 0.4 重点团队（Team · 2026-12-06 新增）

> 机构表按「公司」看，这一节按「团队」看：把和我们方向最近的几个团队单独拎出来，日常用 `python3 scripts/radar_arxiv.py --org teams --days 30 --uncollected-only` 一次扫完。大厂内部的团队直接复用 0.1 节已有的检索线（在 [watchlist_anchors.json](./scripts/watchlist_anchors.json) 的组合别名 `teams` 里写成 `机构/检索线`，如 `tencent/tencent-hy-frontier`），不重复配置；不归属单一公司的跨机构团队单独建条目，记为 `tier: team`。

| 团队 | 归属 | 核心成员（arXiv 检索锚点） | 方向与代表作 | 一手通道 | 本仓库对应目录 |
|---|---|---|---|---|---|
| **混元 HY LLM Frontier** | 腾讯混元（检索线 `tencent/tencent-hy-frontier`） | **密海涛（`Haitao Mi`）**、**`Leowei Liang`** | 长程终端 Agent 的递归自改进与环境演化：[Terminal-RSI](./Agent/Harness-RSI/%5BArxiv%202610.22192%5D%20Terminal-RSI%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-NUS%29%20%E2%9C%85%E2%AD%90/)、`Recursive Self-Rewrite`、`RiseHarness`、`LHTB 2.0`、`More Memory, Worse Agents` | [Tencent-Hunyuan GitHub](https://github.com/Tencent-Hunyuan) | [Harness-RSI](./Agent/Harness-RSI/)、[Evaluation-Benchmark](./Agent/Evaluation-Benchmark/) |
| **Seed Agent / RL** | 字节跳动 Seed（检索线 `bytedance-seed/seed-l2-agent-rl`；集体署名的旗舰报告仍在 `seed-corporate`） | **`Ge Zhang`**、**郭达雅（`Daya Guo`）**、**秦禹嘉（`Yujia Qin`）**、**`Jiecao Chen`**、**王明轩（`Mingxuan Wang`）** | Agent 评测、Harness 自建与演化、上下文折叠与记忆：`DeliverBench`、`OSWorld-Science`、`HarnessDev`、`EdgeBench`、`Context-Folding`、`MemAgent` | [Seed 官网](https://seed.bytedance.com/) | [Evaluation-Benchmark](./Agent/Evaluation-Benchmark/)、[Harness-RSI](./Agent/Harness-RSI/)、[Memory](./Agent/Memory/) |
| **Terminal-Bench / Harbor 团队** | 跨机构：Stanford × Laude Institute（单独条目 `terminal-bench`） | **`Mike A. Merrill`**（Stanford 博士后）、**`Alexander G. Shaw`**（Laude Institute），两人是 Terminal-Bench 共同一作；**`Ryan Marten`**（TB 3.0/4.0 核心作者之一）；**`Ludwig Schmidt`**（Stanford，只抓 Agent 相关）、**`Andy Konwinski`**（Laude Institute 创办人） | 终端 Agent 基准与评测基础设施：**【官方正代】** `TB 1.0`（2025-05，80 题，归并于 TB 2.0 笔记）→ [TB 2.0 + Harbor + Terminus 2](./Agent/Evaluation-Benchmark/%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/)（2025-11，89 题）→ [TB 2.1（Benchmarks-as-Software）](./Agent/Evaluation-Benchmark/%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/)（2026-05，修 28 题）→ [TB 3.0](./Agent/Evaluation-Benchmark/%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/)（2026-07，74 题 7 域，持续基准）→ [TB 4.0 / 4.1](./Agent/Evaluation-Benchmark/%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/)（2026-08/11，66 题+63 CPU-only+8h 校准+RewardKit 防作弊；`v5.0` 筹备中）；**【官方衍生】** [TB Challenges](./Agent/Evaluation-Benchmark/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Challenges%20%28Stanford-Laude%29%20%E2%AD%90/)（2026-06，3 题）、[TB-Science 0.1](./Agent/Domain-Agent/Bio-Science/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Science-0.1%20%28Stanford-Laude%29%20%E2%AD%90/)（2026-08，70 科研题）、[Harbor-Index](./Agent/Evaluation-Benchmark/%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)（2026-09，82 题元基准） | [harbor-framework GitHub](https://github.com/harbor-framework) · [tbench.ai](https://www.tbench.ai/) · [tbench.ai/news](https://www.tbench.ai/news) | [Evaluation-Benchmark](./Agent/Evaluation-Benchmark/)、[Harness-RSI](./Agent/Harness-RSI/) |

### 0.5 次级观察与垂类补充（不占核心扫描配额）

| 机构 / 团队 | 定位 | 关注点 / 代表人物 |
|---|---|---|
| **智谱（Zhipu / Z.AI）** & **MiniMax** | 国内第二梯队前沿基座与长程 Agent | 唐杰 / 闫俊杰；GLM Coding Plan、`AgentIF`、Loop Transformer 与极致稀疏 MoE（含 [GLM-5.4 ✅](./Foundation-Models/LLM/%5BZ.ai%202026%20TR%5D%20GLM-5.4%20%28%E6%99%BA%E8%B0%B1%29%20%E2%9C%85/) / [GLM-5](./Foundation-Models/LLM/%5BArxiv%202602.15763%20TR%5D%20GLM-5%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/) / [MiniMax-M4 ✅](./Foundation-Models/LLM/%5BArxiv%202612.11484%20TR%5D%20MiniMax-M4%20%28MiniMax%29%20%E2%9C%85/) / [MiniMax-M2](./Foundation-Models/LLM/%5BArxiv%202605.26494%20TR%5D%20MiniMax-M2%20%28MiniMax%29%20%E2%AD%90/)） |
| **Scale AI** | 专门评测 Agent / Harness 优化器元能力 | `HarnessOpt-Bench`（`vero`、`2608.06301`） |
| **Together AI** & **Thinking Machines Lab** | 测试时 RL 与开源前沿训练 | `TTT-Discover`、`Danqi Chen` / John Schulman 等 |
| **Physical Intelligence** | 具身 VLA 旗舰风向标 | `π0` / `π0.5` / `π0.6-RECAP` / `π0.6-MEM` / `RTC`（Sergey Levine / Chelsea Finn 等） |

---

## 1. Agent 领域（Harness、自进化、工具安全与评测）

| 学者 / 团队 | 机构与实验室 | 代表方向与生态 | 与本仓库对应目录 |
|---|---|---|---|
| **Graham Neubig** | CMU · **NeuLab** | `OpenHands` 开源 Coding Agent、SWE/真实环境评测与轨迹归因 | [Agent/Harness](./Agent/Harness-RSI/)、[Agent/Evaluation](./Agent/Evaluation-Benchmark/) |
| **Omar Khattab** | MIT · **OASYS Lab** | `DSPy`、`ColBERT`、程序化编译优化 Agent 工作流（`GEPA` 一系） | [Agent/RSI](./Agent/Harness-RSI/) |
| **Dawn Song（宋晓冬）** | UC Berkeley · **BAIR / RDI** | Agent 沙盒防逃逸、Reward Hacking 防护与 Agentic RL 验证 | [Agent/Evaluation](./Agent/Evaluation-Benchmark/)、[Agent/RSI](./Agent/Harness-RSI/) |
| **Joseph Gonzalez** | UC Berkeley · **BAIR / Sky** | 可扩展工具调用 Agent 与函数调用基准 | [Agent/](./Agent/) |

## 2. Infra 领域（算法-系统-硬件协同与推理加速）

| 学者 / 团队 | 机构与实验室 | 代表方向与生态 | 与本仓库对应目录 |
|---|---|---|---|
| **韩松（Song Han，锚点）** | MIT · **HAN Lab** / NVIDIA | `AWQ`、`SVDQuant`、`StreamingLLM`、高效多模态与视觉推理加速 | [Foundation-Models/Infra](./Foundation-Models/Infra/)（含 [Token-Compression](./Foundation-Models/Infra/Token-Compression/)）、[Agent/Harness](./Agent/Harness-RSI/) |
| **Ion Stoica & Matei Zaharia & Joseph Gonzalez** | UC Berkeley · **Sky Computing Lab** *(与 BAIR 打通)* | 推理/Agentic RL 调度、**ADRS（AI 自动优化系统）**、跨硬件算子加速 | [Agent/RSI](./Agent/Harness-RSI/)、[Agent/Evaluation](./Agent/Evaluation-Benchmark/) |
| **Tri Dao** | Princeton · **Dao AI Lab** / Together AI | `FlashAttention`、`Mamba` 状态空间架构与 GPU 低延迟内核 | [Foundation-Models/Infra](./Foundation-Models/Infra/)（含 [Token-Compression](./Foundation-Models/Infra/Token-Compression/)） |
| **Christopher Ré** | Stanford · **Hazy Research** | `ThunderKittens` GPU 内核原语、后自回归新架构 | [Agent/Harness](./Agent/Harness-RSI/) |
| **Tianqi Chen（陈天奇）** | CMU · **Catalyst Group** / NVIDIA | `TVM`、`MLC-LLM`、量化编译与异构后端部署 | [Foundation-Models/Infra](./Foundation-Models/Infra/)（含 [Token-Compression](./Foundation-Models/Infra/Token-Compression/)） |

## 3. Model 领域（World Model、4D 空间智能、具身 VLA 与底层表征）

| 学者 / 团队 | 机构与实验室 | 代表方向与生态 | 与本仓库对应目录 |
|---|---|---|---|
| **Fei-Fei Li（李飞飞）& Jiajun Wu（吴佳俊）** *(含 Guibas / Wetzstein 等)* | Stanford · **SVL** *(& World Labs)* | 空间智能、3D 物理推理、场景生成与具身仿真 | [Foundation-Models/World-Model](./Foundation-Models/World-Model/)（含 [Atlas ✅](./Foundation-Models/World-Model/%5BArxiv%202612.12474%20TR%5D%20Atlas%20%28World%20Labs%29%20%E2%9C%85/)）、[Embodied-AI/VLA-WM](./Embodied-AI/VLA-WM/)、[Embodied-AI/VLA-RTC](./Embodied-AI/VLA-RTC/) |
| **Sergey Levine & Pieter Abbeel** | UC Berkeley · **BAIR / RAIL** *(& Physical Intelligence)* | 具身基础模型、深度强化学习与真机控制 | [Embodied-AI/VLA-WM](./Embodied-AI/VLA-WM/)、[Foundation-Models](./Foundation-Models/) |
| **Angjoo Kanazawa & Alexei Efros & Trevor Darrell** | UC Berkeley · **BAIR** | 4D 动态重建、视觉自监督与 Test-Time Training 源头 | [Embodied-AI/VLA-WM](./Embodied-AI/VLA-WM/)、[Agent/Memory](./Agent/Memory/) |
| **Chelsea Finn & Shuran Song（宋舒然）** | Stanford · **IRIS Lab** *(PI)* / **REALab** | 真机多模态 VLA、`Diffusion Policy` 与操作泛化 | [Embodied-AI/VLA-WM](./Embodied-AI/VLA-WM/)、[Embodied-AI/VLA-RTC](./Embodied-AI/VLA-RTC/) |
| **Yilun Du（杜一伦）** | Harvard · **Embodied Minds Lab / Kempner** | 可组合生成、`UniPi` 视频世界模型与规划决策 | [Embodied-AI/VLA-WM](./Embodied-AI/VLA-WM/) |
| **Kaiming He（何恺明）& Saining Xie（谢赛宁）** | MIT **CSAIL** *(GDM)* & NYU *(**AMI Labs**)* | 基础视觉表征、扩散/自监督架构风向标 | [Embodied-AI/VLA-WM](./Embodied-AI/VLA-WM/) |
| **Qianqian Wang（王倩倩）** *(新锐 PI)* | Harvard · **SEAS / Kempner** *(出自 BAIR)* | 动态 **4D 场景重建**（*Shape of Motion* 一系） | [Embodied-AI/VLA-WM](./Embodied-AI/VLA-WM/) |
| **Paul Pu Liang（梁朴）** *(新锐 PI)* | MIT · **Media Lab / EECS** *(Multisensory Intelligence)* | 多感官与多模态融合理论 | [Foundation-Models/Infra](./Foundation-Models/Infra/)（含 [Token-Compression](./Foundation-Models/Infra/Token-Compression/)） |

## 4. Post-Training / RL 配方补盲

| 学者 / 团队 | 机构与实验室 | 代表方向与生态 | 与本仓库对应目录 |
|---|---|---|---|
| **Aviral Kumar** | CMU | 离线/在线 RL 理论、测试时自我纠错（`SCoRe` 一系） | [Foundation-Models](./Foundation-Models/)、[Agent/Evaluation](./Agent/Evaluation-Benchmark/) |
| **Danqi Chen（陈丹琪）** | Princeton · **Princeton NLP** *(Thinking Machines Lab)* | 长上下文检索、推理数据配比 | [Agent/Memory](./Agent/Memory/) |
