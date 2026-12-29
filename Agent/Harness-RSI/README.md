# Harness & RSI：Agent 运行框架、上下文工程与递归自我改进

本目录系统收录 **Agent 静态/运行时 Harness 与上下文工程** 及 **递归自我改进（RSI）、代码/算法演化、Harness 自进化、权重×Harness 共演化、验证器共演化与 RSI 综述/元审计** 的核心论文与全景文献时间线（2026-12-03 由原 `Skill-Evolution/` 升级重构；2026-12-10 起将 5 篇聚焦 `SKILL.md` / 技能包构造演化本身的工作迁入独立子方向 [Agent/Skills](../Skills/)；2026-12-12 将原 `Agent/Harness/` 与 `Agent/RSI/` 合并为 `Agent/Harness-RSI/`，实现静态框架基线与动态自进化闭环同处对读）。

- **全景文献时间线（247 篇，2023–2026-12-28，含 `⭐` 顶级机构与大厂掌门人精选 54 篇）**：[TIMELINE.md](./TIMELINE.md)（人物清单见 [WATCHLIST.md](../../WATCHLIST.md)）
- **已收录重点卡片（80 篇）**：**静态/运行时 Harness 与上下文工程基线（13 篇）** + **RSI 综述与元审计（7 篇）** + **5 大 RSI 方向及 12-07 / 12-11 / 12-28 增补（60 篇）**（其中 `RADAR`、`InsightPro`、`Letting Models Manage Their Own Context`、`Code2Anything`、`AlphaEvolve`、`Google-ERA`、`ShinkaEvolve`、`ArchAgent v2`、`TTT-Discover`、`AutoHarness`、`JIT-Agent`、`RRSI`、`HSAD`、`Harness²`、`SIM`、`Terminal-RSI`、`HarnessForge`、`BaseRSI`、`Survey-RSI-Experience-Structure` 共 **19 篇**已完成通读与红框图解；`SkillGen ✅` 等纯 Skill 优化条目见 [Agent/Skills](../Skills/)）。

> Zotero 同步状态（2026-12-12）：待本机打开 Zotero 桌面端后，按 [zotero/README.md](../../zotero/README.md) 统一补建 `Agent/Harness-RSI` collection 与条目。

---

## 🧭 RSI 五大方向与领域格局（2026 年底深度调研）

结合 2026-10–11 三篇最新综述（[Two Perspectives](./%5BArxiv%202610.14625%5D%20Survey-RSI-Two-Perspectives%20%28%E5%8C%97%E5%A4%A7%29%20%E2%AD%90/)、[What Improves, Who Drives It](./%5BArxiv%202611.37168%5D%20Survey-RSI-Roadmap%20%E2%AD%90/)、[Trustworthy RSI](./%5BArxiv%202610.35193%5D%20Survey-Trustworthy-RSI%20%28%E4%BA%BA%E5%A4%A7%29/)）与 114 篇元审计（[Auditing the Product, Not the Recursion](./%5BArxiv%202610.27610%5D%20Auditing-Product-Not-Recursion%20%E2%AD%90/)），当前 Agent RSI 的研究脉络按 **「改什么对象 × 是否改“改进器自身”」** 可清晰划为 **5 大方向**：

| 方向 | 演化对象 | 核心问题与前沿共识 | 关键风险 / 空白 |
|---|---|---|---|
| **① 代码 / 算法演化**（AlphaEvolve 谱系） | 外部目标算法、算子与工程代码 | 强在有确定性自动评估器的数学/系统优化，靠级联评估 + MAP-Elites + 岛屿种群规模化 | 依赖可编程硬评估器，难直接搬到无真值开放任务 |
| **② 自指元改进**（Meta-Level RSI） | **改进算法、元技能或优化器自身** | 最字面意义的 RSI：不仅改任务解，还用同一流程改“修改器”本身（`DGM`、`Hyperagents`、`Skill∞`、`SIM`、`RSI-Opt`） | 元审计 `2610.27610` 指出：26 篇宣称“改进器变强”的论文里仅 **4 篇**做了同起点等预算对照 |
| **③ 冻结权重 Harness / Skill 自进化** | 控制流、工具编排、护栏、Prompt/Skill、程序记忆 | 成本最低、落地最快；前沿已从单模型离线搜转向无判分器在线演化（`Harness²`）、按题现写（`JIT-Agent`/`HyperHarness`）、多模型共享（`MaD-RSI`）与信念驱动（`MESH`） | 极易过拟合单模型/训练集；在内容型/认知型难题上存在明显天花板（`2610.11655`） |
| **④ Harness × 权重协同演化** | 外层 Harness + 内层模型权重（SFT / RL / 权重编辑） | 2026 Q4 最大主浪潮：解决「脑-身错配」（`CoEvo-RSI`），交替做 Harness 与 RL（`Self-HPO`/`Evo²`/`HarnessRL`）或免反传写入权重（`BaseRSI`） | 算力与归因成本高；必须做「空改动/安慰剂 LoRA」对照以防把预处理/算力涨分误归因于协同 |
| **⑤ 验证器共演化 & 祛魅/防退化门控** | 评分细则、验证器程序、回归测试与统计规则 | 防止“静默失败被吸收进持久记忆”：引入对比集分辨力（`UCoE`）、正负契约回归测试（`Self-Regression-Test`）、六项正则化（`RRSI`）、防重测假阳性（`LBR`） | 无真值开放域下验证器防漂移与多技能组合保持率（`When Skills Fail to Compose`）仍是硬骨头 |

*(物理世界具身 RSI 综述见 `arXiv:2610.38266` / `2610.18842`，具身 VLA 与世界模型卡片见 [Embodied-AI/VLA-WM](../../Embodied-AI/VLA-WM/)；编码 Agent 在真机 / 仿真中自我改进的具身 RSI（ENPIRE、RAX、PyRUA-REAL、SHAPER、EMHO、SEEK、EmbodiedEvo、RoboRSI、Grounded RSI）与判据暴露审计见 [Embodied-AI/Embodied-Agent](../../Embodied-AI/Embodied-Agent/) C 节。)*

---

## ⭐ 核心可借鉴算法与评估器速查（解决什么问题 × 怎么做 × 怎么用）

| 可借算法 / 机制 | 来源论文 | 解决什么问题 | 核心做法 | 对我们的直接用法 |
| --- | --- | --- | --- | --- |
| **1. 三级级联评估（Cascade Evaluation）** | [AlphaEvolve](./%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) (`2506.13131`) | 每次变异全量重测烧不起 | **L0 语法/单测（<1s）→ L1 小样本快筛 → L2 全量精评**，低分候选提前淘汰 | 省 ~80% 算力与 Token；L0 查非法操作/泄漏，过门槛再跑全量 |
| **2. MAP-Elites + 岛屿种群 + 新颖度过滤** | [FunSearch](./%5BNature%202024%5D%20FunSearch%20%28DeepMind%29%20%E2%AD%90/) / [AlphaEvolve](./%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) / [ShinkaEvolve](./%5BICLR%202026%5D%20ShinkaEvolve%20%28Sakana%20AI%29%20%E2%9C%85%E2%AD%90/) / [Google-ERA](./%5BNature%202026%5D%20Google-ERA%20%28DeepMind-Harvard-MIT%29%20%E2%9C%85%E2%AD%90/) / [ArchAgent v2](./%5BArxiv%202608.09874%5D%20ArchAgent-v2%20%28DeepMind-Berkeley%29%20%E2%9C%85%E2%AD%90/) | 只留全局第 1 名导致早熟收敛与同质化 | 按「效果 × 复杂度/成本」分格留赛道冠军 + 分岛交叉迁移 + 新颖度拒绝采样 + Bandit 选模型 + `Flat UCB` 两两重组 / 存储感知级联分治 | 防单线塌缩；并行养「低成本稳健型」与「高上限激进型」多岛 |
| **3. 失败轨迹诊断反思 + 帕累托采样** | [GEPA](./%5BICLR%202026%20Oral%5D%20GEPA%20%28Berkeley-Stanford-MIT%29%20%E2%AD%90/) (`2507.19457`) | 只喂标量总分信息太稀薄 | 把具体翻车轨迹与明细证据喂给反思器定向改写，按逐题帕累托前沿留种 | 样本效率远超纯标量 RL，最贴合 Skill/Prompt 与工作流迭代 |
| **4. 六项防过拟合正则化（RRSI）** | [RRSI](./%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/) (`2609.24972`) | 自进化越改越肿、测试集反退化 | $L_0$ 退火限改动、历史失败负账本、噪声地板 $\delta$、Token 自证、泄漏预审、定期剪枝 | 做自进化与基准实验的底线纪律，严防背训练集 |
| **5. 脑-身协同与双角色共训** | [Self-HPO](./%5BArxiv%202610.22791%5D%20Self-HPO%20%28Microsoft%29%20%E2%AD%90/) / [CoEvo-RSI](./%5BArxiv%202610.25078%5D%20CoEvo-RSI%20%28NUS%29/) / [Evo²](./%5BArxiv%202610.13025%5D%20Evo2%20%28UIUC-Google%29%20%E2%AD%90/) | 冻结权重 Harness 触顶；单改一侧产生脑-身错配 | H-step（自提 Harness）与 P-step（RL/SFT 训权重）交替，或同步检索/合并历史 checkpoint | 先按 `2610.11655` 拆清流程错 vs 内容错，再决定先改 Harness 还是协同训权重 |
| **6. 主张索引审计 + 验证器门控** | [Auditing-Product-Not-Recursion](./%5BArxiv%202610.27610%5D%20Auditing-Product-Not-Recursion%20%E2%AD%90/) / [UCoE](./%5BArxiv%202610.17609%5D%20UCoE/) | 虚假 RSI 宣称与验证器腐化 | 宣称“改进器变强”必做同起点等预算对比 + 多轮重跑；开放任务用对比集最弱项分辨力门控验证器 | 写论文前自检防审稿人狙击，跑无真值闭环防脏经验污染 |
| **7. 单题最大值测试时 RL（TTT-Discover）** | [TTT-Discover](./%5BArxiv%202601.16175%5D%20TTT-Discover%20%28Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/) (`2601.16175`) | 标准期望奖励 RL 追平均分、抓不到超人极值解；冻结权重搜索不改模型分布 | KL 约束熵目标 $J_\beta(\theta)$ 放大尖峰采样 + 谱系防重算 `max`-`PUCT` 状态复用 + 单题 `LoRA` 在线更新 | 把“搜程序”与“改权重”合二为一：用开源权重在单一高价值难题上继续冲击 SOTA 新解 |

---

## 重点论文收录（80 篇）

### 0a. 运行时框架、上下文工程与验证缓存（13 篇）

> 这组工作讨论运行时结构、执行检查以及采样阶段的工具结果复用。使用训练方法的论文重点看其运行时机制及评测假设。

| 论文 | 发表 / ID | 机构 | 核心关注 | 状态 |
| --- | --- | --- | --- | --- |
| ⭐ [Context-Folding (FoldAgent)](./%5BArxiv%202510.11967%5D%20Context-Folding%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2510.11967 (2025-10) | **ByteDance Seed** 等 | **主动分支折叠上下文 + FoldGRPO**：允许 Agent 程序化派生子轨迹并在完成后 `fold` 折叠过程步骤、仅留结果摘要；在活跃上下文 **缩小 10×** 下打平或超越 ReAct 基线，显著胜静态滚动摘要 | 基础收录 |
| ⭐ [PhoneHarness](./%5BArxiv%202606.14832%5D%20PhoneHarness%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2606.14832 (2026-06) | **Tencent Hunyuan** | **移动端混合动作执行框架与基准**：统一路由 GUI 点击、设备 CLI 与宿主机结构化工具动作（确定性路由 + 有界 GUI 委派 + 可审计轨迹），并按可观测副作用验真，标注集达 `75.0%`（`+12.9 pp`） | 基础收录 |
| [RADAR](./%5BArxiv%202609.32528%5D%20RADAR%20%E2%9C%85/) | arXiv 2609.32528 (2026-09) | Independent / Purdue | **可审计数据分析运行时**：审计 `DS-STAR` 580 条零分运行发现 **405 例（69.8%）** 为“代码跑通却交出看似合理错数”的静默错误；以保真证据探索 + 8 类类型化算子 + 运行时冲突校验/有界修复，在 1,054 题上将静默错误降至 `289` 例（`-28.6%`）、未交付降至 `24` 例（`-71.4%`） | 已通读（含红框图解） |
| [InsightPro](./%5BArxiv%202611.40962%5D%20InsightPro%20%28%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) | arXiv 2611.40962 (2026-11) | Navers Lab, Einsia.AI / Tsinghua | **科研文献上下文浓缩与构想工作流**：离线将 256,227 篇十年 AI 论文压缩为 856 域的 `insights`（53,301）与 `problems`（51,858）（单域 ~116k tokens，约 137× 压缩，1M 窗口容 ~8 域）；38 域×5 模型领先 9 基线，历史重建机制命中率近翻倍 | 已通读（含红框图解） |
| [Demystifying Autoresearch Harness](./%5BArxiv%202611.28244%5D%20Demystifying-Autoresearch-Harness%20%28%E6%B8%AF%E7%A7%91%E5%A4%A7-NTU-NVIDIA%29/) | arXiv 2611.28244 (2026-11) | HKUST / UTokyo / NTU / NVIDIA | **科研 Harness 组件受控解剖**：量化上下文与技能管理组件的独立作用，证明独立实验记录 + Context Folding 胜过摘要，选择性删旧技能（Skill Deletion）胜过合并 | 基础收录 |
| ⭐ [Letting Models Manage Their Own Context](./%5BArxiv%202611.34147%20TR%5D%20Letting%20Models%20Manage%20Their%20Own%20Context%20%28NVIDIA%29%20%E2%9C%85%E2%AD%90/) | arXiv 2611.34147 (2026-11) | NVIDIA | **自主上下文压缩实证**：在 NOOA 框架内对照「框架固定规则 vs 模型自己调 `collapse` API」在 `8K–512K` 预算下的表现；`GPT-6.1 Sol` 在 32K 预算从 `21% → 56%`，`Claude Opus 5.5` 几乎不用 API 在紧预算反降，后缀 KV 复用每次请求再省 `4–15%` prefill | 已通读（含红框图解） |
| ⭐ [Freehand](./%5BArxiv%202612.02442%5D%20Freehand%20%28Microsoft%29%20%E2%AD%90/) | arXiv 2612.02442 (2026-12) | **Microsoft Research Asia** × XJTU / ZJU / Fudan | **Bitter Lesson 极简 Harness**：仅提供 Shell + 自管理记忆 + 用量计量器（Meter），其余决策全交模型；5 域 × 3 前沿家族 11 设置全胜各自官方 CLI（`+5.1` 分、成本 `-49%`、提速 17–62%），而在弱模型上原生预设反胜 | 基础收录 |
| [OpenHands-SDK](./%5BMLSys%202026%5D%20OpenHands-SDK%20%28OpenHands-CMU%29/) | MLSys 2026 (`2511.03690`) | OpenHands / **CMU** | **事件溯源生产级代理运行时**：不可变 Event Stream + 无状态 `step()` + `AgentDelegateAction` 隔离派生 + 非破坏性 `Condenser` 遮蔽事件（`OpenHands/software-agent-sdk`） | 基础收录 |
| [Isolation-First-Class](./%5BEMNLP%202026%20Findings%5D%20Isolation-First-Class%20%28%E6%B8%AF%E7%A7%91%E5%A4%A7-NYU%29/) | Findings of EMNLP 2026 (`2607.12406`) | **HKUST** / **NYU** / SWUPL / MODEIO.AI | **五边界安全隔离原则综述**：建立 User-Agent / Agent-Tool / Agent-Execution / Agent-Agent / System-Env 隔离分类学与防跨域污染防御原语 | 基础收录 |
| [TVCache](./%5BICML%202026%5D%20TVCache%20%28Cornell%29/) | [ICML 2026](https://proceedings.mlr.press/v306/kumar26d.html) | Cornell | 以有状态的调用历史为键，在并行采样中共用工具和测试结果 | 基础收录 |
| [SPROUT](./%5BArxiv%202610.14405%5D%20SPROUT%20%28%E4%B8%8A%E6%B5%B7%E4%BA%A4%E5%A4%A7-Amazon-%E5%8D%97%E5%A4%A7%29/) | [arXiv 预印本](https://arxiv.org/abs/2610.14405v1) | 上海交大-Amazon-南大 | 比较调用历史、工作区哈希与轻量状态表示对断点重用的影响 | 基础收录 |
| [Sherlock](./%5BArxiv%202511.00330%5D%20Sherlock%20%28UT%20Austin-Microsoft%29/) | [arXiv 预印本](https://arxiv.org/abs/2511.00330v1) | UT Austin-Microsoft | 选择检查位置，让后续工作与验证重叠执行，并在失败时回滚 | 基础收录 |
| [Stochastic-Tool-Caches](./%5BArxiv%202609.26866%5D%20Stochastic-Tool-Caches/) | [arXiv 预印本](https://arxiv.org/abs/2609.26866v1) | 独立研究者 | 分析共用随机工具输出对组内相关性和策略更新的影响 | 基础收录 |

### 0b. 综述与元审计（7 篇）

| 论文 | 发表 / ID | 机构 / 作者 | 核心框架与关键发现 | 状态 |
| --- | --- | --- | --- | --- |
| [Code2Anything: Agent Harness and World Model Co-Evolution](./%5BArxiv%202612.32888%5D%20Code2Anything%20%28%E5%8C%97%E5%A4%A7-%E4%B8%AD%E7%A7%91%E9%99%A2%29%20%E2%9C%85/) | arXiv 2612.32888（IJCV manuscript） | **PKU** / UCAS-Terminus AI Lab | 可执行世界模型 × Agent Harness 协同演化综述（193 引文 / 93+131 标注 / 62 基准）：预测-执行对齐归因、异步兼容回放门控（Eq. 6）与 $2\times 2$ 交互归因矩阵 $I_{WH}$ + 五维研发/部署分账（Eq. 7） | 已通读（含红框图解） |
| ⭐ [Survey: Two Perspectives on RSI](./%5BArxiv%202610.14625%5D%20Survey-RSI-Two-Perspectives%20%28%E5%8C%97%E5%A4%A7%29%20%E2%AD%90/) | arXiv 2610.14625 | PrismShadow / PKU 等 | 4 组 9 维统一 RSI 设计空间 + 深度学习/演化计算机制映射（附 `awesome-rsi`） | 基础收录 |
| ⭐ [Survey: What Improves, Who Drives It](./%5BArxiv%202611.37168%5D%20Survey-RSI-Roadmap%20%E2%AD%90/) | arXiv 2611.37168 | Jilin University 等 | 「What Improves × Who Drives Improve」双轴分类 + 7 阶段可靠 RSI 路线图 | 基础收录 |
| [Survey: Trustworthy RSI](./%5BArxiv%202610.35193%5D%20Survey-Trustworthy-RSI%20%28%E4%BA%BA%E5%A4%A7%29/) | arXiv 2610.35193 | Renmin University (RUC) / UCAS | 可信 RSI 四大主题 × 三视角 × S1–S4+RI 分阶段风险、退化与可控性框架 | 基础收录 |
| [Survey: When, Where, and How Experience Becomes Structure](./%5BOpenReview%202026%5D%20Survey-RSI-Experience-Structure%20%28%E4%B8%AD%E7%A7%91%E9%99%A2%E8%87%AA%E5%8A%A8%E5%8C%96%E6%89%80-%E7%BE%8E%E5%9B%A2%29%20%E2%9C%85/) | OpenReview 2026（X8epsNeCZk） | 中科院自动化所 / 美团 等 | 冻结权重下 Prompt/Memory/Skill/Harness 四组件 × Collect→…→Consolidate 七阶段生命周期；区分触发修改的反馈与支持保留的证据 | 已通读（含红框图解） |
| ⭐ [Auditing the Product, Not the Recursion](./%5BArxiv%202610.27610%5D%20Auditing-Product-Not-Recursion%20%E2%AD%90/) | arXiv 2610.27610 | Stevens Tech / UMass Boston | **114 篇全文编码元审计**：90 篇自称 RSI 仅 22% 重跑 ≥2 轮，26 篇宣称改进器变强仅 **4 篇**同起点等预算对比 | 基础收录 |
| [The Last AI Built by Humans](./%5BArxiv%202609.11873%5D%20The-Last-AI-Built-by-Humans/) | arXiv 2609.11873 | 清华大学 / 上海 AI Lab 等 | HCI 指标 + **L1–L5 五级 RSI 路线图**（执行改进 → 选择策略 → 获取经验 → 适应环境 → 改进改进机制）与 B0 基线 | 基础收录 |

### 1. 代码 / 算法演化（AlphaEvolve 谱系，5 篇）

| 论文 | 发表 / ID | 机构 / 作者 | 演化对象 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- | --- |
| ⭐ [FunSearch](./%5BNature%202024%5D%20FunSearch%20%28DeepMind%29%20%E2%AD%90/) | Nature 2024 | **Google DeepMind** | 单个函数程序 | LLM 变异 + 沙盒自动评估器 + 岛屿种群，奠基“搜程序而非搜答案” | 基础收录 |
| ⭐ [AlphaEvolve](./%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) | arXiv 2506.13131 | **Google DeepMind** | 完整工程源码文件 | 大小模型混编 + diff 变异 + MAP-Elites 演化库 + 级联评估 | 已通读（含红框图解） |
| ⭐ [Google-ERA](./%5BNature%202026%5D%20Google-ERA%20%28DeepMind-Harvard-MIT%29%20%E2%9C%85%E2%AD%90/) | Nature 2026 (`2509.06503`) | **Google DeepMind** / **Harvard** / **MIT** 等 | 科学模拟与实证软件源码 | `Flat UCB (PUCT)` 树搜索 + 动态局部排序 `RankScore` + 四来源想法库（文献蒸馏+两两重组），横扫 6 大科学域 | 已通读（含红框图解） |
| ⭐ [ShinkaEvolve](./%5BICLR%202026%5D%20ShinkaEvolve%20%28Sakana%20AI%29%20%E2%9C%85%E2%AD%90/) | ICLR 2026 (`2509.19349`) | **Sakana AI** | 完整程序与算法 | 新颖度拒绝采样 + 归档池选择 + 岛屿交叉 + UCB1 Bandit 选模型（150 次圆堆叠与 2.7B MoE LBL） | 已通读（含红框图解） |
| ⭐ [ArchAgent v2](./%5BArxiv%202608.09874%5D%20ArchAgent-v2%20%28DeepMind-Berkeley%29%20%E2%9C%85%E2%AD%90/) | arXiv 2608.09874 | **Google** / **UC Berkeley** / **Google DeepMind** | 硬件微架构 C++ 预取器源码 | 五阶段单核→双核→多核级联分治 + 存储预算感知提示与硬约束校验 + 跨分支摘要注入，DPC4 综合 `1.0382` | 已通读（含红框图解） |

### 2. 自指元改进（Meta-Level RSI，4 篇）

| 论文 | 发表 / ID | 机构 / 作者 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- |
| ⭐ [DGM](./%5BArxiv%202505.22954%5D%20DGM%20%28Sakana%20AI%29%20%E2%AD%90/) | arXiv 2505.22954 | **Sakana AI** / UBC | 开放式踏脚石归档 + Agent 改写自身源码，代码级 RSI 代表作 | 基础收录 |
| ⭐ [Hyperagents](./%5BArxiv%202603.19461%5D%20Hyperagents%20%28Meta%29%20%E2%AD%90/) | arXiv 2603.19461 | Meta / UBC | 任务 Agent 与元修改器合一为可编辑程序，实现跨领域元认知自修改 | 基础收录 |
| [RSI-Opt](./%5BArxiv%202610.32026%5D%20RSI-Opt/) | arXiv 2610.32026 | Purdue 等 | 面向模型训练的 RSI 优化器 Agent，演化 Prompt/手册/代码库/决策节拍，PDE 误差降 `2.7×–8.8×` | 基础收录 |
| ⭐ [SIM](./%5BArxiv%202611.18856%5D%20SIM%20%28Google%20Cloud-DeepMind%29%20%E2%9C%85%E2%AD%90/) | arXiv 2611.18856 | **Google Cloud AI** / **Google DeepMind** | 面向优化器的按根因结构化自改进记忆，跨数据与跨模型续跑全胜 | 已通读（含红框图解） |

> 注：纯 `Meta-Skill` 递归优化论文 [Skill^∞](../Skills/%5BArxiv%202610.35434%5D%20Skill-Infinity%20%28NUS%29/) 已迁入 [Agent/Skills](../Skills/)。

### 3. 冻结权重 Harness 自改进（25 篇；Skill 专项迁入 [Agent/Skills](../Skills/)）

| 论文 | 发表 / ID | 机构 / 作者 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- |
| ⭐ [GEPA](./%5BICLR%202026%20Oral%5D%20GEPA%20%28Berkeley-Stanford-MIT%29%20%E2%AD%90/) | ICLR 2026 Oral (`2507.19457`) | **UC Berkeley** / **Stanford** / **MIT** | 读完整执行轨迹做自然语言反思变异 + 逐题帕累托采样，几百次 rollout 胜过数万次 GRPO | 基础收录 |
| ⭐ [ReasoningBank](./%5BICLR%202026%5D%20ReasoningBank%20%28Google%20Cloud%29%20%E2%AD%90/) | ICLR 2026 (`2509.25140`) | **Google Cloud AI Research** | 测试题流自评成败并提炼通用策略记忆，固定检索框架对照四种经验载体 | 基础收录 |
| ⭐ [AutoHarness](./%5BArxiv%202603.03329%5D%20AutoHarness%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) | arXiv 2603.03329 | **Google DeepMind** | 汤普森采样树搜索合成代码护栏/纯代码策略，145 题自测 100% 合法，Flash 反超 Pro | 已通读（含红框图解） |
| ⭐ [Meta-Harness](./%5BArxiv%202603.28052%5D%20Meta-Harness%20%28Stanford%29%20%E2%AD%90/) | arXiv 2603.28052 | **Stanford** / KRAFTON | 保留全量历史源码与原始轨迹，由编码 Agent 自主翻日志端到端改写 Harness | 基础收录 |
| [AHE (NexAU-AHE)](./%5BArxiv%202604.25850%5D%20AHE%20%28%E5%A4%8D%E6%97%A6-%E5%8C%97%E5%A4%A7%29/) | arXiv 2604.25850 | Fudan / PKU / 奇绩智峰 | 组件文件化 + 分层轨迹语料 + 可证伪预测决策三层可观测闭环，TB2 `69.7%→77.0%` 且跨家族迁移 | 基础收录 |
| [Self-Harness](./%5BArxiv%202606.09498%5D%20Self-Harness%20%28%E4%B8%8A%E6%B5%B7AI%20Lab%29/) | arXiv 2606.09498 | Shanghai AI Lab | 同模型聚类失败证据包、逐处局部改写 + 零退步回归门禁 | 基础收录 |
| [HarnessX](./%5BArxiv%202606.14249%5D%20HarnessX/) | arXiv 2606.14249 | Darwin Agent Team | 原语替换代数 + AEGIS 符号/RL 对偶演化，五基准均增 `+14.5%`（`RRSI` 先驱基线） | 基础收录 |
| [TTHE](./%5BArxiv%202607.08124%5D%20TTHE%20%28%E4%B8%AD%E7%A7%91%E5%A4%A7%29/) | arXiv 2607.08124 | HKBU / USTC / HKGAI / TCL | 无标签测试批测试时 Harness 种群演化与代理筛选，6 基准胜固定 ReAct | 基础收录 |
| ⭐ [RHI](./%5BArxiv%202607.15524%5D%20RHI%20%28Sakana%20AI-Berkeley%29%20%E2%AD%90/) | arXiv 2607.15524 | **Sakana AI** / **UC Berkeley** | 成对历史反馈递归改 Harness，低推理设置反超满推理并省 60% 成本 | 基础收录 |
| [JIT-Agent](./%5BArxiv%202608.25593%5D%20JIT-Agent%20%28NUS-NTU%29%20%E2%9C%85/) | arXiv 2608.25593 | NUS / EverMind AI / NTU | 训练 27B 生成器按题现写四模块 Harness（写 → 修 → Evo-GDPO），执行模型冻结 | 已通读（含红框图解） |
| [RSIAgent](./%5BArxiv%202609.15364%5D%20RSIAgent%20%28UCSD%29/) | arXiv 2609.15364 | UCSD 等 | 免训练 Curriculum-Actor-Verifier + broad-then-deep 自主探索因果记忆，Kimi-K3/GLM-5.3 反超 GPT-6 | 基础收录 |
| ⭐ [RRSI](./%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/) | arXiv 2609.24972 | **Google Cloud AI** / **Stanford** | 提案 3 项 + 筛选 4 项正则化治过拟合与膨胀，三域八基准 OOD 全正迁移且降 `36.3%` Token | 已通读（含红框图解） |
| [HSAD](./%5BArxiv%202610.13000%20TR%5D%20HSAD%20%E2%9C%85/) | arXiv 2610.13000 | Samaya AI | 多臂探索 + 见真值教师写指导蒸馏给 8B 顾问实时注入冻结执行器，FrontierFinance `52.9%→56.6%` | 已通读（含红框图解） |
| ⭐ [Harness²](./%5BArxiv%202610.14224%5D%20Harness2%20%28Google%20Cloud%29%20%E2%9C%85%E2%AD%90/) | arXiv 2610.14224 | Northwestern / **Google Cloud AI** | 无判分器逐题双轨提议（INV/DOM）+ 行为对比合成 + 经验库，三基准四配置全线涨分 | 已通读（含红框图解） |
| ⭐ [Harmony Harness](./%5BArxiv%202610.15150%5D%20Harmony-Harness%20%28Google%20Cloud-DeepMind%29%20%E2%AD%90/) | arXiv 2610.15150 | **Google Cloud AI** / **Google DeepMind** | 多目标帕累托分解 + 通用机制与环境适配因子化组合演化 | 基础收录 |
| ⭐ [RiseHarness](./%5BArxiv%202610.27435%5D%20RiseHarness%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2610.27435 | **Tencent HY LLM Frontier** 等 | 专抓同配置时成时败临界题做成功参照诊断，并结合内部监控追踪与跨开源框架借实现演化 | 基础收录 |
| [MaD-RSI](./%5BArxiv%202610.28201%5D%20MaD-RSI%20%28%E6%B8%85%E5%8D%8E-%E4%B8%AD%E7%A7%91%E9%99%A2%29/) | arXiv 2610.28201 | BIT / 清华 / CAS 等 | Model-as-Data：将多异构 LLM 的差异化失败轨迹作为训练证据优化跨模型共享 Harness | 基础收录 |
| ⭐ [GUARD](./%5BArxiv%202611.23476%5D%20GUARD%20%28Google%20Cloud%29%20%E2%AD%90/) | arXiv 2611.23476 | **Google Cloud AI Research** | 执行前自检项 + 方向性 Regret + Soft-HURT 门控防持续进化回归与膨胀 | 基础收录 |
| [HyperHarness](./%5BArxiv%202611.29062%5D%20HyperHarness%20%28Microsoft%29/) | arXiv 2611.29062 | Notre Dame / UCSB / **Microsoft** | 共享历史→Harness 生成器单遍按对象合成个性化代码 Harness（省 90% Token） | 基础收录 |
| [Failure Broadens, Success Sharpens](./%5BArxiv%202611.33612%5D%20Failure-Broadens-Success-Sharpens%20%28UW-Microsoft%29/) | arXiv 2611.33612 | UW / **Microsoft** | 双极性程序记忆：失败记忆拓宽探索，成功记忆锐化执行 + 周期容量整合 | 基础收录 |
| [TransHarness](./%5BArxiv%202611.33757%5D%20TransHarness%20%28%E5%8D%8E%E7%A7%91%29/) | arXiv 2611.33757 | HUST / China Unicom 等 | 同题成败对比演化「触发条件-诊断指导」策略 + 跨任务回放防过拟合 | 基础收录 |
| [MASH](./%5BArxiv%202611.38998%5D%20MASH%20%28NUS-%E4%B8%AD%E7%A7%91%E5%A4%A7-CMU%29/) | arXiv 2611.38998 | NUS / USTC / **CMU** / PolyU | 沿 Node/Edge/Graph 三层做信息缺口根因去重诊断与渐进筛查 | 基础收录 |
| [MESH](./%5BArxiv%202612.00733%5D%20MESH/) | arXiv 2612.00733 | GWU | 显式全局假设信念（Beliefs）与候选解双层共演化，MLGym & MLE-bench 19 题拿 17 项第一 | 基础收录 |
| [ASSAY](./%5BArxiv%202612.17171%5D%20ASSAY%20%28UChicago-MIT-Stanford%29/) | arXiv 2612.17171 | UChicago / **MIT** / **Stanford** | 前缀树定位成败分叉状态 + 离线触发筛查 + 激活点配对 ON/OFF 反事实续写 + 留出序贯准入，4 基准 × 2 模型 8/8 全胜（均超最强基线 `+5.6` 分） | 基础收录 |
| [NovaHarness](./%5BArxiv%202612.07186%5D%20NovaHarness/) | arXiv 2612.07186 | NashNova Research | 7 环金融证据链高低分对比诊断 + 随机开关池混测（8 变更省时 `62.2%`）；三金融基准均超 Self-Harness（`+13.4%`）与 Finance Agent v2 | 基础收录 |

> 注：纯 Skill 演化论文 [AGL-SKILL ⭐](../Skills/%5BArxiv%202611.31794%5D%20AGL-SKILL%20%28Microsoft%29%20%E2%AD%90/) 与 [SKILLTIDE ⭐](../Skills/%5BArxiv%202612.04441%5D%20SKILLTIDE%20%28%E6%AD%A6%E5%A4%A7-%E8%85%BE%E8%AE%AF%29%20%E2%AD%90/)（以及 `SkillOpt ✅`、`SkillForge` 等）已集中收录在 [Agent/Skills](../Skills/)。

### 4. Harness × 模型权重协同演化（16 篇）

| 论文 | 发表 / ID | 机构 / 作者 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- |
| ⭐ [TTT-Discover](./%5BArxiv%202601.16175%5D%20TTT-Discover%20%28Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/) | arXiv 2601.16175 | **Stanford** / Together AI / **UC Berkeley** 等 | 单题测试时 RL：KL 约束熵目标 $J_\beta(\theta)$ 专冲最大值 + `max`-`PUCT` 复用高分代码状态 + 在线 LoRA 更新，开源权重反超 AlphaEvolve | 已通读（含红框图解） |
| [HarnessForge](./%5BEMNLP%202026%5D%20HarnessForge%20%28%E5%8C%97%E8%88%AA-NUS-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) | **EMNLP 2026 SAC Highlight** (`2606.01779`) | 北航 / BAAI / NUS / 清华 | 五阶段半轮交替共同进化（Fault 归因 → Phase II Harness 进化 / Phase III 优化器无关策略 SFT+RL 微调）解决 Compatibility Gap；4 基准 20 指标均胜最强基线 `+3.56%`（RestBench `+12.0%`），异轮交叉配对直降 5.3–6.1 pp | 已通读（含红框图解） |
| ⭐ [Environment Evolution](./%5BArxiv%202609.04128%5D%20Environment-Evolution%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2609.04128 | **Tencent Hunyuan Team** | 从多轮目标推导三维难度 + 多智能体 Harness 离策略进化高难环境供给长程 RL，TB 2.1 提 `+14.4~+18.0 pp` | 基础收录 |
| ⭐ [Recursive Self-Rewrite](./%5BArxiv%202610.02826%5D%20Recursive-Self-Rewrite%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2610.02826 | **Tencent HY LLM Frontier** 等 | 特化 Harness 搜出难题解经 Planner–Critic 提炼 Runbook 并在通用 Harness 重走蒸馏 11K 轨，TB2 `57.0%→74.2%` | 基础收录 |
| ⭐ [Harness Evolution Hits a Ceiling](./%5BArxiv%202610.11655%5D%20Harness-Evolution-Ceiling%20%28Berkeley%29%20%E2%AD%90/) | arXiv 2610.11655 | **UC Berkeley** 等 | 按首触发信号拆分 Process（Harness 修）vs Content（LoRA 修），确立何时从改 Harness 切入训权重 | 基础收录 |
| ⭐ [MASS](./%5BArxiv%202610.12176%5D%20MASS%20%28Berkeley-Sakana%20AI%29%20%E2%AD%90/) | arXiv 2610.12176 | **UC Berkeley** / **Sakana AI** | 多智能体工作流演化与高分轨迹 SFT 交替自举（27B 内化协作） | 基础收录 |
| ⭐ [Evo²](./%5BArxiv%202610.13025%5D%20Evo2%20%28UIUC-Google%29%20%E2%AD%90/) | arXiv 2610.13025 | UIUC / **Google** 等 | 单策略双角色（Proposer+Reflector）+ EvoTIDE 交错 GRPO 权重-Harness 共演化，Polyglot `82.1%` | 基础收录 |
| ⭐ [Terminal-RSI](./%5BArxiv%202610.22192%5D%20Terminal-RSI%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-NUS%29%20%E2%9C%85%E2%AD%90/) | arXiv 2610.22192 | **Tencent HY LLM Frontier** × NUS | 五阶段交替 RSR 自重写与评论家传承 RPR（`FDR → SPR` + 4 步冻结校准 + `TB-GAE`），TB 2.1 `86.52%`、Hard `79.00%`、LHTB `0.37`（附开源配置与口径核验） | 已通读（含红框图解） |
| ⭐ [Self-HPO](./%5BArxiv%202610.22791%5D%20Self-HPO%20%28Microsoft%29%20%E2%AD%90/) | arXiv 2610.22791 | **Microsoft Research** / UVA | H-step（策略自提 Harness）与 P-step（RL 训权重）交替，联合增益超两者之和（`57.8%→64.8%`） | 基础收录 |
| [CoEvo-RSI](./%5BArxiv%202610.25078%5D%20CoEvo-RSI%20%28NUS%29/) | arXiv 2610.25078 | NUS / A*STAR 等 | 双向历史继承（Harness 演进 + checkpoint 挑选/合并 + SFT）治脑-身错配，9B 反超 DeepSeek-V4-Pro | 基础收录 |
| ⭐ [HarnessRL](./%5BArxiv%202610.26426%5D%20HarnessRL%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) | arXiv 2610.26426 | Alibaba Tongyi ConvAI | 训练期 Harness（任务采样/rollout 指引/Rubric）随 RL 策略共演化，提 `2.8–3.1` 分且近乎腰斩步数 | 基础收录 |
| ⭐ [Terminal-Universe](./%5BArxiv%202609.04148%5D%20Terminal-Universe%20%28%E9%98%BF%E9%87%8CQwen-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | arXiv 2609.04148 | **Alibaba Qwen** / **Tsinghua** | 从静态终端轨迹精确回放文件操作复原改前工作区并补全依赖，大规模批量重建可执行可重查环境 | 基础收录 |
| ⭐ [VHD-Play](./%5BArxiv%202609.27321%5D%20VHD-Play%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) | arXiv 2609.27321 | **Alibaba Qwen** | 逆转生成流：先精确求解数学动态机制再渲染为有状态黑盒工具集，单环境几美分且天生自带 100% 确定性奖励 | 基础收录 |
| ⭐ [MetaExp](./%5BArxiv%202610.21492%5D%20MetaExp%20%28%E9%98%BF%E9%87%8CQwen-%E4%B8%AD%E7%A7%91%E9%99%A2%29%20%E2%AD%90/) | arXiv 2610.21492 | **Alibaba Qwen** / CAS | `Shared-Tool` / `Shared-Workflow` 跨任务可验证家族隔离训练，将非参数化经验归纳迁移能力内化进模型 | 基础收录 |
| [BaseRSI](./%5BArxiv%202611.24578%5D%20BaseRSI%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-NUS%29%20%E2%9C%85/) | arXiv 2611.24578 | CUHK-Shenzhen / NUS 等 | 外层进化 Harness、内层免反传写进 VLM 权重（注：实测约 2/3 增益来自提高看图分辨率） | 已通读（含红框图解） |
| [AgentCR](./%5BArxiv%202612.11277%5D%20AgentCR%20%28%E5%B0%8F%E7%BA%A2%E4%B9%A6-%E4%BA%BA%E5%A4%A7%29/) | arXiv 2612.11277 | 小红书 / 人大 | 反思记忆留存 + 先验保持最小改动标签 LoRA SFT 内化，把激进重排收敛为选择性干预（工业 `R@1` `25.38%→32.89%` 胜 `SASRec` `29.39%`，误伤 `484→160`） | 基础收录 |

### 5. 验证器共演化 & RSI 祛魅 / 组合门控（6 篇）

| 论文 | 发表 / ID | 机构 / 作者 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- |
| [Rethinking Harness Evolution](./%5BArxiv%202607.12227%5D%20Rethinking-Harness-Evolution%20%28UW-AI2%29/) | arXiv 2607.12227 | UW / AI2 等 | 等预算简单搜索基线 + 严格三切分测试，检验新题真实净收益 | 基础收录 |
| [UCoE](./%5BArxiv%202610.17609%5D%20UCoE/) | arXiv 2610.17609 | PSU / OSU 等 | 免训练演化可执行验证器程序 + Harness 状态，用最弱对比族分辨力（driving capacity）门控 | 基础收录 |
| ⭐ [More Memory, Worse Agents](./%5BArxiv%202610.27406%5D%20More-Memory-Worse-Agents%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2610.27406 | Indiana U. × **Tencent HY** | 揭示持久化规则/摘要引爆 Error Reproduction 环；提出只存原始轨迹、提示按需合成用后即焚的 Anti-Persistence | 基础收录 |
| [Which Failure Does an Intervention Repair?](./%5BArxiv%202611.29290%5D%20Which-Failure-Intervention-Repairs/) | arXiv 2611.29290 | USC 等 | 90 万条轨迹控制变量审计：揭示干预非加性、自进化 Skill 天花板与 20 题模型路由 | 基础收录 |
| [Self-Regression-Test](./%5BArxiv%202611.36802%5D%20Self-Regression-Test%20%28%E4%B8%9C%E5%8D%97-%E5%A4%8D%E6%97%A6%29/) | arXiv 2611.36802 | SEU / Fudan / CityUHK 等 | 为每个 Skill 配持久正负向行为契约回归套件，大幅抑制改写退化 | 基础收录 |
| [Where Self-Evolving Memory Loses Gains](./%5BArxiv%202611.39847%5D%20Where-Self-Evolving-Memory-Loses-Gains%20%28%E4%B8%AD%E7%A7%91%E9%99%A2%29/) | arXiv 2611.39847 | CASIA / UCAS / 中关村学院 | 拆解演化环平台化三失效（重测噪声、共享组件串扰、修复不累积） | 基础收录 |

---

## 推荐阅读顺序

0. **静态 Harness 与上下文基线**：`Freehand` → `Demystifying Autoresearch Harness` → `Letting Models Manage Their Own Context` → `Context-Folding` → `RADAR`。
1. **先立 RSI 全景与评测底线**：`Two Perspectives (2610.14625)` → `What Improves, Who Drives It (2611.37168)` → `Auditing the Product, Not the Recursion (2610.27610)` → `Rethinking Harness Evolution`。
2. **代码演化与自指元改进**：`FunSearch` → `AlphaEvolve` → `Google-ERA` → `ShinkaEvolve` → `ArchAgent v2` → `DGM` → `Hyperagents` → [Skill^∞](../Skills/%5BArxiv%202610.35434%5D%20Skill-Infinity%20%28NUS%29/) → `SIM`。
3. **冻结权重 Harness 自改进**：`GEPA` → `Meta-Harness` → `RRSI` → `Harness²` → `MaD-RSI` → `RSIAgent` → `MESH`（Skill 线见 [Agent/Skills](../Skills/)）。
4. **Harness × 权重协同演化与测试时 RL**：`TTT-Discover` → `Harness Evolution Hits a Ceiling` → `Self-HPO` → `CoEvo-RSI` → `Evo²` → `HarnessRL` → `HarnessForge` → `BaseRSI`。
5. **验证器与组合防退化**：`UCoE` → `GUARD` → `Self-Regression-Test` → [When Skills Fail to Compose](../Skills/%5BArxiv%202611.34398%5D%20When-Skills-Fail-to-Compose/)。

## 跨子方向关联

- 与 [Evaluation-Benchmark](../Evaluation-Benchmark/) 强相关：`AgenticRL-Bench` 对比 `Terminus-2` 与 `mini-swe-agent` 在开放式 RL 任务上的单步效率剪刀差（`743s` vs `223s`）；`Harbor-Index` 定量拆分模型与 Harness 方差占比（`0.451` vs `0.087`，`5.2×`）并揭示开源权重模型在统一 `Terminus-2` 下反而打败高定价 `Claude Code`。
- 与 [Skills](../Skills/) 强相关：[Subagents vs Agent Skills](../Skills/%5BNeurIPS%202026%5D%20Subagents-vs-Agent-Skills%20%28Microsoft-Cornell%29%20%E2%9C%85/) 定量对比了同套技能放在主上下文还是独立子代理窗口执行时的峰值上下文、总 Token 与层级导航崩溃机制，并与 [MetaSkill](../Skills/%5BNeurIPS%202026%5D%20MetaSkill%20%28TokenRhythm-%E8%A5%BF%E7%94%B5%29/) 的运行时形式化 DAG 形成互补。

### 新增基础收录（2026-12-07）

| 论文 | 发表 / ID | 机构 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- |
| [ClawLoop](./%5BArxiv%202610.14118%5D%20ClawLoop/) | arXiv 2610.14118 | 美团等 | 无外部教师的 Harness-Native 训练闭环（任务合成 → SFT/RL → 诊断回流） | 基础收录 |
| [FrogNano](./%5BArxiv%202609.07925%5D%20FrogNano%20%28Microsoft%29/) | arXiv 2609.07925 | **Microsoft Research** | 用当前策略 rollout 动态校准合成任务难度 + DPPO RL 训 4B Coding Agent | 基础收录 |
| [Harness-Delta Attribution](./%5BArxiv%202610.22466%5D%20Harness-Delta-Attribution%20%28Amazon-NYU%29/) | arXiv 2610.22466 | **Amazon** / NYU | 拆解 Harness 演化涨点：过拟合（平均 54%）、test-time scaling 与真实泛化 | 基础收录 |
| [Dream-RSI](./%5BArxiv%202609.14858%5D%20Dream-RSI/) | arXiv 2609.14858 | UMD 等 | 利用历史搜索经验持续改进探索策略 | 基础收录 |
