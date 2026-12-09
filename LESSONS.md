# 读论文学到的做法（待回流到 agent-skills）

读完一篇论文后，把它教会我们的**做法**记在这里，攒够了再用 `update-skill` 给 `EasonAI-5589/agent-skills` 开 PR。规则见 [AGENTS.md](AGENTS.md) 的「经验回流」。

只记做法，不记论文结论。一条经验要能回答「下次读、写或画的时候，具体哪一步会因此不一样」。

## 归到哪个技能

| 类别 | 记什么 | 回流到 |
|---|---|---|
| 读法 | 怎么读得更快更准：先看哪、怎么核对数字、哪类说法要追到附录 | `paper-reading` |
| 写法 | 这篇论文的写法值得学的地方：摘要和引言怎么搭、贡献怎么立、实验怎么排、怎么回应质疑 | `research-paper-writing`（段落和章节）、`ml-paper-writing`（句子和用词）、`paper-pipeline`（整篇骨架） |
| 画图 | 画法层面的规律。具体哪张图好记在 [FIGURES.md](FIGURES.md) | `figure-skills` |
| 表格 | 表格的排法、强调方式、数字组织 | `table-skills` |
| 审稿 | 读的时候发现的硬伤类型，可以变成投稿前检查项 | `ccf-a-skill` |

## 账本

状态三种：`待回流`、PR 链接（已提 PR）、`不回流`（写明原因）。

| 日期 | 论文 | 类别 | 做法（一句话）| 证据（节 / 图 / 表 / 页）| 目标技能 | 状态 |
|---|---|---|---|---|---|---|
| 2026-12-02 | Letting Models Manage Their Own Context (2611.34147) | 写法 | 评测长程 Agent 上下文策略时，用固定预算扫频（8K→512K）模拟任务压力，再按「调用率→单次压缩倍数与重开率→高压第一反应→有无时机提示的首次压缩时机」四层拆解行为差异，把总分分化归因清楚 | Sec 3–6, Fig 3–8 (p.3–8) | `research-paper-writing` | 待回流 |
| 2026-12-02 | Letting Models Manage Their Own Context (2611.34147) | 画图 | 论证「加速/省算力且不掉点」时，用左右并排双面板（左反向水平柱图给算力降幅、右 0 线点图给 reward delta，均带误差棒并用同色深浅区分策略）替代分图或堆表格 | Sec 7, Fig 13 (p.12) | `figure-skills` | 待回流 |
| 2026-12-02 | Letting Models Manage Their Own Context (2611.34147) | 读法 | 遇到「精度无显著变化」这类结论，把图里每个 delta 和它的 ± 逐条对一遍，并按实验臂分开看；同时查清对照组和实验组除了主变量还差了哪些附带条件 | Sec 3, Sec 7, Fig 13 (p.3, p.12) | `paper-reading` | [PR #124](https://github.com/EasonAI-5589/agent-skills/pull/124) |
| 2026-12-02 | AlphaEvolve (2506.13131) | 读法 | 读系统白皮书的消融曲线图时，必须在原图核对纵轴正负号和阴影误差带重叠，并逐项核对正文卖点与消融清单的差集（哪些宣传组件其实没做消融或未在等算力预算下对比），避免把整套系统的收益归因到未验证模块 | Sec 2.3–2.4, Sec 4, Fig 8 (p.7–8, p.18) | `paper-reading` | [PR #124](https://github.com/EasonAI-5589/agent-skills/pull/124) |
| 2026-12-02 | AlphaEvolve (2506.13131) | 画图 | 画 Agent 或编排系统架构图时，用同一套模块色将上方组件框直接映射到下方 5–8 行主循环伪代码的对应调用，一张图同时表达静态分工与动态控制流 | Sec 2, Fig 2 (p.4) | `figure-skills` | 待回流 |
| 2026-12-02 | MemEvolve (2512.18746, ICML 2026) | 读法 | 读「自动演化/架构搜索」论文时，必查三处账单：① 附录中演化集与最终测试集是否重叠（如 GAIA L1）；② 推理成本对比表是否漏算外层搜索总开销与延迟增幅；③ 论文代码库宣称实现的基线数与实验对比表实际评测基线数的差集 | Sec 5.3, Table 1, Table 3, App. B.1 (p.5, p.9, p.19) | `paper-reading` | [PR #124](https://github.com/EasonAI-5589/agent-skills/pull/124) |
| 2026-12-02 | MemEvolve (2512.18746, ICML 2026) | 审稿 | 若主文宣称统一实现了 $N$ 套基线但主对比表只放了较弱的子集（如 12 套仅比 7 套、缺当年带管理模块的新基线），或效率表只报推理单次费用不报外层搜索盈亏平衡点，应在投稿前补齐对齐实验或显式披露边界 | Table 1 vs Table 3, Sec 5.1/5.3 (p.5, p.8–9) | `ccf-a-skill` | 待回流 |
| 2026-12-02 | BaseRSI (2611.24578) | 读法 | 论文说「写进权重、不带外挂、省 token」时，先去附录配置表找它同时改了哪些预处理和推理设置（patch、像素下限、图像 token），按部件拆总增益，再看基线有没有给同样的设置、「省」是跟谁比的 | Table 4 (p.17), Table 2 / Fig 4h (p.7), App. D (p.18) | `paper-reading` | [PR #124](https://github.com/EasonAI-5589/agent-skills/pull/124) |
| 2026-12-02 | BaseRSI (2611.24578) | 审稿 | 方法用自定义内部指标解释或选超参时，拿附录全部消融行算它和最终分数的秩相关，分布内外分开算；再看部署设定是不是相邻设定里的最高点，最高点和邻居的差是否和空改动的波动一个量级 | Tables 20–24 (p.23–25), Table 21 (p.24) | `ccf-a-skill` | 待回流 |
| 2026-12-02 | BaseRSI (2611.24578) | 表格 | 消融表按方法小节分组，每组只换一个选择，首部放底座和单部件，尾部单列一组「同容量空改动」，读者能直接看出是不是随便改点什么都会涨 | Table 2 (p.7) | `table-skills` | 待回流 |
| 2026-12-02 | JIT-Agent (2608.25593) | 读法 | 论文放出训练数据时，把训练题的编号、工作区路径和实体（路线、日期、商品名）拿去和评测集同编号的题配对，再用错位编号算一个基线命中率；只查原文重合会漏掉「同场景改写题」 | HF `jit-meta-harness` 对 DeepPlanning 测试集；Sec 4.1 Stage I (p.5) | `paper-reading` | [PR #124](https://github.com/EasonAI-5589/agent-skills/pull/124) |
| 2026-12-02 | JIT-Agent (2608.25593) | 审稿 | 同一个「方法 + 模型 + 基准」在多处出现时，把配对的基线值也逐处对齐（方法值相同而基线差 10 分就是口径问题）；比例类指标再用样本数反推能不能取到这个数 | Table 2 (p.8) 对 Fig 4 (p.9)：DeepSearchQA 76.2 / 66.1；OfficeBench 50 题出现 63.4 | `ccf-a-skill` | 待回流 |
| 2026-12-02 | JIT-Agent (2608.25593) | 审稿 | 主张「训练出来的生成器 / 元模型有用」时，检查三个最低对照是否齐全：未训练底座来生成、参考库里最好的固定一项、候选数取 1；代码里已有现成入口却没跑的，要求补 | Sec 5 (p.7–10) 全文无消融；官方 `run_seed_harness` 与 `--meta-model` 入口 | `ccf-a-skill` | 待回流 |
| 2026-12-02 | FinEvo-Bench (2608.06144) | 读法 | 读自进化基准论文时，必查附录反馈回路的实际输入：若强裁判读共享 `RUBRIC.md` 生成逐条扣分诊断再喂回反思，需将「按共享细则蒸馏强教师纠错」与「无监督自进化」区分开；同时用 `Score − ΔScore` 反算正文漏列的 state-reset 裸分基线 | Sec 4.1–4.2, Table 3, App. B–C (p.5–7, p.20–23) | `paper-reading` | 待回流 |
| 2026-12-02 | FinEvo-Bench (2608.06144) | 写法 | 设计纵向自进化基准的诊断实验时，固定加入「场景隔离 vs 全局交错（Isolated − Mixed）」与「单载体 vs 无约束双载体（Skill-only vs Memory+Skills）」两项对照，能直接把跨场景合规正迁移与检索竞争/载体碎片化拆开定量 | Sec 4.3, Table 5–6 (p.7–9) | `research-paper-writing` | 待回流 |
| 2026-12-03 | InsightPro (2611.40962) | 读法 | 读「外部知识库压缩 + 构想/生成 Agent」论文时，必查三处附录口径：① 源语料实际全文占比（防止把仅摘要抽取的体积比当无损全文压缩比）；② 候选池规模与超时预算是否与基线对称；③ 首页 Teaser 图与主表是否只挑单裁判高分、以及示意图里的域数/指标是否与正文一致 | p.1 Teaser, Fig 4, Table 1–2, App. B.3 & C.1–C.5 (p.29–32) | `paper-reading` | 待回流 |
| 2026-12-03 | InsightPro (2611.40962) | 写法 | 用 LLM-as-Judge 评测开放式方案/提案时，增加「核心机制锁定不变的极简 Card vs 扩写细节的 Blueprint」配对消融，可直接定量剥离裁判打分中「想法原创价值（Contribution/Importance）」与「论述详略度（Soundness/Quality）」的混杂 | Sec 4.5, Table 3 (p.13–14) | `research-paper-writing` | 待回流 |
| 2026-12-03 | RADAR / Skill-Uptake-Audit (2609.32528 / 2612.01715) | 读法 | 读「Agent 成功率 / 技能增益」论文时，同步核对两道隐性口径：① 区分「报错未交付」与「正常交出错误结果（Silent Error）」，核查主方法究竟压低了执行变换错误还是范围选择错误；② 在给出外部技能的实验里，实查轨迹是否真正检查并阅读了 `SKILL.md`、以及 `F→P` 与 `P→F` 的配对转移净值，而非只看总体通过率均值 | RADAR Fig 1A/3/4; Skill-Uptake-Audit Fig 1/2/3 | `paper-reading` | 待回流 |
| 2026-12-03 | ReplayRCA / Skill-Uptake-Audit (2610.41025 / 2612.01715) | 写法 | 设计「指导/技能/失败修复干预」实验时，固定设两项控制组：① 同位置/同起点「无干预原样重放（Paired Placebo）」以扣减执行器随机自愈率（ReplayRCA 中随机重放裸修回达 27.7%）；② 将环境挂载、空泛提示与显式阅读拆臂对照，才能把检索发现与指导生效拆开定量 | ReplayRCA Table 1/2; Skill-Uptake-Audit Table/Fig 1 | `research-paper-writing` | 待回流 |
| 2026-12-03 | SkillsBench-Audit / Leaderboard-Harness-Audit (2611.33943 / 2612.00693) | 读法 | 读「基准增益 / 榜单对比 / 门控选择」论文时，同步做三项穿透核验：① 交叉比对题干与评分脚本，排查仅写在技能或提示里、却被测试强断言的隐式规则；② 核对结论背后是否凑齐同时间窗且同版本号的 2×2 方阵，还是混用跨版本历史跑分；③ 若以观测基线 $r_0$ 兼作门控特征与回退分数，须查是否用严格留出试次打分，防同源目标泄露制造虚幻提升 | SkillsBench-Audit Fig 1–2, Table II–VI; Leaderboard-Harness-Audit Fig 1, Table 1 & 5 | `paper-reading` | 待回流 |
| 2026-12-03 | AutoHarness (2603.03329) | 读法 | 精读 PDF 绝不能只依赖纯文本抽取：凡图注含 per-game 明细必查 `page.get_image_info()` 排查位图嵌入表并视觉读图；同时交叉核对「合成组件自测口径 vs 端到端实局口径」及「全集统计 vs 核心子集统计」 | Sec 4.1–4.2, Table 1 (p.8–10), App. Fig 6–7 (p.11) | `paper-reading` | 待回流 |
| 2026-12-03 | RRSI (2609.24972) | 写法 | 汇报带随机搜索/演化循环的系统时，将「任务级抽样不确定性」（按任务而非 trial 做 10,000 次配对 Bootstrap 95% CI）与「随机搜索轨迹不确定性」（同基线独立重跑第二遍全演化）拆开验证，并用「最终产物对比表」并排拆解基线隐性过拟合机制 | App. E.2 Table 6–7 (p.24–25), App. F Table 9 (p.27) | `research-paper-writing` | 待回流 |
| 2026-12-03 | Harness² (2610.14224) | 读法 | 精读 Harness 自进化论文时必通读附录完整系统 Prompt 并交叉核对预算图与算力图坐标轴，核查正文归因于「通用框架改进」的收益是否夹带首轮探测到的工作区事实硬编码，以及对照曲线是否只按超参 $k$ 对齐而漏齐总 token/单价 | Fig 5–6 (p.9–10), App. H Prompts 1–6 (p.30–37) | `paper-reading` | 待回流 |
| 2026-12-03 | SIM (2611.18856) | 写法 | 设计「记忆辅助持续自进化」实验须做两类解耦：① 补 `Target-Only Memory` 与 `Read-Only Source Memory` 对照以拆开源记忆跨阶段迁移与目标期结构化记账收益；② 以独立优化运行（非单产物多 rollout）为统计单元做配对 $t$ 检验与符号秩检验 | Sec 4.4 Table 3 (p.8), Fig 6 (p.20), App. C.4 (p.20) | `research-paper-writing` | 待回流 |
| 2026-12-03 | AgenTracer-v2 (NeurIPS 2026) | 读法 | 读「小模型挂诊断工具击败被动大模型」论文时，先定位摘要最大涨幅对应的具体单列并核对同列最强基线差值（如 `TRAIL-GAIA` 对 `GPT-5.2` `+21.83 pp` 但对 `Gemini-3-Pro` 仅 `+0.89 pp`），再核查附录「同工具 + 同步数上限（Matched Harness）」受控表，确认基线挂上同套工具后是涨是跌 | Sec 4.2 Table 1, App. D.6 Table 10 (p.7, p.23) | `paper-reading` | 待回流 |
| 2026-12-03 | AgenTracer-v2 (NeurIPS 2026) | 写法 | 主张专训工具调用 Agent 优于通用前沿模型时，在附录固定增设「同工具接口 + 同决策步数上限（Matched-Harness Control）」配对实验；展示未经 RL 训练的大模型直接挂工具反而掉点，能直接证伪“收益仅来自工具特权”的审稿质疑 | App. D.6 Table 10 (p.22–23) | `research-paper-writing` | 待回流 |
| 2026-12-03 | NatureBench (2606.24530) | 读法 | 读「面向论文 SOTA 的开放优化型 Agent 基准」时，同步核查三处协议对称性：① `/evaluate` 是否允许在隐藏测试集上无上限查分（结合单题百次级提交与 `SR − CR` 裁判拦截差值排查测试集多重比较过拟合）；② 对比给了原论文的 `Reproduce Mode` 与盲解 `Base Mode` 是否倒挂，剥离统一算力截断与单指标切片效应；③ 核对增量版本（如 v2 补模型）在主表、机理归因与附录成本表的样本数是否一致 | Sec 3.2/3.4, Table 4–5, Fig 4/9b, App. B–D (p.9–16, p.30–35) | `paper-reading` | 待回流 |
| 2026-12-03 | NatureBench (2606.24530) | 写法 | 构建剥离源方法的科研发现基准时，增设 `Base Mode`（仅任务包）与 `Reproduce Mode`（任务包 + 原论文全文）配对校准探针，把低分精确归因到「任务包缺陷（修或删） / 算力上限（留） / 模型能力（留）」，并用双模型复现交集的零附近中位差距定量验证 SOTA 锚点无偏 | Sec 3.2, Fig 4, App. B (p.9–10, p.30–31) | `research-paper-writing` | 待回流 |
| 2026-12-03 | TTT-Discover (2601.16175) | 读法 | 读“模型自主发现新算法”的 Test-Time RL / 演化论文时，必通读附录原始 Prompt 全文并核对基线对称性：排查 Prompt 是否预先注入前人 SOTA 核心求解线索或硬门槛密码，区分“零先验发明”与“围绕人类浓缩启发式的高强度工程复合调优”，并查明对比基线是否因窗口上限未适配而大量截断 | Sec 4.1–4.4, App. F (p.51, p.53, p.71–72) | `paper-reading` | 待回流 |
| 2026-12-03 | Google-ERA (Nature 2026 / 2509.06503) | 读法 | 读“LLM + 树搜索跨多科学领域刷榜”论文时，必核四处隐性口径：① 是否拿“逐数据集独立重搜”对标“全集共享单模型的零样本/微调基线”（Per-dataset vs Unified）；② 视觉/工程提分是否主要源自高阶预训练骨干 + 多倍 TTA；③ 回测是否使用事后定稿数据（vintage leakage）而非实时流；④ 小子集验证选优向全规模迁移时的 OOM/排序反转 | Methods, Table 1, Ext. Fig. 1, Tables S12/S14 | `paper-reading` | 待回流 |
| 2026-12-03 | ShinkaEvolve (2509.19349, ICLR 2026) | 读法 | 读多任务程序演化论文时，必逐任务核对附录超参表与发现代码清单：① 查方法章节宣传的核心机制（如 Bandit、新颖度过滤、岛间迁移）在各主任务上是否真同时开启；② 查校验松弛度（如 $10^{-6}$ 松弛 vs 精确约束）切换前后的评估次数与 API 费用变化；③ 用附录实码反算正文公式常数与拐点是否一致 | Sec 4.2/5, Tables 1–3 & 5, Fig 5/11/13, Listing 6 (p.6–10, p.20–27, p.52) | `paper-reading` | 待回流 |
| 2026-12-03 | ArchAgent v2 (2608.09874) | 读法 | 读“演化搜索击败人工 SOTA”的系统工程论文时，除 Best 爬升线外，必核对全量评估的通过/淘汰比、Median/Average/Min 趋势线（区分“平均提案变强”与“高方差广种薄收 + 跨岛杂交”），并检查短代理训练配置与未优化子类（如多核 Graph）之间的退化代价 | Sec IV.B Fig. 8/10, Sec V.A–C Fig. 11–13 (p.7–9) | `paper-reading` | 待回流 |
| 2026-12-03 | Biomni (Science 2026 / bioRxiv 2025.05.30.656746) | 读法 | 读「领域动作库 + 通用代码规划 Agent」系统论文时，必交叉核验四处细节：① 对比正文“自主规划”叙事与附录原始 User Prompt 是否夹带分步阈值食谱（如 `Supp. Notes E`）及 Agent 输出日志是否直接读取既定目录的预计算中间产物；② 用代码实测图面波形/直方图核查异常极值是否源于未清洗物理伪影（如皮肤贴片摘戴 `~20°C` 骤降导致 `+15.56°C` 升温）；③ 对齐摘要/正文/Methods/附表四处的文献规模、题数与工具统计口径；④ 将 `Supp. Notes` 文字复述与对应图面标值逐格核对 | Sec 2 & 4, Fig 2b, Fig 3c–h, Fig 4a, Supp. Notes B/E, Supp. Fig 1 | `paper-reading` | 待回流 |
| 2026-12-04 | NL2Repo-Bench (ICML 2026 / 2512.12730) | 读法 | 读「从零构建完整软件仓库」长程 Coding 基准时，必直读公开仓的任务输入样例（如 `start.md`）与后处理评测脚本（如 `post_processor.py`）：核查是否已预给目录树、依赖版本与 AST 抽取全量签名，以及测前是否直接删掉 Agent 生成的 `setup.py`/`pyproject.toml` 并靠预装镜像跑 `pytest`；同时核查高星实名开源库在评测期是否仍开启 `browser`/`fetch` 联网检索 | Sec 3–4, App. B, `test_files/*/start.md`, `openhands/post_processor.py` | `paper-reading` | 待回流 |
| 2026-12-04 | NL2Repo-Bench (ICML 2026 / 2512.12730) | 读法 | 读实证诊断表与消融图时，按行复算所有派生比率列（如 `Turns/Score`）以抓出跨行误除或旧跑分残留（如 `DeepSeek-V3.2` 误除以 `V3.1` 分数），同步核对跨图表同指标总计与散点标签（如 `Figure 6` 两代模型标签互换、`Table 8` 合计行误差），并排查上下文窗口归因图是否漏绘了主表里同属长窗口的对照模型 | Sec 4.3, Tables 3 & 8, Figs 3/6/8 (ICML p.7–8, p.17–19) | `paper-reading` | 待回流 |

| 2026-12-05 | Terminal-RSI (2610.22192) | 读法 | 读宣称多组件联合创新的长程 Agent RL 论文时，必交叉核验附录免责声明、官方 Model Card 与开源配置 YAML，排查头条组件是否仅做数学定义而实训退化为单位常数或未开启（如 `TB-GAE` `gamma=lambda=1.0` / RPR-2 未启），并用名义题数反推小数位核验宣称 `Mean@3` 与实际重复次数/分母是否一致 | Sec 2.3/3.3, Table 2, App. C/E (p.5–9, p.20), GitHub `harbor_rpr1_fdr.yaml` & HF Card | `paper-reading` | 待回流 |
| 2026-12-05 | Terminal-RSI (2610.22192) | 审稿 | 迭代自举 RL 论文若在最终小样本基准上直接择步留存（如 step 18 vs step 20 回撤）且将全部组件消融留作未来对照，须增设独立验证集固化早停并补齐等算力单组件对照，同时排查定性案例是否出现「只过输出模糊测试却用脚本代理绕过原生架构约束」的验证器覆盖漏洞 | Sec 3.3/3.5/5, Fig 6 & 16, Table 5 (p.8–13, p.22, p.26) | `ccf-a-skill` | 待回流 || 2026-12-05 | Survey-RSI-Experience-Structure (OpenReview X8epsNeCZk) | 读法 | 只挂 OpenReview Archive 的论文，命令行 / `opencli openreview` 会被 `ChallengeRequiredError` 403 拦截：在已过挑战的 Chrome 标签页里用 `fetch('/pdf/<hash>.pdf')` 取 PDF（`api2.openreview.net/notes?id=` 同页 fetch 也能拿全作者），先 `list_connected_browsers` 确认下载会落到哪台机器（本次落在 MBP 的 `~/Downloads`，需 `scp` 回本机）；无 MinerU 时用 PyMuPDF 按 `Figure/Table N:` 标题块 + 绘图矩形自动裁图，过滤页眉线（y>70）后再拼接缩略图一次性目检 | §1–§11 全部图表（p.2–31） | `paper-reading` | 待回流 |
| 2026-12-05 | Survey-RSI-Experience-Structure (OpenReview X8epsNeCZk) | 审稿 | 写或审自改进 / RSI 论文时，按「Evaluate（评已有执行找证据）≠ Verify（测候选改动）」和「被后续任务复用 ≠ 改进过程变强」两条拆主张：每条递归改进宣称必须配「后续更新有/无保留经验」与「同起点不同改进方法」两类对照，并分开报告候选选择用的数据和最终测试数据 | §4.1, §9.4, §10.1, Table 7 (p.10, p.28–29) | `ccf-a-skill` | 待回流 |
| 2026-12-06 | RoboDojo 榜单 × RUA 系列（2607.04434 / 2611.08318） | 读法 | 按榜单挑论文时，官方榜若是前端渲染抓不到，用第三方镜像转录并写明来源与读取日期；把论文自报分、第三方转录分和官方榜条目分开列（同一方法可差几个点），并查清高分条目是否把基准成功判据暴露给了被评 Agent | RoboDojo 官方榜（经 Benchmark Almanac，2026-12-05）；2611.08318 摘要 | `paper-reading` | 待回流 |
| 2026-12-06 | ATLAS-Finance (2611.22085) | 读法 | 读“复杂工作区让任务变难”的基准时，把环境对照表（Upfront vs Workplace）和失败根因表对着看：若对照显示掉分明显、根因表里“数据/信息获取”类却接近 0，说明找信息的失败被记到了下游类别，要追问对照是否只报均分不报通过率、只测了少数模型，以及运行中更新是否按工具调用次数触发（调用少的 Agent 可能收不到更新） | Sec 5.2–5.3, Table 5–6, App. A/B.2 (p.9, p.15–17) | `paper-reading` | 待回流 |
| 2026-12-06 | ATLAS-Finance (2611.22085) | 写法 | 用 LLM 裁判评交付文件（Excel/附件）的基准，在裁判提示里写死证据优先级：交付文件里的缓存值优先、重算副本只作诊断、提交情况只认工具记录的状态和 SHA-256 而不信 Agent 自述；同时附“换权重/罚分后排名是否稳定”的敏感性表（Kendall τ、最大名次变化、最大分差） | App. B.4, App. D Gandalf prompt, Table A2 (p.18–24) | `research-paper-writing` | 待回流 |
| 2026-12-09 | SkillGen (NeurIPS 2026 / 2605.10999) | 读法 | 读「迭代改写 + 在验证集上取最好一轮」的方法时，把每轮候选曲线和「前 K 轮最好值」曲线分开看：若每轮候选的平均值在第 1 轮之后走低，而最好值曲线是在挑选用的同一份验证集上测的，收益就主要来自多次取最大值；再查有没有「不给反馈、独立重新生成 K 次取最好」的对照，并把附录失败分析里点名的反例和正文补充图里出现的模型逐个对一遍，看有没有被省掉的负结果 | Fig 6–7 (p.9), App. C.9 (p.19) | `paper-reading` | 待回流 |
| 2026-12-09 | SkillGen (NeurIPS 2026 / 2605.10999) | 读法 | 论文把训练数据写成「归纳子集 / 验证子集」两份时，去官方代码仓的主流程里核对验证样本是从哪批题里抽的、是否复用了归纳用过的基线轨迹，并对一遍默认配置里的门槛超参和论文数值；结论里注明核对的是哪个提交、论文实验是否走同一路径不能确认 | Sec 2 (p.2), App. C.4 (p.17), 官方仓 `pipeline.py` / `config.yaml` | `paper-reading` | 待回流 |
