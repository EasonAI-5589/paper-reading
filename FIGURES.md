# 读到的好图（figure-skills 参考图库候选）

读论文时看到画得好的图，在这里记一行。是否进 `figure-skills` 的参考图库，由 Eason 看过原图后定；入库按该技能 `references/user-preferences.md` 的流程走。规则见 [AGENTS.md](AGENTS.md) 的「读图」。

记之前先在原尺寸下看一眼图，不凭文字描述记。只有画法值得借鉴才记，内容重要但画得一般的图不记。

## 图型

沿用 `figure-skills` 参考图库的九类：

1. Benchmark 构建
2. 验证协议
3. Agent 机制
4. 轨迹与案例
5. 结果与首图
6. 分类与矩阵
7. 柱图、表格与可视化
8. 模型架构与算子
9. 后训练与 RL

## 候选

状态三种：`候选`、`已入库`（写参考图库里的 id）、`否决`（写 Eason 给的原因，这类图以后不再记）。

| 日期 | 论文（arXiv 号）| 图号 | 图型 | 可借鉴的画法 | 本仓库里的图 | 状态 |
|---|---|---|---|---|---|---|
| 2026-12-02 | Letting Models Manage Their Own Context (2611.34147) | Figure 1 | 3. Agent 机制 | 上下双轨 Before/After 对齐，极简灰/橙/绿三色区分「原事件、选区、摘要」，虚线框表达归档，零多余箭头装饰 | [fig1-harness-vs-model-driven.png](Agent/Harness/%5BArxiv%202611.34147%20TR%5D%20Letting%20Models%20Manage%20Their%20Own%20Context%20%28NVIDIA%29%20%E2%9C%85%E2%AD%90/images/fig1-harness-vs-model-driven.png) | 候选 |
| 2026-12-02 | Letting Models Manage Their Own Context (2611.34147) | Figure 13 | 7. 柱图、表格与可视化 | 左右双面板同排对照「效率提升（反向水平柱图+误差棒）vs 精度无损（居中 0 线点图+误差棒）」，同色深浅配对两套策略，一眼看懂帕累托改进 | [fig13-suffix-kv-reuse.png](Agent/Harness/%5BArxiv%202611.34147%20TR%5D%20Letting%20Models%20Manage%20Their%20Own%20Context%20%28NVIDIA%29%20%E2%9C%85%E2%AD%90/images/fig13-suffix-kv-reuse.png) | 候选 |
| 2026-12-02 | AlphaEvolve (2506.13131) | Figure 2 | 3. Agent 机制 | 上层人类输入、中层四模块虚线框与下层 6 行分布式控制器伪代码纵向对齐，用同色系（蓝/红/黄/绿）直接把模块框映射到伪代码里的对应函数调用，一张图同时交代静态架构与动态主循环 | [fig2-architecture.png](Agent/RSI/%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/images/fig2-architecture.png) | 候选 |
| 2026-12-02 | BaseRSI (2611.24578) | Figure 3 | 3. Agent 机制 | 上半主循环里两个模块框带 ①② 编号，下半两块面板用同样的编号、颜色和节号放大细节，总览和细节一张图对上 | [fig3-framework.png](Agent/RSI/%5BArxiv%202611.24578%5D%20BaseRSI%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-NUS%29%20%E2%9C%85/images/fig3-framework.png) | 候选 |
| 2026-12-02 | BaseRSI (2611.24578) | Figure 8 | 4. 轨迹与案例 | 一个案例一页：题图、模型看到的 token 网格、逐步加部件的答对次数柱、所有方法每次运行的对错小方格、三段思考原文并排，单案例也给出全部运行次数 | [fig8-case-rings.png](Agent/RSI/%5BArxiv%202611.24578%5D%20BaseRSI%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-NUS%29%20%E2%9C%85/images/fig8-case-rings.png) | 候选 |
| 2026-12-02 | JIT-Agent (2608.25593) | Figure 5 | 3. Agent 机制 | 十个案例共用一张版式：左任务输入、中间按固定位置放四个模块、右任务输出，模块颜色固定，只换框里的内容，读者横着比就能看出每套框架差在哪 | [fig5-palimpsest.png](Agent/RSI/%5BArxiv%202608.25593%5D%20JIT-Agent%20%28NUS-NTU%29%20%E2%9C%85/images/fig5-palimpsest.png) | 候选 |
| 2026-12-02 | FinEvo-Bench (2608.06144) | Figure 1 | 1. Benchmark 构建 | 左半用中心深蓝统计圆核辐射六块淡色领域扇区枚举全部 20 场景，右半用「Prompt/Request → 文件夹树 → 展开单文件真实数据预览」三级卡片落地一个具体任务，一张首图兼顾全局覆盖度与真实多文件形态 | [fig1-overview.png](Agent/Domain-Agent/Finance/%5BArxiv%202608.06144%5D%20FinEvo-Bench%20%28%E5%8C%97%E8%88%AA-%E9%98%BF%E9%87%8CQwen%29%20%E2%9C%85%E2%AD%90/images/fig1-overview.png) | 候选 |
| 2026-12-03 | InsightPro (2611.40962) | Figure 1 | 5. 结果与首图 | 双环 ∞ 形量级对比图：左蓝环承接「≤1M 上下文可容纳区间」，右橙环承接「>1M 超限原始文献区间」，中轴交汇点锚定 1M Agent context，下方渐变弧箭头直标 16M→116k 蒸馏压缩路径，极直观传达量级跨越 | [fig1-context-scale.png](Agent/Harness/%5BArxiv%202611.40962%5D%20InsightPro%20%28%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/images/fig1-context-scale.png) | 候选 |
| 2026-12-03 | InsightPro (2611.40962) | Figure 2 | 3. Agent 机制 | 左右双虚线面板对照「离线知识蒸馏（蓝）vs 在线跨领域构想（橙）」，统一用青圆/粉方/灰纸/黄圆四套极简图元贯穿两阶段，并借「熬汤锅 + 厨师挑料」轻量隐喻呈现多源综合与查重回环，信息密度高而不杂乱 | [fig2-pipeline.png](Agent/Harness/%5BArxiv%202611.40962%5D%20InsightPro%20%28%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/images/fig2-pipeline.png) | 候选 |
| 2026-12-03 | RADAR (2609.32528) | Figure 1 | 4. 轨迹与案例 | 左侧饼图配精确例数拆解 580 条零分轨迹主因，并用同色弯折箭头直接牵引到右侧两张「基线编号代码如何静默报错 vs RADAR 运行时校验（黄卡）拦截修复」双栏案例卡片，一图兼顾宏观占比与微观失效机理 | [fig1-silent-errors.png](Agent/Harness/%5BArxiv%202609.32528%5D%20RADAR%20%E2%9C%85/images/fig1-silent-errors.png) | 候选 |
| 2026-12-03 | Skill-Uptake-Audit (2612.01715) | Figure 2 | 7. 柱图、表格与可视化 | 左面板用 0 线置信区间水平图+空心/实心菱形区分统计显著性，右面板按同排对齐展示四类配对转移（`F→F` / 斜线橙 `P→F` / 实蓝 `F→P` / 点纹灰 `P→P`）整数构成与右侧 Reward 净增量对齐列，零冗余且极适合配对干预对照 | [fig2-paired-performance.png](Agent/Evaluation-Benchmark/%5BArxiv%202612.01715%5D%20Skill-Uptake-Audit%20%E2%9C%85/images/fig2-paired-performance.png) | 候选 |
| 2026-12-03 | Harbor-Index (2609.04298) | Figure 6 | 7. 柱图、表格与可视化 | 左面板成对水平条拆解同一模型在「原生 CLI（分色）vs 统一 Terminus 2（紫色）」的成绩反转，右面板用对数费用 × 通过率 Pareto 前沿图配圆/方点形与厂商图标对比性价比 | [fig6-cost-tradeoff.png](Agent/Evaluation-Benchmark/%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/images/fig6-cost-tradeoff.png) | 候选 |
| 2026-12-03 | Terminal-Bench (2601.11868) | Figure 2 | 1. Benchmark 构建 | 极简三联容器交互图：左侧灰框用「黄绿给代理 / 米色不给代理」直接标出物理隔离边界，中右蓝底终端卡片分别呈现执行流与 pytest 终态断言结果 | [fig2-task-architecture.png](Agent/Evaluation-Benchmark/%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/images/fig2-task-architecture.png) | 候选 |
| 2026-12-03 | Leaderboard-Harness-Audit (2612.00693) | Figure 1 | 7. 柱图、表格与可视化 | 三联审计总览：左面板 2×2 矩阵直接在单元格副标版本号暴露版本混杂，中右两面板 Top-20 排序柱图用蓝/红/灰区隔单模型有方阵/无方阵/多模型并叠标近 30 天斜线，一眼看清名次与不可辨识盲区 | [fig1-square-and-coverage.png](Agent/Evaluation-Benchmark/%5BArxiv%202612.00693%5D%20Leaderboard-Harness-Audit%20%28UW%29%20%E2%9C%85/images/fig1-square-and-coverage.png) | 候选 |
| 2026-12-03 | RRSI (2609.24972) | Figure 1 | 5. 结果与首图 | 左面板用「开发集相对增益 × OOD 相对增益」散点图叠加 `1:1 transfer` 虚线和 `y < 0` 淡红警戒阴影区一眼揭露过拟合假领先，右侧紧跟三域断轴 OOD 对比柱图（灰/深灰/亮蓝），故事性与密度兼备 | [fig1-overfitting-generalization.png](Agent/RSI/%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/images/fig1-overfitting-generalization.png) | 候选 |
| 2026-12-03 | RRSI (2609.24972) | Figure 2 | 3. Agent 机制 | 左蓝（提案侧 A–C）→ 中央过渡规则卡 ← 右绿（筛选侧 D–G）三栏对称布局，每项配极简微缩示意图（衰减曲线、对错链、盾牌、正态带、天平、剪刀网格）+ 单句粗体结论，色系克制零拥挤 | [fig2-rrsi-overview.png](Agent/RSI/%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/images/fig2-rrsi-overview.png) | 候选 |
| 2026-12-03 | Harness² (2610.14224) | Figure 2 | 3. Agent 机制 | 以中央双环冻结模型为枢纽，用 4 个低饱和色分组卡片承载 8 组件并配触发成本药丸（`every call / on invoke / via bash`），把 `C8 Plugin` 嵌在模型与工具接口往返箭头中段直指中间件拦截语义 | [fig2-components.png](Agent/RSI/%5BArxiv%202610.14224%5D%20Harness2%20%28Google%20Cloud%29%20%E2%9C%85%E2%AD%90/images/fig2-components.png) | 候选 |
| 2026-12-03 | Harness² (2610.14224) | Figure 14 | 4. 轨迹与案例 | 3×3 失败诊断矩阵卡按三大根因分三行，每卡用固定三胶囊字段（`pool/pick/graded` 等）+ 粗体得分跌落标牌 + 底部斜体一句机理洞察，单页清晰拆解 9 个退分案例 | [fig14-failure-cases.png](Agent/RSI/%5BArxiv%202610.14224%5D%20Harness2%20%28Google%20Cloud%29%20%E2%9C%85%E2%AD%90/images/fig14-failure-cases.png) | 候选 |
| 2026-12-03 | SIM (2611.18856) | Figure 5 | 7. 柱图、表格与可视化 | 上排并列双折线图共享图例与统一纵轴呈现逐轮留存动态，下排通栏用正负双色柱图 + 均值虚线展示 10 组独立源运行配对净优势，一图兼顾演化轨迹与跨运行统计稳健性 | [fig5-coding-dynamics.png](Agent/RSI/%5BArxiv%202611.18856%5D%20SIM%20%28Google%20Cloud-DeepMind%29%20%E2%9C%85%E2%AD%90/images/fig5-coding-dynamics.png) | 候选 |
| 2026-12-03 | NatureBench (2606.24530) | Figure 4 | 2. 验证协议 | 三联验证校准总图：顶部浅红/蓝/绿横带用「`Base` 歧义 → 注入论文组件拆解+4 轴雷达审计 → `Drop/Retain` 决策流」讲清校准逻辑，底部左以复现堆叠条配简化 UpSet 交集点图拆分错因、右以同域对照散点配绿/黄/红阈值区及 `1:1` 线直观呈现 `Base vs Reproduce` 差距 | [fig4-calibration.png](Agent/Domain-Agent/Bio-Science/%5BArxiv%202606.24530%5D%20NatureBench%20%28%E6%B8%85%E5%8D%8E-Harvard%29%20%E2%9C%85%E2%AD%90/images/fig4-calibration.png) | 候选 |
| 2026-12-03 | NatureBench (2606.24530) | Figure 5 | 1. Benchmark 构建 | 一图穿起全局统计与单题端到端实例：上排左给期刊与算力堆叠条、右用容器/服务/宿主机三栏图配公式与裁判流程图交代协议；下排以真实单篇论文截图为例横向展开 `README`/`data_desc`/`data.h5` 文件树防火墙，底部紧接 `a1..a6` 迭代跃过 `g=0` 虚线直至有效结算卡片 | [fig5-eval-pipeline.png](Agent/Domain-Agent/Bio-Science/%5BArxiv%202606.24530%5D%20NatureBench%20%28%E6%B8%85%E5%8D%8E-Harvard%29%20%E2%9C%85%E2%AD%90/images/fig5-eval-pipeline.png) | 候选 |
| 2026-12-03 | TTT-Discover (2601.16175) | Figure 1 | 5. 结果与首图 | 顶栏紧凑四域成绩表配下方同横轴的多时间步策略核密度演化曲线（$\pi_{\theta_0} \to \pi_{\theta_9} \to \pi_{\theta_{24}} \to \pi_{\theta_{49}}$），波峰下直接嵌阶段跃迁短语并用虚线垂标人类名次与等预算 `Best-of-N` 锚点，一眼交代“赢了多少”与“分布如何右移破纪录” | [fig1-overview.png](Agent/RSI/%5BArxiv%202601.16175%5D%20TTT-Discover%20%28Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/images/fig1-overview.png) | 候选 |
| 2026-12-03 | ShinkaEvolve (2509.19349) | Figure 5 | 4. 轨迹与案例 | 左图将红色运行最高分阶梯、黑点单次评估、蓝点虚线步石路径（带关键文件名标签）与右轴橙虚线累计 API 花费同图叠加，右图用放射状演化谱系树配形状编码与色标适应度，单张图完整交代样本效率、真金白银成本与步石探索结构 | [fig5-circle-packing.png](Agent/RSI/%5BICLR%202026%5D%20ShinkaEvolve%20%28Sakana%20AI%29%20%E2%9C%85%E2%AD%90/images/fig5-circle-packing.png) | 候选 |
| 2026-12-03 | ArchAgent v2 (2608.09874) | Figure 12 | 7. 柱图、表格与可视化 | 用全量 12,000+ 评估候选得分灰度密度热力图叠加 `Best / Median / Average / Min` 实虚趋势线，一眼戳破“均值原地踏步甚至Min下行、全靠精英保留与大方差跨岛杂交”的演化动力学真相 | [fig12-score-heatmap.png](Agent/RSI/%5BArxiv%202608.09874%5D%20ArchAgent-v2%20%28DeepMind-Berkeley%29%20%E2%9C%85%E2%AD%90/images/fig12-score-heatmap.png) | 候选 |
| 2026-12-03 | Biomni (Science 2026) | Figure 1 | 3. Agent 机制 | 左-中-右三栏一体呈现通用领域 Agent：「叠层学科卡片→专家策展→分色统计胶囊（`a`）」+「双环学科图标圈套柔和色动作气泡（`b`）」+「`Retrieving` 抽屉 → `[ ]/[✓]` 清单 → 代码块右侧大括号标出 `Tools / Raw data / Software` 来源（`c`）」，清晰示范动作空间全貌与单轮 `CodeAct` 机制 | [fig1-overview.png](Agent/Domain-Agent/Bio-Science/%5BScience%202026%5D%20Biomni%20%28Stanford-Harvard%29%20%E2%9C%85%E2%AD%90/images/fig1-overview.png) | 候选 |
| 2026-12-04 | NL2Repo-Bench (ICML 2026 / 2512.12730) | Figure 1 | 1. Benchmark 构建 | 左卡纵列「自然语言指令 + 等宽依赖清单 + 目录树」配右上下双卡「语法高亮 API 签名 + 叠卡编号细节节点与正反输入示例」，用带小图标的胶囊标题嵌在粗灰圆角框上沿，极清晰呈现多文件基准的任务输入契约 | [fig1-task-document.png](Agent/Evaluation-Benchmark/%5BICML%202026%5D%20NL2Repo-Bench%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/images/fig1-task-document.png) | 候选 |

| 2026-12-05 | Terminal-RSI (2610.22192) | Figure 6 | 7. 柱图、表格与可视化 | 在统一阶段横轴上用蓝色实线星/菱形主链呈现保留检查点、灰色分支叠加全部废弃/回撤支线，一图诚实交代跨基准权衡与早停取舍 | [fig6-checkpoint-branches.png](Agent/RSI/%5BArxiv%202610.22192%5D%20Terminal-RSI%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-NUS%29%20%E2%9C%85%E2%AD%90/images/fig6-checkpoint-branches.png) | 候选 |
| 2026-12-05 | Terminal-RSI (2610.22192) | Figure 16 | 4. 轨迹与案例 | 五列阶段卡片矩阵顶部配大字通过率、纵向三卡按「事件编号 `E#`｜动作 → 关键实现 → Verifier 状态」以蓝/黄/绿着色串联，单页直观还原多阶段轨迹演化与隐藏契约缺口 | [fig16-case-rust-c.png](Agent/RSI/%5BArxiv%202610.22192%5D%20Terminal-RSI%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-NUS%29%20%E2%9C%85%E2%AD%90/images/fig16-case-rust-c.png) | 候选 |
| 2026-12-06 | ATLAS-Finance (2611.22085) | Figure 1 | 1. Benchmark 构建 | 2×4 编号卡片按“收提示 → 找任务 → 读数据包 → 查截止 → 应用更正 → 搭表 → 发送 → 评分”走完一道题，每格都是对应应用的真实界面切片（邮件头、条款表、单元格公式），最后一格的 Rubric 条目反向标注溯源到前面第几格，一图讲清“信息在哪、谁覆盖谁、怎么评” | [fig1-helios-walkthrough.png](Agent/Domain-Agent/Finance/%5BArxiv%202611.22085%5D%20ATLAS-Finance%20%E2%9C%85/images/fig1-helios-walkthrough.png) | 候选 |
| 2026-12-06 | ATLAS-Finance (2611.22085) | Figure 5 | 4. 轨迹与案例 | 单条失败轨迹按步骤号拆成五格：原始指令 → Python 影子模型（正确/错误代码并排、错行标红）→ Excel 单元格与公式 → 自检绿勾清单 → 评分对照（期望/提交/偏差 + 门槛 0/47 大字），顶栏给总分与结论，把“错在哪一步、为什么自检没抓到、丢了多少分”串成一张图 | [fig5-falcon-case-study.png](Agent/Domain-Agent/Finance/%5BArxiv%202611.22085%5D%20ATLAS-Finance%20%E2%9C%85/images/fig5-falcon-case-study.png) | 候选 |
| 2026-12-09 | SkillGen (NeurIPS 2026 / 2605.10999) | Figure 7 | 7. 柱图、表格与可视化 | 三联图把迭代改写拆开看：左图画每轮候选各自的准确率并用同色虚线标出各自基线，中图画到当前轮为止的最好值，右图把所有运行汇总成「每轮候选均值」与「最好值均值」两条带置信区间的曲线并逐点标数，一眼看出收益来自挑选还是来自改写 | [fig7-refinement-rounds.png](Agent/RSI/%5BNeurIPS%202026%5D%20SkillGen%20%28LMU-Notre%20Dame-Microsoft%29%20%E2%9C%85/images/fig7-refinement-rounds.png) | 候选 |
