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
| 2026-12-02 | Letting Models Manage Their Own Context (2611.34147) | Figure 1 | 3. Agent 机制 | 上下双轨 Before/After 对齐，极简灰/橙/绿三色区分「原事件、选区、摘要」，虚线框表达归档，零多余箭头装饰 | [fig1-harness-vs-model-driven.png](Agent/Harness/%5BArxiv%202611.34147%5D%20Letting%20Models%20Manage%20Their%20Own%20Context/images/fig1-harness-vs-model-driven.png) | 候选 |
| 2026-12-02 | Letting Models Manage Their Own Context (2611.34147) | Figure 13 | 7. 柱图、表格与可视化 | 左右双面板同排对照「效率提升（反向水平柱图+误差棒）vs 精度无损（居中 0 线点图+误差棒）」，同色深浅配对两套策略，一眼看懂帕累托改进 | [fig13-suffix-kv-reuse.png](Agent/Harness/%5BArxiv%202611.34147%5D%20Letting%20Models%20Manage%20Their%20Own%20Context/images/fig13-suffix-kv-reuse.png) | 候选 |
| 2026-12-02 | AlphaEvolve (2506.13131) | Figure 2 | 3. Agent 机制 | 上层人类输入、中层四模块虚线框与下层 6 行分布式控制器伪代码纵向对齐，用同色系（蓝/红/黄/绿）直接把模块框映射到伪代码里的对应函数调用，一张图同时交代静态架构与动态主循环 | [fig2-architecture.png](Agent/Skill-Evolution/%5BArxiv%202506.13131%5D%20AlphaEvolve/images/fig2-architecture.png) | 候选 |
| 2026-12-02 | BaseRSI (2611.24578) | Figure 3 | 3. Agent 机制 | 上半主循环里两个模块框带 ①② 编号，下半两块面板用同样的编号、颜色和节号放大细节，总览和细节一张图对上 | [fig3-framework.png](Agent/Skill-Evolution/%5BArxiv%202611.24578%5D%20BaseRSI/images/fig3-framework.png) | 候选 |
| 2026-12-02 | BaseRSI (2611.24578) | Figure 8 | 4. 轨迹与案例 | 一个案例一页：题图、模型看到的 token 网格、逐步加部件的答对次数柱、所有方法每次运行的对错小方格、三段思考原文并排，单案例也给出全部运行次数 | [fig8-case-rings.png](Agent/Skill-Evolution/%5BArxiv%202611.24578%5D%20BaseRSI/images/fig8-case-rings.png) | 候选 |
| 2026-12-02 | JIT-Agent (2608.25593) | Figure 5 | 3. Agent 机制 | 十个案例共用一张版式：左任务输入、中间按固定位置放四个模块、右任务输出，模块颜色固定，只换框里的内容，读者横着比就能看出每套框架差在哪 | [fig5-palimpsest.png](Agent/Skill-Evolution/%5BArxiv%202608.25593%5D%20JIT-Agent/images/fig5-palimpsest.png) | 候选 |
| 2026-12-02 | FinEvo-Bench (2608.06144) | Figure 1 | 1. Benchmark 构建 | 左半用中心深蓝统计圆核辐射六块淡色领域扇区枚举全部 20 场景，右半用「Prompt/Request → 文件夹树 → 展开单文件真实数据预览」三级卡片落地一个具体任务，一张首图兼顾全局覆盖度与真实多文件形态 | [fig1-overview.png](Agent/Evaluation/%5BArxiv%202608.06144%5D%20FinEvo-Bench/images/fig1-overview.png) | 候选 |
| 2026-12-03 | InsightPro (2611.40962) | Figure 1 | 5. 结果与首图 | 双环 ∞ 形量级对比图：左蓝环承接「≤1M 上下文可容纳区间」，右橙环承接「>1M 超限原始文献区间」，中轴交汇点锚定 1M Agent context，下方渐变弧箭头直标 16M→116k 蒸馏压缩路径，极直观传达量级跨越 | [fig1-context-scale.png](Agent/Research-Agent/%5BArxiv%202611.40962%5D%20InsightPro/images/fig1-context-scale.png) | 候选 |
| 2026-12-03 | InsightPro (2611.40962) | Figure 2 | 3. Agent 机制 | 左右双虚线面板对照「离线知识蒸馏（蓝）vs 在线跨领域构想（橙）」，统一用青圆/粉方/灰纸/黄圆四套极简图元贯穿两阶段，并借「熬汤锅 + 厨师挑料」轻量隐喻呈现多源综合与查重回环，信息密度高而不杂乱 | [fig2-pipeline.png](Agent/Research-Agent/%5BArxiv%202611.40962%5D%20InsightPro/images/fig2-pipeline.png) | 候选 |
