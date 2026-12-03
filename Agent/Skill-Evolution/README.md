# Skill Evolution & Agent/Code 自进化路线图

本目录收录 **技能库演化、Agent/Harness 递归自改进（RSI）与 LLM 驱动代码/算法演化（AlphaEvolve 谱系）** 的核心论文与完整文献时间线。

- **全景文献时间线（222 篇，2023–2026-12-02，含 `⭐` 38 篇顶级机构与大佬精选）**：[TIMELINE.md](./TIMELINE.md)

> Zotero 同步状态（2026-12-03）：本目录已收录 **31 篇**重点论文卡片（其中 `AlphaEvolve`、`AutoHarness`、`JIT-Agent`、`RRSI`、`HSAD`、`Harness²`、`SIM`、`BaseRSI` 等 8 篇已完成通读与红框图解）；待本机打开 Zotero 桌面端后，按 [zotero/README.md](../../zotero/README.md) 使用 `zot.py add-arxiv` / `add-doi` 补建条目与对应标签。

## ⭐ 核心可借鉴算法与评估器速查（解决什么问题 × 怎么做 × 怎么用）

> 从本方向最代表性的演化 / RSI 论文里抽出的 **6 类可直接复用的底层机制**，按「痛点 → 做法 → 落地场景」对照整理，方便做自进化 Harness、量化因子挖掘与系统优化时直接取用。

| 可借算法 / 机制 | 来源论文 | 解决什么问题 | 核心做法 | 对我们（自进化 / 量化 / 科研）的直接用法 |
| --- | --- | --- | --- | --- |
| **1. 三级级联评估（Cascade Evaluation）** | [AlphaEvolve](./%5BArxiv%202506.13131%5D%20AlphaEvolve/) (`2506.13131`) | 每次变异都跑全量重评测，算力与 Token 烧不起 | 把评估拆成 **L0 语法/单测（<1s）→ L1 小样本快筛（几秒）→ L2 全量精评**，低分候选在前两级立刻淘汰 | 省掉 ~80% 算力和 Token；量化里 L0 查前视泄漏/非法 API，L1 跑单品种短窗口，过门槛才进 L2 多周期回测 |
| **2. 运行时热点选靶 + MCTS** | CodeEvolve (`2605.04677`) | LLM 在大代码库里盲目全库乱改，投入产出比低 | 先用 Profiler（如 JFR / `py-spy` / `torch.profiler`）画加权耗时图，**只选占大头的热点模块**做演化，并用 **MCTS** 搜索分支 | 直接适用于推理加速、视觉 Token 剪枝热路径、回测引擎瓶颈优化，避免无效改动 |
| **3. 认知假设 → 代码演化（Cognitive Alpha Mining）** | CogAlpha (`2511.18850`) | 传统遗传规划暴力搜公式树，挖出一堆高相关性过拟合噪声因子 | 不直接暴力搜树，而是让 LLM 先提出**有经济/领域逻辑的假设**再写 Python 代码，配合样本外指标 + 相关性去重迭代 | 治量化因子挖掘的过拟合毛病，同时保留可解释性与可复核逻辑 |
| **4. MAP-Elites 多维网格 + 岛屿种群 + 新颖度拒绝采样** | [FunSearch](./%5BNature%202024%5D%20FunSearch/) / [AlphaEvolve](./%5BArxiv%202506.13131%5D%20AlphaEvolve/) / [ShinkaEvolve](./%5BICLR%202026%5D%20ShinkaEvolve/) | 只留全局第 1 名会导致**早熟收敛与思路同质化**，且大量变异重复无效 | 按「**效果 × 复杂度/换手率/延迟**」划网格留各赛道冠军（MAP-Elites）+ 分岛隔离演化定期迁移（岛屿种群），用新颖度过滤砍掉重复废变异，并用 Bandit 自动选快慢模型 | 防单线塌缩；量化里可同时养「低换手稳健型」「低相关性高夏普型」等多岛种群做杂交 |
| **5. 失败轨迹自然语言反思 + 帕累托采样** | [GEPA](./%5BICLR%202026%5D%20GEPA/) (`2507.19457`) | 只喂标量总分信息太稀薄，盲目变异样本效率极低 | 把**具体翻车轨迹 / 最大回撤区间的明细日志**喂给反思模型做诊断式改写，按逐题/逐行情帕累托前沿留种 | 信息密度远高于纯标量打分，几百次迭代即可见效，最贴合 Agent Prompt/Skill 与风控逻辑迭代 |
| **6. 七项双侧防过拟合正则化（RRSI）** | [RRSI](./%5BArxiv%202609.24972%5D%20RRSI/) (`2609.24972`) | 自进化越改越肿、在训练集上刷分但在新题/实盘里退化 | 提案侧 3 项（$L_0$ 余弦退火编辑预算、全历史负证据账本、停滞期未探索组件预留）+ 筛选侧 4 项（只审 diff 泄漏审查、噪声地板 $\delta$、$L_2$ Token 自证与带内准入、$L_1$ 无效组件剪枝） | 做自进化与量化回测的底线纪律：叠加 **walk-forward 滚动切分 + 滑点手续费 + 封存测试集只跑 1 次**，防演化器背历史曲线 |

## 重点论文收录（31 篇）

### 主线 A · 代码 / 算法演化（AlphaEvolve 谱系，3 篇）

| 论文 | 发表 / ID | 演化对象 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- |
| [FunSearch](./%5BNature%202024%5D%20FunSearch/) | Nature 2024 | 单个函数程序 | LLM 变异 + 沙盒自动评估器 + 岛屿种群，奠基“搜程序而非搜答案” | 仅基础收录 |
| [AlphaEvolve](./%5BArxiv%202506.13131%5D%20AlphaEvolve/) | arXiv 2506.13131 | 完整工程源码文件 | 大小模型混编 + diff 变异 + MAP-Elites 演化库 + 级联评估 | 已通读（含红框图解） |
| [ShinkaEvolve](./%5BICLR%202026%5D%20ShinkaEvolve/) | ICLR 2026 (`2509.19349`) | 完整程序与算法 | 新颖度拒绝采样 + 归档池选择 + 岛屿交叉 + Bandit 选模型 | 仅基础收录 |

### 主线 B · Agent / Skill / Harness 自进化与有效性检验（28 篇）

| 论文 | 发表 / ID | 机构 / 作者 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- |
| [DGM](./%5BArxiv%202505.22954%5D%20DGM/) | arXiv 2505.22954 | Sakana AI / UBC | 开放式踏脚石归档 + Agent 改写自身源码，代码级 RSI 代表作 | 仅基础收录 |
| [GEPA](./%5BICLR%202026%5D%20GEPA/) | ICLR 2026 Oral (`2507.19457`) | UC Berkeley / Stanford | 读完整执行轨迹做自然语言反思变异 + 逐题帕累托采样 + 重组 | 仅基础收录 |
| [ReasoningBank](./%5BICLR%202026%5D%20ReasoningBank/) | ICLR 2026 (`2509.25140`) | Google Cloud AI Research | 测试题流自评成败并提炼通用策略记忆，对照四种经验形式 | 仅基础收录 |
| [AutoHarness](./%5BArxiv%202603.03329%5D%20AutoHarness/) | arXiv 2603.03329 | Google DeepMind | 汤普森采样树搜索合成双函数代码护栏/纯代码策略：145 题自测 100% 合法，Flash+Harness 2P 反超 Pro（56.3% vs 38.2%），纯代码策略 1P 均分 0.870 胜 GPT-5.2-High（0.844）且零推理 LLM 成本（实局验证器 7/16 仍有漏检，纯代码胜场集中于 3 道组合搜索题） | 已通读（含红框图解） |
| [Hyperagents](./%5BArxiv%202603.19461%5D%20Hyperagents/) | arXiv 2603.19461 | Meta / UBC | 任务 Agent 与元修改器合一，实现跨领域元认知自修改 | 仅基础收录 |
| [Meta-Harness](./%5BArxiv%202603.28052%5D%20Meta-Harness/) | arXiv 2603.28052 | Stanford / KRAFTON | 保留全量历史源码与原始轨迹，由编码 Agent 自主翻日志改代码 | 仅基础收录 |
| [Self-Harness](./%5BArxiv%202606.09498%5D%20Self-Harness/) | arXiv 2606.09498 | Shanghai AI Lab | 同模型聚类失败证据包、逐处局部改写 + 零退步回归门禁 | 仅基础收录 |
| [Rethinking Harness Evolution](./%5BArxiv%202607.12227%5D%20Rethinking-Harness-Evolution/) | arXiv 2607.12227 | UW 等 | 等预算简单搜索基线 + 严格三切分测试，检验新题真实净收益 | 仅基础收录 |
| [RHI](./%5BArxiv%202607.15524%5D%20RHI/) | arXiv 2607.15524 | Sakana AI / UC Berkeley | 成对历史反馈递归改 Harness，低推理设置反超满推理并省 60% 成本 | 仅基础收录 |
| [JIT-Agent](./%5BArxiv%202608.25593%5D%20JIT-Agent/) | arXiv 2608.25593 | NUS / EverMind AI / NTU | 训练 27B 生成器按题现写 Harness（写 → 修 → Evo-GDPO 演化），执行模型不动；无消融，训练题与两个规划测试集一一对应 | 已通读（含红框图解） |
| [RRSI](./%5BArxiv%202609.24972%5D%20RRSI/) | arXiv 2609.24972 | Google Cloud AI / UNC / Stanford / WUSTL | 提案侧 3 项（$L_0$ 退火、负证据账本、停滞探索）+ 筛选侧 4 项（diff 泄漏审查、噪声地板、$L_2$ Token 自证、$L_1$ 剪枝），三域八基准 OOD 全线正迁移（工作区均值 39.7→43.6）且降 36.3% 策略 Token | 已通读（含红框图解） |
| [MASS](./%5BArxiv%202610.12176%5D%20MASS/) | arXiv 2610.12176 | UC Berkeley / Sakana AI | 多智能体工作流演化与高分轨迹 SFT 交替自举（27B 内化协作） | 仅基础收录 |
| [HSAD](./%5BArxiv%202610.13000%5D%20HSAD/) | arXiv 2610.13000 | Samaya AI | 多臂试跑取后见胜者 + 特权教师写结构化建议蒸馏到 8B 顾问动态注入冻结执行器 | 已通读（含红框图解） |
| [Harness²](./%5BArxiv%202610.14224%5D%20Harness2/) | arXiv 2610.14224 | Northwestern / Google Cloud AI | 无外部判分器双层递归：任务级 Propose–Probe–Compose（INV/DOM 双域对照改进 + 并行/串行扩展）+ Harnessing 级经验反思库，三基准四配置全线涨分（最高 +11.5 / +4.5 / +11.8 pp）并公开剖析 9 例退分失败 | 已通读（含红框图解） |
| [Harmony Harness](./%5BArxiv%202610.15150%5D%20Harmony-Harness/) | arXiv 2610.15150 | Google Cloud AI / DeepMind | 多目标帕累托分解 + 通用机制与环境适配因子化组合演化 | 仅基础收录 |
| [SIM](./%5BArxiv%202611.18856%5D%20SIM/) | arXiv 2611.18856 | Google Cloud AI / DeepMind / PSU | 面向优化器的按根因结构化自改进记忆（理由/预测-实测/出处）：6 组跨数据（超无记忆续跑 2.43–4.35 分）与 4 组跨模型（超 3.60–11.33 分）全胜，10 组配对编码 9/10 胜出（+2.36, p=0.003）；未拆解源记忆继承 vs 目标期记账 | 已通读（含红框图解） |
| [GUARD](./%5BArxiv%202611.23476%5D%20GUARD/) | arXiv 2611.23476 | Google Cloud AI Research | 执行前自检项 + 方向性 Regret + Soft-HURT 门控防回归与膨胀 | 仅基础收录 |
| [BaseRSI](./%5BArxiv%202611.24578%5D%20BaseRSI/) | arXiv 2611.24578 | CUHK-Shenzhen / NUS 等 | 通过留出验证的 Harness 规则用免反传的权重编辑写进模型；约 2/3 增益来自提高看图分辨率 | 已通读（含红框图解） |
| [Demystifying Autoresearch Harness](./%5BArxiv%202611.28244%5D%20Demystifying-Autoresearch-Harness/) | arXiv 2611.28244 | HKUST / UTokyo / NTU / NVIDIA | 独立实验记录+Context Folding 胜摘要，选择性删旧技能（Skill Deletion）最优 | 仅基础收录 |
| [HyperHarness](./%5BArxiv%202611.29062%5D%20HyperHarness/) | arXiv 2611.29062 | Notre Dame / UCSB / Microsoft | 共享历史→Harness 生成器单遍按对象合成个性化代码 Harness（省 90% Token） | 仅基础收录 |
| [Which Failure Does an Intervention Repair?](./%5BArxiv%202611.29290%5D%20Which-Failure-Intervention-Repairs/) | arXiv 2611.29290 | Zihan Jin 等 | 90 万条轨迹控制变量审计：揭示干预非加性、自进化 Skill 天花板与路由 | 仅基础收录 |
| [AGL-SKILL](./%5BArxiv%202611.31794%5D%20AGL-SKILL/) | arXiv 2611.31794 | Microsoft Research Asia | 直接用通用 Coding Harness 当 Skill 优化器，5 基准击败专门优化方法 | 仅基础收录 |
| [Failure Broadens, Success Sharpens](./%5BArxiv%202611.33612%5D%20Failure-Broadens-Success-Sharpens/) | arXiv 2611.33612 | UW / Microsoft | 双极性程序记忆：失败记忆拓宽探索，成功记忆锐化执行 + 周期容量整合 | 仅基础收录 |
| [TransHarness](./%5BArxiv%202611.33757%5D%20TransHarness/) | arXiv 2611.33757 | Tianze Xia 等 | 同题成败对比演化「触发条件-诊断指导」策略 + 跨任务回放防过拟合 | 仅基础收录 |
| [When Skills Fail to Compose](./%5BArxiv%202611.34398%5D%20When-Skills-Fail-to-Compose/) | arXiv 2611.34398 | Yan Lin 等 | 评测技能间组合兼容性与保持率：显式多步接口远稳于单步隐式叠加 | 仅基础收录 |
| [Self-Regression-Test](./%5BArxiv%202611.36802%5D%20Self-Regression-Test/) | arXiv 2611.36802 | Xinjian Yi 等 | 为每个 Skill 配持久正负向行为契约回归套件，大幅抑制改写退化 | 仅基础收录 |
| [MASH](./%5BArxiv%202611.38998%5D%20MASH/) | arXiv 2611.38998 | NUS / USTC / CMU / PolyU | 沿 Node/Edge/Graph 三层做信息缺口根因去重诊断与渐进筛查 | 仅基础收录 |
| [Where Self-Evolving Memory Loses Gains](./%5BArxiv%202611.39847%5D%20Where-Self-Evolving-Memory-Loses-Gains/) | arXiv 2611.39847 | Bowen Fang 等 | 拆解演化环平台化三失效（重测噪声、共享组件串扰、修复不累积） | 仅基础收录 |

## 推荐阅读顺序

1. **代码演化奠基与省预算架构**：`FunSearch` → `AlphaEvolve` → `ShinkaEvolve` → `AutoHarness`。
2. **Agent 经验记忆与离线/元认知 Harness 演化**：`DGM` → `Hyperagents` → `GEPA` → `ReasoningBank` → `Meta-Harness` → `AGL-SKILL` → `RHI` → `MASS` → `BaseRSI`（后两篇把 Harness 的作用写进权重）。
3. **评测祛魅、防过拟合与组合/回归门控（做实验前必读）**：`Rethinking Harness Evolution` → `Which Failure Does an Intervention Repair?` → `Where Self-Evolving Memory Loses Gains` → [Skill-Uptake-Audit](../Evaluation-Benchmark/%5BArxiv%202612.01715%5D%20Skill-Uptake-Audit/) → `RRSI` → `GUARD` → `Self-Regression-Test` → `When Skills Fail to Compose`。
4. **跨设置迁移与最新机制拆解**：`Demystifying Autoresearch Harness` → `Failure Broadens, Success Sharpens` → `TransHarness` → `Harmony Harness` → `SIM` → `HSAD` → `HyperHarness` → `JIT-Agent`（这三篇均按题动态生成建议/Harness 注入执行器）→ `MASH`。
5. **按主题横查更多文献**：直接检索 [TIMELINE.md](./TIMELINE.md)（222 篇全量时间线，顶部带 `⭐` 顶级机构与大佬精选索引，已补齐 2026-11-19 至 2026-12-02 新增 30 篇）。
