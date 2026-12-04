# ShinkaEvolve: Towards Open-Ended and Sample-Efficient Program Evolution

| 元信息 | |
|---|---|
| **标题** | ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution |
| **作者** | Robert Tjarko Lange\*, Yuki Imajuku, Edoardo Cetin\*（\* 通讯作者；Robert 发起并主导项目、负责核心代码与 Circle Packing / AIME / ALE-Bench；Edoardo 提出并实现自适应 LLM 采样、Hydra 配置与 MoE LBL 实验） |
| **机构** | Sakana AI（ICLR 2026 会议作者登记中 Robert Lange 另标 `Technical University Berlin / DeepMind`） |
| **发表** | **ICLR 2026（Poster）**（`Accept (Poster)`，`Poster Session 3 Pavilion 4`, `P4-#5007`；[ICLR 2026 官方页面](https://iclr.cc/virtual/2026/poster/10007692)，[OpenReview (`lKEdGCoDNC`)](https://openreview.net/forum?id=lKEdGCoDNC)；arXiv v1 `2025-09-17`，PDF 首页标注 `2025-9-25`，52 页） |
| **arXiv** | [arXiv:2509.19349](https://arxiv.org/abs/2509.19349) |
| **代码 / 文档** | [SakanaAI/ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve)（Apache-2.0 开源，含 `shinka-evolve` PyPI 包、WebUI `shinka_visualize`、文档站 [sakanaai.github.io/ShinkaEvolve](https://sakanaai.github.io/ShinkaEvolve/) 与 [Sakana AI 博客](https://sakana.ai/shinka-evolve/)） |
| **类型** | 开源演化框架与多领域实证论文（不训练演化器权重，靠采样/去重/Bandit 提升 LLM 程序演化的样本效率） |
| **Zotero** | 待同步（Zotero 启动后 `zot.py add-arxiv 2509.19349`） |

> **当前深度**：完整精读 + 全图表高分辨率裁剪与红框视觉核验（2026-12-03 通读 `2509.19349v1` 全部 52 页，覆盖正文 Sec 1–6、Author Contributions、Appendix A 实现细节与 Python API `Listing 1`、Appendix B 四任务实现与 `Tables 1–5` / `Figures 10–14`、Appendix C 发现程序全文 `Listings 2–6`，并核对 ICLR 2026 官方 Poster 与 OpenReview 记录及 GitHub 仓库状态；未建 `sections/`，目录不加 `✅`）。

## 一句话总结

**ShinkaEvolve** 是 Sakana AI 开源的高样本效率 LLM 程序演化框架（ICLR 2026 Poster），针对 AlphaEvolve 类框架闭源且动辄需要数千次昂贵评估的痛点，组合了**（1）Sigmoid 性能与后代衰减乘积加权的父代采样**、**（2）代码嵌入余弦阈值 + LLM 新颖度判定的两级拒绝采样**，以及**（3）按相对超额收益指数加权的非平稳 UCB1 多模型 Bandit 调度 + 周期性 Meta-Scratchpad 反思**。在 $n=26$ 单位正方形圆堆叠上仅用 **150 次被评估提案**（API 成本约 **$12.6–$12.7**，采用 OpenEvolve 的 $10^{-6}$ 松弛校验；缩减 $10^{-8}$ 半径后仍过 AlphaEvolve 精确校验得 **`2.6359828390115476`**）即刷新 SOTA；另在 **AIME 2024** 搜出 7 次调用的三阶段多专家-审查-主编脚手架（`gpt-4.1-nano` 达 `34.4%`、`o4-mini` 达 `94.4%`）、在 **ALE-Bench LITE** 10 道 AtCoder 题上在 ALE-Agent 最佳解基础上均值再提约 **`2.3%`**（`1879.3 → 1923.5` Public Top-1 / `1932.1` Max Private，`ahc039` 从第 5 升至第 2），并在 **MoE 预训练**（556M 演化 20–30 代 → 2.7B/29.36B token 评测）中发现带路由熵缩放的最小使用率正则化 LBL 损失。读时需注意：主实验里圆堆叠 150 次依赖松弛校验（换精确校验需约 **500 次评估 / ~$42–$43**），且**并非所有任务都同时开启了新颖度过滤与 Bandit**（AIME 关了 Bandit，ALE-Bench 关了新颖度过滤，圆堆叠关了岛间迁移）。

## 核心贡献

1. **三项协同提升样本效率的演化算法机制（Sec 3.1–3.3，Figures 2–4）**：
   - **探索-利用平衡的父代与灵感采样**：在受限容量多岛归档池（保护岛内最优个体不迁移）内，提供幂律采样（$p_i \propto r_i^{-\alpha}$）与默认加权新颖度采样（$w_i = \sigma(\lambda(F(P_i)-\alpha_0)) \cdot \frac{1}{1+N(P_i)}$），兼顾高分利用与少后代分支探索。
   - **两级代码新颖度拒绝采样**：先对 `# EVOLVE-BLOCK` 可变代码块计算嵌入余弦相似度，超阈值（默认 $\eta=0.95$）后交由 `LLM-as-a-code-novelty-judge` 复核语义新颖性，避免把昂贵评估预算浪费在近重复变体上。
   - **非平稳 UCB1 Bandit 模型调度与 Meta-Scratchpad**：用基于父代/初始基线的相对超额收益 $r_i^u = \exp(\max(r_i - r_i^b, 0)) - 1$ 更新各前沿 LLM 的 UCB1 采样分布，奖励高风险高回报突破；并每 $T$ 代由元代理提炼单程序摘要、全局洞察与可执行建议追加进变异提示词。
2. **跨越四大高差异领域的端到端实证（Sec 4，Figures 5–8，Appendix B–C）**：覆盖连续几何约束优化（Circle Packing $n=26$）、Agentic 推理脚手架搜索（AIME 2023–2025 & 跨模型迁移）、长耗时 C++ 组合启发式精炼（ALE-Bench LITE 10 题）与神经网络训练损失设计（556M → 2.7B MoE 负载均衡损失）。
3. **Apache-2.0 完整开源生态与可复现基座（Sec 1 & App. A，Listing 1）**：公开包含本地/Slurm 队列调度、多目标 + `public/private/text_feedback` 评估接口与交互式谱系可视化 WebUI（`shinka_visualize`）的完整工程代码，并在附录完整披露四任务的超参表（Tables 1–5）与演化出的完整源码（Listings 2–6）。

## 对我们的用处

- **有限 API 预算下的自进化首选开源基座**：相比闭源的 [AlphaEvolve](../%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/)，ShinkaEvolve 用 `150` 次以内样本（约 `$6–$13` 级 API 费用）就能跑出有效收敛，且内置 Hydra 配置、WebUI 演化树监控、`SEARCH/REPLACE` 与整块重写双算子，可直接拿来做科研算子、奖励/损失函数或评估脚本的自动化搜索。
- **可直接抄进自有演化环的两条通用组件**：
  1. **防过早压榨单枝的父代权重 $w_i = \sigma(\lambda(F(P_i)-\alpha_0))/(1+N(P_i))$**：只看排名很容易让某个早熟中游解把所有采样机会吃干，乘上 $1/(1+N(P_i))$ 后后代越多衰减越快，天然逼迫系统去试没被展开的潜力分支。
  2. **去噪相对回报的 Bandit 模型路由**：多模型混编时不要直接拿绝对分数喂 Bandit（因为底座基线每代都在涨），改用 $\exp(\max(r_i - \max(r_{\text{parent}}, r_{\text{init}}), 0)) - 1$ 才适合非平稳程序搜索，让擅长"大步跃迁"的强推理模型和"便宜微调"的快模型各司其职。
- **工程防作弊接口规范（Listing 1）**：`evaluate.py` 原生把指标拆成 **`public`（LLM 可见）** 与 **`private`（LLM 不可见，防泄漏/防作弊）** 并伴随 `text_feedback` 字符串，这一结构值得在一切 Agent Harness / Skill 自进化任务中作为标准契约复用。

---

## 1. 动机、系统架构与工程接口（Sec 1–3 & App. A）

### 1.1 为什么既有 LLM 演化框架"烧不起"？

以 [FunSearch](../%5BNature%202024%5D%20FunSearch%20%28DeepMind%29%20%E2%AD%90/) 和 [AlphaEvolve](../%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) 为代表的演化型 Coding Agent 虽能通过推理期算力缩放做出数学与系统突破，但在实际研究中面临两大障碍（Sec 1, p.2）：
1. **样本效率极低**：往往需要数千甚至百万次程序评估，主因是父代选择与模型调度缺乏对历史演化状态的自适应利用，同时大量变异生成的是语义几乎重复的冗余代码；
2. **主力框架闭源**：AlphaEvolve 系统本体未开源，外部研究者难做消融与二次开发。

![Figure 1 编号红框标注](images/annotated/fig1-overview-boxes.png)

*Figure 1（原文 p.1，红框标注版；[原图](images/fig1-overview.png)）：左侧为 ShinkaEvolve 主循环架构，右侧为在 Circle Packing ($n=26$) 任务上与 OpenEvolve、LLM4AD、AlphaEvolve 的样本效率对比。*

对照红框 `[1]`–`[4]` 拆解总览：
- **`[1]` 评估任务定义与 LLM 子代生成器**：由人类定义固定不改的 `Task Evaluator`（含沙盒校验与目标指标），`LLM Offspring Generator` 根据采样得到的父代及上下文生成 `Offspring Program`（支持 Diff 编辑、整块重写、交叉重组三类变异）。
- **`[2]` 归档池、父代采样与演化树**：`Feedback Archiving` 将每次评估结果入库成演化树，`Sample Parent & Context` 依据性能与后代数量平衡（左上热图）从多岛归档池抽取主父代、随机归档灵感与 Top-$K$ 灵感送入提示词。
- **`[3]` 新颖度过滤与重采样闭环**：生成的候选程序进入 `Novelty Filtering`（虚线框），先查代码块嵌入相似度，超阈则由 LLM 新颖度裁判复审；判重则沿虚线箭头触发重新采样，只放行真正新颖的候选进入 `Evaluate Program`。
- **`[4]` Circle Packing 样本效率横比**：在纵轴 `Best Circle Packing Solution` 上，**ShinkaEvolve（黄星）仅用 `150` 次被评估提案就达到 ~`2.6360`（exact 后 `2.6359828`）**，高出绿虚线 `AlphaEvolve (# Samples?)`（约 `2.6358`，原文未公开样本数），且评估次数比 `LLM4AD`（~$10^4$ 次）低近两个数量级，结果也大幅优于 `OpenEvolve`（~`500` 次仅约 `2.6343`）。

### 1.2 队列调度、异步"离档偏移"权衡与 Python API（App. A，Listing 1）

Appendix A（p.19）披露了一个非常实在的系统工程细节：
- **主实验多采用顺序提案队列 + 评估队列**：LLM 顺序生成提案并送入评估队列，每次生成都基于**截至当前已完成的全部历史数据库**（最大程度保持 on-archive 信息鲜度与样本效率）；
- **全异步双队列（`proposal queue` + `job queue`）的代价**：虽然提升吞吐，但会引入**"off-archiveness"（离档偏移）**——提案预先生成时还未看到在途任务的结果，且响应快的模型会更早入队并率先得到评估，带来模型偏向与样本效率折损（如 Appendix B.1 `Figure 11` 的异步精确圆堆叠即需约 500 次评估）。

![Listing 1: Minimal ShinkaEvolve Python API](images/listing1-python-api.png)

*Listing 1（原文 Appendix A，p.19）：ShinkaEvolve 极简 Python 接口（参考 OpenEvolve 设计）。主入口仅需 `LocalJobConfig` / `DatabaseConfig` / `EvolutionConfig` 传给 `EvolutionRunner`；`evaluate.py` 通过 `run_shinka_eval` 聚合多次运行结果并返回 `combined_score`、`public`（演化器可见）、`private`（演化器不可见）、`extra_data`（pickle 落盘）和 `text_feedback`；`initial.py` 用 `# EVOLVE-BLOCK-START` / `# EVOLVE-BLOCK-END` 标定唯一允许 LLM 改写的代码区。*

---

## 2. 三大核心算法机制精确拆解（Sec 3.1–3.3）

### 2.1 机制一：多岛归档池与探索-利用平衡的父代采样权重 $w_i$（Sec 3.1）

ShinkaEvolve 维护一个受精英容量约束的定长归档池，沿用 [FunSearch](../%5BNature%202024%5D%20FunSearch%20%28DeepMind%29%20%E2%AD%90/) 与 [AlphaEvolve](../%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) 的**岛屿种群模型（Island Model）**（Sec 3.1, p.3）：
- 多个独立子种群从同一个 `initial.py` 起步并行演化；
- 每隔一定代数（`Migration interval`，通常 `10`）按迁移率 `Migration rate` 在岛间迁移个体以扩散"发现支流"，同时开启 `Island elitism = true` **严禁各岛排名第 1 的最优解迁出**，守住不同岛的技术路线独立性；
- **分层构造变异上下文**：先从归档池**均匀抽取一个岛 ID**，随后在该岛上抽取 1 个主父代程序 $P_i$，再搭配若干 `Archive inspirations`（随机归档样本）与 `Top-k inspirations`（高分代表）共同填入 Prompt。

在岛内挑选主父代 $P_i$ 时，论文给出两套可切换公式（Sec 3.1, p.3）：
1. **幂律采样（Power-Law Sampling）**：按适应度由高到低排序得名次 $r_i$（最优为 $r_i=1$），
   $$p_i = \frac{r_i^{-\alpha}}{\sum_{j=1}^{n} r_j^{-\alpha}}$$
   其中 $\alpha=0$ 退化为均匀随机采样，$\alpha \to \infty$ 退化为纯贪心爬山（Hill Climbing）。
2. **加权性能-新颖度采样（Weighted Sampling，主实验默认策略，受 [DGM](../%5BArxiv%202505.22954%5D%20DGM%20%28Sakana%20AI%29%20%E2%AD%90/) 启发）**：设程序 $P_i$ 的适应度为 $F(P_i)$，当前归档内已派生子代数为 $N(P_i)$：
   - 先取种群适应度中位数作为动态锚点：$\alpha_0 = \text{median}\big(\{F(P_1), F(P_2), \dots, F(P_n)\}\big)$；
   - **Sigmoid 性能项**（$\lambda$ 控制选择压，Tables 1–3, 5 均取 $\lambda = 10.0$）：
     $$s_i = \sigma\big(\lambda \cdot (F(P_i) - \alpha_0)\big), \qquad \sigma(x) = \frac{1}{1 + e^{-x}}$$
   - **后代计数衰减项**（偏爱尚未被充分展开的潜力父代）：
     $$h_i = \frac{1}{1 + N(P_i)}$$
   - **联合权重与采样概率**：
     $$w_i = s_i \cdot h_i, \qquad p_i = \frac{w_i}{\sum_{j=1}^{n} w_j}$$

![Figure 2: ShinkaEvolve Parent Sampling](images/fig2-parent-sampling.png)

*Figure 2（原文 p.4）：四种父代采样策略在同一组 `(Number of Offsprings, Performance Score)` 归档个体上的采样概率热图。`Uniform (α=0)` 全员等概率；`Hill Climbing (α→∞)` 把几乎全部概率压死在右上角单一最高分老枝（后代已超过 10 个）；`Power Law (α=1.0)` 仍主要集中在最高分一行；`Weighted (λ=10)` 则把高概率（亮黄色）显著推向左上区域——既高于中位数 $\alpha_0 \approx 0.28$、又仅有 `1–4` 个后代的潜力新枝。*

### 2.2 机制二：三算子代码变异、嵌入余弦阈值与 LLM 新颖度拒绝采样（Sec 3.2）

选定模型、温度（默认随机抽自 `[0.0, 0.5, 1.0]`）与父代后，按配置概率 `[diff, full, cross]` 执行三类变异之一（Sec 3.2, p.4）：
1. **Diff-Based Edits**：按 AlphaEvolve 格式输出 `SEARCH/REPLACE` 补丁块，做局部精准改动；
2. **Full Rewrites**：整体重写 `# EVOLVE-BLOCK-START` 至 `# EVOLVE-BLOCK-END` 内的可变代码，以获得大跨度架构重构自由度；
3. **Crossover Mutation**：额外从归档池再抽一个灵感程序，提示 LLM 综合两者的核心思想生成杂交变体。

为防止"改坏边界或格式"，系统强制检查不可变代码区一字未动；一旦补丁解析失败或越界修改，便把错误诊断以 **Reflexion** 形式返还给 LLM 重新生成（最多 `Max patch resamples` / `Max patch attempts` 次）。

![Figure 3: ShinkaEvolve Program Novelty Rejection Sampling](images/fig3-novelty-rejection.png)

*Figure 3（原文 p.4）：两级代码新颖度拒绝采样管线。`Embed` 仅对 `# EVOLVE-BLOCK` 内的可变代码做向量化（如 `text-embedding-3-small`）→ `Similarity` 与同岛现存程序计算余弦相似度矩阵 → `Thresh` / `Max` 取最大相似度，若超过阈值 $\eta$（默认 `0.95`）→ 交由 `LLM-as-a-code-novelty-judge` 复核是否在算法逻辑上"有实质新意"；若判定为实质重复，则沿上方回路 `Resample new proposal program` 拒收并重新采样（直至达到 `Max novelty attempts`）。*

### 2.3 机制三：多目标文本反馈、非平稳 UCB1 Bandit 与 Meta-Scratchpad（Sec 3.3）

每次程序执行完毕后，除标量适应度 $r_i$ 外，还会把暴露给优化器的 `public` 指标和文本诊断反馈一并存入归档，并以下图模板注入下一轮变异 Prompt：

![Diff Edit Prompt with Textual Feedback](images/prompt-diff-feedback.png)

*原文 p.5 内嵌提示词框（`Example of Diff Edit Prompt with Textual Feedback`）：将父代代码 `{code_content}`、性能指标 `{performance_metrics}`、文本反馈 `{text_feedback_section}`、指令与任务拼装成结构化上下文，并在末尾用 `IMPORTANT` 约束 diff 编辑聚焦局部改进而非重写全篇。*

针对多模型集成如何动态分配调用额度，作者提出了面向**非平稳演化归档**的改进 **UCB1 Bandit** 算法（Sec 3.3, p.5）：
- **为什么不能直接把绝对得分 $r_i$ 喂给 UCB1？** 随着演化推进，归档整体分数水位不断抬升（非平稳性），早期某个模型拿 `2.0` 分算突破，后期拿 `2.3` 分可能反而比父代还退步。
- **相对基线 + 指数超额回报公式**：对第 $i$ 个提案，令基线回报为父代分数与初始程序分数之较大者 $r_i^b = \max(r_{\text{parent}}, r_{\text{initial}})$，则喂给 UCB1 更新该模型期望回报的即时奖励为：
  $$r_i^u = \exp\big(\max(r_i - r_i^b, 0)\big) - 1$$
  随后再按观测奖励的历史统计量对 $r_i^u$ 做归一化，使奖励尺度在不同任务域间保持不变。
- **直觉含义**：$\max(\cdot, 0)$ 使退步或无效改动记 `0` 惩罚边界（不因探索大改失败而把强模型彻底打死），$\exp(\cdot) - 1$ 则对真正越过父代上限的大幅度跃迁给予指数级高奖励，从而主动偏爱能提出**高风险、高上限（bold, high-risk, high-reward）**方案的模型，而非只会微调刷小分的保守模型。

此外，为打通跨代经验复用，系统每 $T$ 代（`Meta recommendation interval`，通常 `5` 或 `10`）运行一次 **Meta-Scratchpad** 总结代理（Sec 3.3, p.5）：

![Figure 4: A ShinkaEvolve Meta-Scratchpad](images/fig4-meta-scratchpad.png)

*Figure 4（原文 p.5）：ShinkaEvolve Meta-Scratchpad 实际输出示例（Generation 8）。结构分为三块：（1）左侧 **Individual Program Summaries**（逐个汇总近期评估程序的实现、得分与反馈）；（2）中右 **Global Insights Scratchpad**（提炼跨程序的 `Successful Optimization Patterns`、`Ineffective Approaches`、`Implementation Insights` 与 `Performance Analysis`）；（3）最右 **Meta Recommendations**（给出至多 `Max meta recommendations = 5` 条可直接执行的下一步改写建议），并在后续生成中追加至变异提示词。*

---

## 3. 四大实验基准全拆解与 API 成本分析（Sec 4 & App. B–C）

### 3.1 Circle Packing ($n=26$)：150 次松弛评估 vs 500 次精确评估（Sec 4.1, App. B.1 & C.1）

**任务定义**：在单位正方形 $[0,1]^2$ 内放入 $26$ 个互不重叠且不越界的圆，最大化半径总和 $\sum_{i=1}^{26} r_i$。

![Figure 5 编号红框标注](images/annotated/fig5-circle-packing-boxes.png)

*Figure 5（原文 p.6，红框标注版；[原图](images/fig5-circle-packing.png)）：Circle Packing 主实验（150 次被评估 LLM 提案）收敛曲线、累计 API 花费与完整演化树。*

对照红框 `[1]`–`[3]` 拆解演化轨迹与机制：
- **`[1]` 三阶段跃迁路径（左图上半）**：初始 20 次内迅速从角点+变密度排布跨到 `iterative_radius_optimization`（~2.04）与 `simulated_annealing_acceptance`（~2.22）；中期围绕 `add_global_ring_rotation` → `use_golden_inner_outer_rings` → `enhanced_golden_angle_sa_packing` → `enhanced_golden_sa_crossover` → `adaptive_multi_phase_annealing` → `hybrid_sa_local_search_packing` 持续攀至 ~2.45–2.60；后期通过 `slsqp_meta_optimizer` + `sa_metaheuristic_refinement` + `stagnation_reheating` 冲顶至 **`2.635983099011548`**（Sec B.1, p.20）。
- **`[2]` 150 次提案的实测 API 成本（左图右轴，橙色虚线）**：整轮 150 次评估的累计 API 费用线性爬升至约 **`$12.6–$12.7`**（右轴顶格 `12` 略上方）。
- **`[3]` 演化树结构（右图）**：完整记录 Diff Edit（圆点）、Full Edit（方块）、Cross-Over（十字）与报错失败个体（红叉）的踏脚石谱系，黑色粗线展示通向叶节点黄星的跨分支接力路径。

![Figure 10: Discovered Circle Packing layout](images/fig10-circle-packing-layout.png)

*Figure 10（原文 Appendix B.1，p.20）：ShinkaEvolve 发现的 $n=26$ 圆堆叠几何排布（`sum=2.635983`）。*

![Figure 11: Exact constraint asynchronous Circle Packing](images/fig11-circle-packing-exact.png)

*Figure 11（原文 Appendix B.1，p.20）：改用 AlphaEvolve 无松弛精确校验代码 + 异步调度重跑的收敛曲线。虽然也成功复现 SOTA 级别解 **`2.63597770931127`**，但所需评估次数从 `150` 次升至约 **`500` 次**，累计 API 成本从约 `$12.7` 升至约 **`$42–$43`**（超过右轴 `40` 刻度）。*

**校验口径换算与发现的算法内核（App. B.1 & C.1，Listing 2）**：
- 主实验使用的是 **OpenEvolve 校验脚本**（允许 $1\times 10^{-6}$ 数值松弛）；作者随后用 AlphaEvolve 的零松弛精确校验脚本复核，发现只需把每个圆半径统一微缩 $1\times 10^{-8}$ 即可严格满足精确几何约束，半径和仅从 `2.635983099011548` 降至 **`2.6359828390115476`**（相对降幅 $< 10^{-6}$），依然高于 AlphaEvolve 原文报告的 ~`2.6358`（见 `Figure 1` 右图）。
- 最终演化出的完整策略（`Listing 2`, p.28–30）融合了三大技巧：**（1）结构化几何先验初始化**（4 角 + 4 边中点 + 中心圆 + 内外双环黄金角螺旋 $\pi(3-\sqrt{5})$）；**（2）SLSQP 约束优化 + 模拟退火混合搜索**（250 轮 SA 迭代，每次以 `70%` 概率局部微调 2–6 个圆、以 `30%` 概率对内环或外环做全局旋转，再调 `maxiter=150` SLSQP 精修并按 Metropolis 准则接收）；**（3）停滞重加热（reheating）+ 终轮 `maxiter=1000` (`ftol=1e-9`) 精磨**。

![Table 1 编号红框标注](images/annotated/table1-circle-packing-config-boxes.png)

*Table 1（原文 Appendix B.1，p.21，红框标注版；[原图](images/table1-circle-packing-config.png)）：Circle Packing 任务完整超参配置表。*

对照红框 `[1]`–`[4]` 读出表内隐藏设定：
- **`[1]` 数据库与采样**：`Archive size = 40`、`Elite ratio = 0.3`、`Archive inspirations = 4`、`Top-k = 2`、`weighted (λ=10.0)`、`Number of islands = 2`，但注意 **`Migration rate = 0.0`（实际关闭了岛间迁移）**。
- **`[2]` 演化与新颖度**：`[diff, full, cross]` 概率 `[0.45, 0.45, 0.1]`、`Generations = 150`、`Max parallel jobs = 5`、`Code embed sim threshold = 0.95`（`text-embedding-3-small`），但注意 **`Max novelty attempts = None`（而下文 `Novelty models = [gpt-5-nano]`）**；开启 `ucb1`（探索系数 `1.0`）。
- **`[3]` 启用模型池**：5 个模型（`claude-sonnet-4`、`o4-mini`、`gpt-4.1-nano`、`gpt-4.1`、`gpt-4.1-mini`），`gemini-2.5-pro/flash` 与 `gpt-5` 均为 `×`。
- **`[4]` 辅助模型配置**：高温多样性采样 `[0.0, 0.5, 1.0]`、`Max tokens = 16,384`，Meta 总结与 Novelty 均由便宜的 `gpt-5-nano (T=0.0)` 承担。

---

### 3.2 AIME 数学推理 Agentic Scaffold 演化（Sec 4.2, App. B.2 & C.2）

**任务设定**：在 **AIME 2024**（30 道竞赛数学题）上，以极便宜的 **`gpt-4.1-nano`** 作为底层被测推理模型，限制每道题最多调用 **10 次 LLM**（`max_calls=10`），每次候选脚手架在全集 30 题上跑 **3 次独立评测取均值**，一共演化 `75` 代；演化结束后将最优脚手架冻结，零修改迁移到 **AIME 2023 / 2025** 与更强基座模型（`gpt-4.1-mini`、`gpt-4.1`、`o4-mini`）。

![Figure 6 编号红框标注](images/annotated/fig6-aime-scaffold-boxes.png)

*Figure 6（原文 p.7，红框标注版；[原图](images/fig6-aime-scaffold.png)）：AIME 数学推理 Agent 脚手架演化主结果（注意左子图横轴从左到右由 `10` 次递减至 `1` 次）。*

对照红框 `[1]`–`[3]` 拆解关键结论：
- **`[1]` 效率-精度帕累托前沿（左图）**：从单次调用起点 `initial_program`（`24.4%`）出发，经过 `two_stage_verification`（2 次，`~25.6%`）与 `multi_step_reflection_agent`（4 次，`~33.3%`），到 **`expert_ensemble_with_self_correction` 仅用 `7` 次 LLM 调用即达到全场最高 `34.4%`**，与耗尽近 10 次调用的 `systematic_error_detection`（`34.4%`）并列最高，在 `gpt-4.1-nano` 上胜过 `Majority@5`（`32.2%`）和 `Base Agent`（`24.4%`）。
- **`[2]` 跨年份迁移（中图，含重要反例）**：在 `2023` 年真题上，ShinkaEvolve 脚手架（`23.0%`）略胜 `Majority@5`（`21.8%`）与 `Base Agent`（`18.4%`）；**但在全新的 `2025` 年真题上，ShinkaEvolve 虽比 `Base Agent`（`11.1%`）大涨 `+8.9` 个百分点至 `20.0%`，却明显落后于简单的 `Majority@5`（`25.6%`，差 `5.6` 个百分点）**——这说明针对 `2024` 演化的复杂多角色审查工作流在新分布上存在泛化折扣。
- **`[3]` 跨基座模型迁移（右图，AIME 2024）**：将同一套为 `gpt-4.1-nano` 搜出的脚手架直接换装到更强模型，全部大幅涨分并明显击败 `Majority@5`——`gpt-4.1-mini` 从 `44.4% / 46.7%(Maj@5)` 升至 **`65.6%`**；`gpt-4.1` 从 `60.0% / 60.0%(Maj@5)` 升至 **`65.6%`**；`o4-mini` 从 `80.0% / 88.9%(Maj@5)` 冲至 **`94.4%`**。

![Figure 12: AIME Scaffold Discovery Trajectory](images/fig12-aime-trajectory.png)

*Figure 12（原文 Appendix B.2，p.22）：AIME 75 代演化轨迹与累计 API 成本。约第 10 个提案即在分数曲线上触及 `34.4%` 上界，整轮 75 代（串行 `Max parallel jobs=1`）总计 API 费用仅约 **`$6.1`**。*

![Table 2: AIME Hyperparameter Configuration](images/table2-aime-config.png)

*Table 2（原文 Appendix B.2，p.22）：AIME 脚手架演化超参表。关键细节：与方法叙事不同，该任务实际上 **`LLM dynamic selection = null`（Exploration coefficient = `0.0`，未开 UCB1 Bandit）**，只启用 `gemini-2.5-pro`、`claude-sonnet-4`、`o4-mini` 三个强模型生成脚手架，Meta 与 Novelty 均由 `gpt-4.1` 承担。*

**发现的三阶段架构内核（Sec 4.2, p.7 & Listing 3, p.31–32）**：
1. **Stage 1（3 次，T=0.7）**：三个差异化数学家角色独立解题——谨慎分步派（步步核验不跳步）、直觉模式派（找对称性与不变量）、CS 算法派（状态、转移与递推建模）；
2. **Stage 2（3 次，T=0.1）**：由强批判性（skeptical）审稿人逐一审查三份解，显式要求 **"Pattern Verification：若依赖归纳规律，必须带入多个新算例检验"**，发现漏洞则给出修正推理与新答案；
3. **Stage 3（1 次，T=0.0）**：期刊主编（Editor-in-Chief）汇总三组 `(Solution, Critique)` 裁决最可靠路线并重写规范终解；若正则抽取 `\boxed{...}` 失败，自动两级回退至「审查后答案多数投票 → 初版答案多数投票 → 兜底 `000`」。

---

### 3.3 ALE-Bench LITE AtCoder 组合优化（Sec 4.3, App. B.3 & C.3）

**任务设定**：在面向长程启发式算法工程的 **ALE-Bench LITE**（10 道 AtCoder 启发式竞赛题：`ahc008, 011, 015, 016, 024, 025, 026, 027, 039, 046`）上，直接以强基准 **ALE-Agent（Imajuku et al., 2025）找到的最佳 C++ 解**作为初始化种子，跑 **50 代**演化。演化适应度仅使用**公开测试用例（public test cases）**得分，结束后提交至**私有测试用例（private test set）**评测泛化。

![Figure 7: ALE-Bench Improvements and Private Scores](images/fig7-ale-bench.png)

*Figure 7（原文 p.8）：左图为 10 题私有集均分对比——在 `ALE-Agent Best`（`1879.3`）基础上，选 Public Top-1 提交达 **`1923.5`**（约 `+2.35%`，文中记为 `~2.3%`），取 Public Top-5 在 Private 上最好者为 `1927.9`（注：App. B.3 正文写 `1923.5 -> 1927.0`），全 50 个私有候选最优上限为 `1932.1`；右图为 10 道题目分项对比，`ahc039` 增幅最显著。*

![Table 3: ALE-Bench Hyperparameter Configuration](images/table3-ale-config.png)

*Table 3（原文 Appendix B.3，p.23）：ALE-Bench 超参配置表。关键细节：由于演化对象为长篇 C++ 竞技代码（如 `Listing 4/5` 长达十余页），本任务 **`Embedding model = None`、`Code embed sim threshold = None`、`Novelty models = None`**（即完全关闭了新颖度拒绝采样），而开启 `ucb1` 在 6 个前沿模型（`gemini-2.5-pro/flash`、`claude-sonnet-4`、`o4-mini`、`gpt-5`、`gpt-5-mini`）间调度。*

**典型机制改进与初始化依赖（Sec 4.3, p.8 & App. C.3）**：
- **`ahc039`（轴对齐多边形圈鲭鱼减沙丁鱼，AtCoder 模拟排名第 5 `2880` → 第 2 `3140`）**：在 ALE-Agent 的模拟退火 + kd-tree 基础上，为 kd-tree 节点增加了子树边界框与鱼数统计缓存，并设计 **"targeted edge move"** 启发式邻域算子——专门挑出被误分的鱼（例如多边形外的鲭鱼），贪心移动最近边将其纳入/剔除，大幅增强局部搜索方向性。
- **`ahc025`（天平称重均分物品）**：引入更快缓存与权重估计回退逻辑，并把纯模拟退火升级为「贪心重定位（best-of-K）+ 定向模拟退火」混合优化器。
- **诚实局限**：作者明确指出 ShinkaEvolve 的大多数有效修改在算法结构上仍贴近 `ALE-Agent` 初始解，存在一定程度过拟合初始框架的倾向，与人类顶尖选手相比仍有进一步提升空间。

---

### 3.4 MoE 负载均衡损失函数（LBL）自动发现（Sec 4.4, App. B.4 & C.4）

**任务设定**：针对现代 MoE（Top-$K$ 离散路由）普遍使用的 **Global-batch LBL**（Shazeer et al., 2017 / Qwen3 采用），在受限训练预算下先用小型 MoE 演化搜索更好 Loss，再放大到大 MoE 与更大 token 规模上检验泛化：

![Table 4: MoE Architectures and Training Setup](images/table4-moe-arch.png)

*Table 4（原文 Appendix B.4，p.24）：演化期 Small MoE（总参 `556M` / 激活 `82M`，注意表内第二行 `Model parameters` 漏印了 "Active"，`12` 层、`64` 专家每次激活 `8` 个、FineWeb 训 `2000` 步 / `2.10B` tokens、固定 $\lambda=0.01$）与评测期 Large MoE（总参 `2.7B` / 激活 `404M`，`16` 层、`64` 专家激活 `8` 个、FineWeb 训 `14,000` 步 / `29.36B` tokens、评测 $\lambda \in \{0.001, 0.01, 0.1\}$）完整架构与训练配置。*

演化适应度函数（Eq. 4–5, p.25）兼顾最后 10M token 的平均交叉熵损失 $L_{\text{CE}}$ 与路由不均衡度 $L_{\text{imb}} = \frac{1}{2}\sum_{i=1}^{N_E} |f_{\ell,i} - \frac{1}{N_E}|$，即最大化 $r = -(L_{\text{CE}} + L_{\text{imb}})$。

![Figure 8 编号红框标注](images/annotated/fig8-moe-lbl-boxes.png)

*Figure 8（原文 p.9，红框标注版；[原图](images/fig8-moe-lbl.png)）：Large MoE（2.7B/404M active，29.36B tokens）对比 Global-batch LBL 与 ShinkaEvolve 发现的 LBL。*

对照红框 `[1]`–`[3]` 拆解主要发现（并结合附录 `Figure 13–14`）：
- **`[1]` 7 项下游推理基准平均准确率（左图）**：在 CommonSenseQA、HellaSwag、OpenBookQA、PIQA、SIQA、WinoGrande、ARC（大数据集截断 1000 题）上，相同误路由率（missrouted token fraction）下 ShinkaEvolve LBL 全面领先 Global-batch LBL，且正则系数 $\lambda$ 越大（误路由率越低）相对优势越明显（参考 `Figure 14` 左：$\lambda=0.001$ 时约 `0.3701 vs 0.3670`；$\lambda=0.01$ 时约 `0.3683 vs 0.3620`；$\lambda=0.1$ 时约 `0.3658 vs 0.3567`）。
- **`[2]` 最终困惑度 Perplexity（中图，越低越好）**：在三个 $\lambda$ 下 ShinkaEvolve LBL 的困惑度–均衡帕累托前沿整体下移（$\lambda=0.1$ 时约 `1.4519 vs 1.4545`；$\lambda=0.01$ 时约 `1.4407 vs 1.4435`；$\lambda=0.001$ 时约 `1.4378 vs 1.4382`）。
- **`[3]` 梯度作用机理对比（右图，双专家模型）**：当某个主导专家吃掉过高比例的 token（如 $>0.68$）使另一专家跌破使用下限时，新正则项激活，提供最高达 **~`12%`** 的额外梯度推力把流量拉回冷门专家；而在均衡点 `0.5–0.68` 区间梯度差几乎为 `0`，避免干扰正常专家特化。

![Figure 13: LBL Loss Comparison](images/fig13-moe-loss-curve.png)

*Figure 13（原文 Appendix B.4，p.26）：双专家场景下辅助损失函数值对比——当 Expert 1 token 占比超过约 `0.68` 时，ShinkaEvolve LBL 相对 Global-batch LBL 开始显现正增幅（虚线 $\Delta\%$ 最高约 `2.4%`）。*

![Figure 14: MoE LBL Additional Results](images/fig14-moe-lambda-sweep.png)

*Figure 14（原文 Appendix B.4，p.26）：按正则化系数 $\lambda \in \{0.001, 0.01, 0.1\}$ 展开的三面板补充图（平均推理准确率、FineWeb 困惑度、FineWeb 误路由率；注：右子图纵轴打印为 `1.005–1.035` 且横轴由小到大并未反序，系原图排版笔误，实际净误路由增量对应 Figure 8 的 `0.004–0.034`）。*

![Table 5: MoE Hyperparameter Configuration](images/table5-moe-config.png)

*Table 5（原文 Appendix B.4，p.27）：MoE LBL 演化超参表。因单次 556M 预训练开销大，演化仅允许 `[diff, full]` 无交叉，在 `gemini-2.5-pro`、`claude-sonnet-4`、`gpt-4.1` 三模型上跑 `ucb1`（`Meta/Novelty` 用 `gpt-4.1`）。注：正文 p.9 与 B.4 p.25 写运行了 `30` 次迭代，而本表写 `Generations = 20`。*

**发现的新损失函数 Eq. (1)/(6) 与 `Listing 6` 源码实核（p.10, p.26 & p.52）**：
- 原文 Eq. (1) / Eq. (6) 写出的公式为：
  $$L_{\text{LBL}} = \underbrace{N_E \cdot \frac{1}{L}\sum_{\ell=1}^{L}\sum_{i=1}^{N_E} f_{\ell,i} P_{\ell,i}}_{\text{Global-batch LBL}} + \underbrace{\frac{0.1}{L}\sum_{\ell=1}^{L} s(P_\ell) \sum_{i=1}^{N_E} \max(0, \tau - f_{\ell,i})}_{\text{ShinkaEvolve 新正则项}}$$
  其中层路由熵缩放系数为：
  $$s(P_\ell) = 0.5 + \left(1 - \frac{H(P_\ell)}{\log N_E}\right) = 1.5 - \frac{H(P_\ell)}{\log N_E} \in [0.5, 1.5]$$
  - **机制意义**：原始 $f_{\ell,i} P_{\ell,i}$ 点积可能出现"少数专家几乎被饿死（死专家）、但整体点积依然看起来还行"的盲区。新正则项（1）给每个专家设了一个软使用率地板 $\tau$，只惩罚跌破地板的欠利用专家、一旦跨过地板就平滑归零；（2）当整层路由分布越集中（熵 $H(P_\ell)$ 越低）时，$s(P_\ell)$ 最高把惩罚放大到 `1.5×`，而在路由本来就均匀的层缩至 `0.5×` 轻度介入。
- **重要源码对照发现（Listing 6, p.52）**：正文 Eq. (1) 与 Eq. (6) 印刷 $\tau = 0.064 / N_E$（当 $N_E=64$ 时为 `0.001`），但附录 C.4 给出的实际演化 PyTorch 代码 `Listing 6` 第 4181 行写的是：
  ```python
  min_threshold = 0.01 * (64.0 / num_experts)  # 即 0.64 / N_E，当 N_E=64 时为 0.01
  ```
  并且用双专家 $N_E=2$ 验算可见：`0.64 / 2 = 0.32`，`1 - 0.32 = 0.68`——**精准吻合 `Figure 8 (right)` 与 `Figure 13` 中新正则项恰好在 Expert 1 占比达到 `0.68` 时才突然开启的拐点**（若为 `0.064/2 = 0.032`，拐点应在 `0.968`）。这说明 `0.064/N_E` 系论文排版漏了一个小数位，`0.64/N_E`（约为均匀负载 $1/N_E$ 的 $64\%$）才是真实生效的阈值；同时源码里对 `avg_sel` 跨 `top_k` 求和后再对专家维做归一化 `avg_sel_norm`（使 $\sum_i f_{\ell,i}=1$）。

---

## 4. 消融实验与成本汇总（Sec 5）

作者在 Circle Packing（150 次被评估提案）上对三大核心创新分别做了单变量消融（Sec 5, p.10–11）：

![Figure 9 编号红框标注](images/annotated/fig9-ablations-boxes.png)

*Figure 9（原文 p.10，红框标注版；[原图](images/fig9-ablations.png)）：Circle Packing 150 提案下的三组核心组件消融曲线。*

对照红框 `[1]`–`[3]` 解读消融结论：
- **`[1]` 父代采样策略（左图）**：`Novelty Weighted`（绿线，终值最高 ~`2.63+`）> `Hill Climbing`（橙线，早期冲最快但早熟停滞在 ~`2.57`）> `Best-of-N`（蓝线，始终从初始程序变异，早早卡在 `2.45`）。印证"按性能与后代衰减平衡"能防止过早坍缩到局部最优。
- **`[2]` 多模型集成与 Bandit 调度（中图）**：`+ Bandit Prioritization`（绿线，约 45 次左右即跨上 `2.60` 并稳步升至 ~`2.63+`）> 均匀采样 `LLM Model Ensemble`（橙线，最终追近 ~`2.61`）>> `Single LLM Model`（仅用 `GPT-5-nano`，卡在 ~`2.43`）。注意：单靠混合模型池本身已经贡献了从 `2.43` 到 `2.61` 的最大一截跃迁，Bandit 进一步加速了前期收敛并拉高终值。
- **`[3]` 代码新颖度拒绝采样（右图）**：`+ LLM-Novelty-Judge`（绿线，~`2.63+`）> 仅靠嵌入余弦阈值 `Threshold Rejection`（橙线，停在 ~`2.56`）> `No Rejection`（蓝线，停在 ~`2.47`）。*注：正文 p.11 书面总结称 `LLM-as-a-novelty-judge` 仅提供 "marginal improvements"（微弱提升），但按曲线图像素读数看，绿线（~2.63）相对橙线（~2.56）存在约 `0.07` 的可见差距，更合理的理解是作者结合多轮或开销考量认为纯阈值已足够性价比高、且在 `Table 1` 中将 `Max novelty attempts` 设为 `None`。*

**各实验显式披露的预算与 API 费用汇总**：
- **Circle Packing（OpenEvolve $10^{-6}$ 松弛校验，150 提案）**：累计 API 费用约 **`$12.6–$12.7`**（`Figure 5` 左图橙虚线）；
- **Circle Packing（AlphaEvolve 精确校验 + 异步队列，~500 提案）**：累计 API 费用约 **`$42–$43`**（`Figure 11` 橙虚线）；
- **AIME 2024 脚手架（`gpt-4.1-nano` 为底层推理器，75 提案）**：累计 API 费用约 **`$6.1`**（`Figure 12` 橙虚线）；
- **ALE-Bench 与 MoE LBL**：原文未披露总 API 美元费用及 MoE 预训练（556M × 20–30 次 × 2.1B tokens + 2.7B × 6 次 × 29.36B tokens）所消耗的 GPU 小时数。

---

## 5. 局限与读者批判

### 作者写明的局限（Sec 6, p.11 & App. A–B）

1. **超参与探索-利用配比固定**：当前实现采用人工预先设定的固定配置（如固定 $\lambda$、固定补丁比例），缺乏在演化过程中按领域特征自动调节探索与利用权衡的能力；
2. **高度依赖人工任务定义与可量化评估器**：目标函数、约束校验器与初始骨架仍需人类专家手写，且框架受限于具备明确数值目标的问题；
3. **API 经济门槛与潜在演化局限**：大规模调用前沿商业模型仍存在费用门槛；App. A 指出全异步会引发 "off-archiveness" 效率下降，Sec 4.3 指出 ALE-Bench 上容易局限于初始化算法框架附近做工程优化，App. B.4 也注明 MoE 训练与评测模型结构相近、token 预算有限。

### 读的时候要留意的地方（阅读分析，不是原文说法）

1. **"150 次样本打破 AlphaEvolve"的对比口径与公平性边界**：
   - **松弛校验器红利**：拿到 `150` 次亮眼数字的主实验用的是 OpenEvolve 允许 $10^{-6}$ 误差的松弛校验脚本；当切回 AlphaEvolve 零松弛精确校验脚本 + 异步管线时，样本数立刻升至 **~`500` 次**、成本升至 **~`$42–$43`**（超过 3 倍）。虽然作者证明了"先用松弛代理演化、最后将半径统一缩减 $10^{-8}$ 转成精确可行解"在圆堆叠上是成立的（`2.6359828`），但这属于特定几何问题的可平滑修补性，并非所有任务都能无损迁移（例如精确离散组合或硬件验证）。
   - **被评估次数 ≠ LLM 总调用次数**：`150` 是指通过了补丁校验和两级新颖度过滤、真正进入 `evaluate()` 的提案数；被 Reflexion 重采样和 Novelty Judge 拒掉的 LLM 请求不计入这 `150` 次横轴，真正省的是**昂贵评估器执行次数**而非零开销。
   - **缺少非演化对照与多种子统计**：图 1 将不知具体采样数的 `AlphaEvolve` 画成了一条横线；单任务（如圆堆叠）的收敛曲线未报告多随机种子均值与方差区间，也未对比专精的数值全局优化器或测试时强化学习（如后续 [TTT-Discover](../%5BArxiv%202601.16175%5D%20TTT-Discover%20%28Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/) 针对单题直接用 LoRA 做 Test-Time RL）基线。
2. **三大机制在四个主任务上其实"各有开关"，并非统一默认配置**：
   细读 Appendix B 的 Tables 1–3 & 5 会发现：
   - **Circle Packing（Table 1）** 设了 `Migration rate = 0.0`（实际关闭岛间迁移）与 `Max novelty attempts = None`；
   - **AIME（Table 2）** 设了 `LLM dynamic selection = null`（实际**关闭了 UCB1 Bandit**）；
   - **ALE-Bench（Table 3）** 设了 `Embedding model = None, Novelty models = None`（实际**关闭了新颖度拒绝采样**）；
   - **MoE（Table 5）** 删掉了 `cross` 交叉算子，且模型池每任务手选不同子集。
   这说明作者针对不同任务特点做了相当细致的工程特调，实际开箱使用时不能想当然地认为一套默认配置就能通吃所有领域。
3. **AIME 与 ALE-Bench 的数据集切分与泛化细节**：
   - AIME 演化直接在 **AIME 2024 全部 30 题**上跑了 75 代（未在 2024 内部划分演化/留出集）；迁移到完全未见的 **AIME 2025** 时，ShinkaEvolve 仅得 **`20.0%`**，显著低于同呼叫预算更省的简单基线 **`Majority@5`（`25.6%`）**，文中文字却将其概括为 "larger gains on 2025 problems indicate successful generalization"，略显报喜不报忧（对 `Base Agent` 确实涨了，但没提输给 `Majority@5`）。
   - ALE-Bench 依赖强种子 `ALE-Agent` 起步，且在公开集优化后部分题目（如 `ahc025`）的增益幅度温和。
4. **几处排版与文本-图表不一致核查（供复现避坑）**：
   - **MoE $\tau$ 公式 vs 源码差 10 倍**：Eq. (1)/(6) 印刷 $\tau = 0.064/N_E$，而 `Listing 6` 实码为 `0.01 * (64.0 / num_experts)`（$=0.64/N_E$），`Figure 8` 右图与 `Figure 13` 的 `0.68` 拐点印证了实码 `0.64/N_E` 才是真值；
   - **MoE 演化代数**：Sec 4.4 / App. B.4 正文写 `30` 次迭代，`Table 5` 写 `Generations = 20`；
   - **ALE-Bench Top-5 均分**：App. B.3 正文写 `1927.0`，`Figure 7` 柱顶标签为 `1927.9`；
   - **`Table 4` 与 `Figure 14` 标签笔误**：`Table 4` 第二行漏印 `Active`，`Figure 14` 右子图纵轴显示 `1.005–1.035` 且横轴未反序却仍标 `inverted`。

---

## 6. 与 Agent 主线的关系

在 [Agent/RSI](../README.md) 路线图中，ShinkaEvolve 处于**「代码/算法演化谱系」从高成本闭源范式迈向高样本效率开源工程落地的关键节点**：

| 关联论文 | 与 ShinkaEvolve 的关系与差异 |
|---|---|
| [FunSearch](../%5BNature%202024%5D%20FunSearch%20%28DeepMind%29%20%E2%AD%90/)（Nature 2024） | 奠定"LLM 搜程序 + 多岛隔离 + 保护岛内最优不迁移"范式；ShinkaEvolve 直接继承其岛屿精英保护机制，并从单函数扩展至多模块演化 |
| [AlphaEvolve](../%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/)（arXiv 2506.13131） | 本文最直接对标的前作：沿用 `# EVOLVE-BLOCK` 边界与 `SEARCH/REPLACE` diff 变异，但在闭源且需大量采样的基础上，开源并引入 Sigmoid-Offspring 父代采样、两级新颖度拒绝采样与非平稳 UCB1 多模型 Bandit，将 $n=26$ 圆堆叠压缩到 150 次评估级 |
| [DGM](../%5BArxiv%202505.22954%5D%20DGM%20%28Sakana%20AI%29%20%E2%AD%90/)（arXiv 2505.22954） | 同一团队成员参与；ShinkaEvolve 的加权父代采样公式（Sigmoid 性能项 × $1/(1+N(P_i))$ 后代衰减）直接受 DGM 启发；区别在于 DGM 演化 Agent 自身源码实现递归自修改，ShinkaEvolve 聚焦高效优化外部目标程序 |
| [TTT-Discover](../%5BArxiv%202601.16175%5D%20TTT-Discover%20%28Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/)（arXiv 2601.16175） | “免改权重开源程序演化” vs “测试时改权重强化学习”的直接对照：ShinkaEvolve 用冻结闭源前沿模型集合 + UCB1/拒绝采样追求少次评估突破；TTT-Discover 用开源权重 `gpt-oss-120b` + `LoRA` 在单题可验证环境里做熵效用 $J_\beta$ 与 `max`-`PUCT` 状态复用搜索，同样打到 AtCoder `ahc039` 等科学/算法难题 |
| [Google-ERA](../%5BNature%202026%5D%20Google-ERA%20%28DeepMind-Harvard-MIT%29%20%E2%9C%85%E2%AD%90/)（*Nature* 2026） | 同样探索高性价比开源科学代码搜索：Google-ERA 舍弃多岛复杂超参，用极简 RankScore Flat UCB（`futs.py`）+ 文献脱名摘要与概念空间两两重组，把演化从闭式数学拓展到单细胞、流行病学与时序等实证科学软件 |
| [ArchAgent v2](../%5BArxiv%202608.09874%5D%20ArchAgent-v2%20%28DeepMind-Berkeley%29%20%E2%9C%85%E2%AD%90/)（arXiv 2608.09874） | AlphaEvolve 谱系向重型硬件微架构仿真（三级片上数据预取器）的延伸：当单次评估长达半天且有硬物理容量墙时，靠前置尺寸拦截门禁 + 级联分治协同与跨岛谱系摘要解决高代价耦合搜索 |
| [Hyperagents (DGM-H)](../%5BArxiv%202603.19461%5D%20Hyperagents%20%28Meta%29%20%E2%AD%90/)（arXiv 2603.19461） | 把任务 Agent 与元修改器一起纳入可编辑代码循环，正对应 ShinkaEvolve Sec 6 "Future Directions" 展望的自我指涉元学习方向 |
| [GEPA](../%5BICLR%202026%20Oral%5D%20GEPA%20%28Berkeley-Stanford-MIT%29%20%E2%AD%90/)（ICLR 2026 Oral） | 同届 ICLR 2026 高样本效率代表：GEPA 侧重在无数值目标或复杂多模块系统里靠完整执行轨迹自然语言反思 + 逐题帕累托合并改写 Prompt/指令；ShinkaEvolve 侧重有硬验证器的可执行代码搜索 |
| [Meta-Harness](../%5BArxiv%202603.28052%5D%20Meta-Harness%20%28Stanford%29%20%E2%AD%90/) / [RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/) / [SIM](../%5BArxiv%202611.18856%5D%20SIM%20%28Google%20Cloud-DeepMind%29%20%E2%9C%85%E2%AD%90/) | Agent Harness 自进化后继谱系：ShinkaEvolve 4.2 节用代码演化框架搜索出 AIME 脚手架是一次成功示范；后续 `Meta-Harness`、`RRSI` 与 `SIM` 则针对"长程轨迹全量检索、Harness 膨胀与过拟合正则化、跨模型/跨数据迁移记忆"做了系统深化 |

---

## BibTeX

以下提供 **ICLR 2026 正式会议引用**（经 [ICLR 2026 官方 Poster 页面 `10007692`](https://iclr.cc/virtual/2026/poster/10007692) 与 [OpenReview `lKEdGCoDNC`](https://openreview.net/forum?id=lKEdGCoDNC) 核实）及 **arXiv 官方预印本引用**（与 `SakanaAI/ShinkaEvolve` 仓库推荐格式一致）：

```bibtex
@inproceedings{lange2026shinkaevolve,
  title={ShinkaEvolve: Towards Open-Ended and Sample-Efficient Program Evolution},
  author={Lange, Robert Tjarko and Imajuku, Yuki and Cetin, Edoardo},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026},
  url={https://openreview.net/forum?id=lKEdGCoDNC},
  eprint={2509.19349},
  archivePrefix={arXiv}
}

@article{lange2025shinka,
  title={ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution},
  author={Lange, Robert Tjarko and Imajuku, Yuki and Cetin, Edoardo},
  journal={arXiv preprint arXiv:2509.19349},
  year={2025},
  url={https://arxiv.org/abs/2509.19349}
}
```
