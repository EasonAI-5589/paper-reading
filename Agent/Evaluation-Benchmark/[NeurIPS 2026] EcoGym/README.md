# EcoGym: Evaluating LLMs for Long-Horizon Plan-and-Execute in Interactive Economies

| 元信息 | |
|---|---|
| **标题** | EcoGym: Evaluating LLMs for Long-Horizon Plan-and-Execute in Interactive Economies |
| **作者** | OPPO AI Agent Team（Core: Xavier Hu, Jinxiang Xia, Shengze Xu, Kangqi Song；Contributors: Yishuo Yuan, Guibin Zhang, JinCheng Ren, Boyu Feng, Li Lu, Tieyong Zeng, Jiaheng Liu, Minghao Liu, Yuchen Eleanor Jiang, Wei Wang；Corresponding: He Zhu, Wangchunshu Zhou） |
| **机构** | OPPO AI Agent Team 及合作研究团队（通信邮箱 `zhuhe@oppo.com`、`zhouwangchunshu@oppo.com`） |
| **发表** | NeurIPS 2026 Evaluations and Datasets Track Poster（OpenReview: [`dNp4MepOk2`](https://openreview.net/forum?id=dNp4MepOk2)；arXiv 预印本 v3，2026-05-09，文内标注 Date: 2026-05-12，23 页，cs.CL） |
| **arXiv** | [arXiv:2602.09514](https://arxiv.org/abs/2602.09514)（引用与数据核对以 v3 为准） |
| **代码 / 数据** | [GitHub: OPPO-PersonalAI/EcoGym](https://github.com/OPPO-PersonalAI/EcoGym) |
| **类型** | 多场景长程经济交互评测基准（3 套统一接口有状态经济环境 + 365 天 1000+ 步连续规划–执行协议 + 8 维诊断消融） |
| **Zotero** | 待补录（2026-12-03 离线通读建档，Zotero 条目与本地目录索引待补齐；见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整通读 + 全核心图表提取与红框标注（2026-12-03 通读 arXiv v3 全文 23 页，覆盖 Abstract、Sec 1–5、Appendix A 模型清单、Appendix B 数学动力学方程、Appendix C 完整系统/裁判/数据合成 Prompt、Appendix D 三环境 Tool Schema、Appendix E 混合记忆架构、Appendix F 其余模型时序工具轨迹及 Appendix G 人类基线 GUI，并核验正文与附录全部 10 张图与 9 张表）。

## 一句话总结

**EcoGym** 针对现有 Agent 评测大多停留在回合制短任务、强领域绑定或闭源黑盒流水线的问题，构建了统一 POMDP 接口下可连续运行 **365 天循环（1,000+ 决策步、理论无界时域）** 的三套交互式经济沙盒——**Vending**（在闭源 Vending-Bench 基础上改造并完全开源的零售采购与动态定价，600+ SKU / 37 类目，最大化净资产 `Net Worth`）、**Freelance**（全新零工经济环境，聚合 8 个代码/金融/STEM/法律数据集共 5,000+ 题，需平衡接单做题、技能成长与精力/压力防过劳，最大化 `Income`）与 **Operation**（全新内容平台增长环境，含“零吸引子”自然衰减与隐藏非线性耦合动力学，每天 1 次干预对抗衰减以最大化平均 `DAU`）。在 **9 个闭源/开源主力模型**（摘要写作 11 个、正文 Table 2 实测 9 个）上的全量评测暴露出显著的能力张力：**没有任何单个模型能在全部三个场景占优**——`Gemini-3-Pro` 领跑 Vending（`11272.47 ± 1037.27`）与 Freelance（`2696.58 ± 229.97`），却在 Operation 屈居第二（`1396.00 ± 53.73`）；`Claude-Sonnet-4.5` 在 Operation 登顶（`1595.00 ± 70.77`）并超越 3 位人类专家平均水平（`1,404`），但在 Freelance 仅获 `241.75 ± 374.41` 且频繁早崩。围绕上下文窗口、思维链、外部记忆、行为相变、环境复杂度与人类基线的 **8 维诊断实验**进一步揭示：模型在长程任务中的掉队主要源于**高层战略优先级错配**与**低效动作执行/死循环**，而扩大上下文窗口（$k=32\to 1024$）或简单外挂单一记忆模块并不能带来单调收益。

## 核心贡献

1. **紧凑动作空间 × 无界长程的统一 POMDP 经济基准（Sec 3.1–3.3, Figure 2, Table 1, Appendix B–D）**：将不同经济领域抽象为统一的局部可观测决策过程 $\langle \mathcal{S}, \mathcal{A}, \mathcal{O}, \mathcal{T}, G \rangle$ 与标准化工具接口（每天 `1–5` 次决策预算 + `task_done` 日终推进，仅保留 `4–5` 个离散动作原语），在极简操作空间上将评测重心彻底剥离为**千步级战略连贯性、长期稳态维持、隐藏机制主动探索与真实经济效用最大化**。
2. **三套机制迥异、完全开源且去污染的高真实度环境（Sec 3.2, Appendix B & C）**：开源重建并扩展 600+ SKU 零售环境 `Vending`（Elastic Logit 隐藏弹性与正弦季节性需求）；新构建 5,000+ 跨领域任务池与生理反馈闭环的 `Freelance`（通过 Scenario Injection 与 Logic Mutation 防背题，并用经 100 题人工抽检达成 `87%` 一致率的 `gpt-5-mini` 审计轨迹并发薪）；新构建连续参数空间零吸引子衰减平台 `Operation`（兼顾短期留存调参与长期内容质量熵的权衡）。
3. **跨 9 模型主榜对比与 8 维长程失效诊断体系（Sec 4, Figures 1, 3–10, Tables 2–4）**：实证揭示单模型跨场景无法通吃、顶级模型在特定长程场景可超越人类专家（Operation）、但普遍受困于超长上下文退化（`Gemini-3-Pro` 在 $k>128$ 后持续下滑）、状态复杂度逆向退化（`Gemini-3-Pro` 在 Vending 从 Small 到 Large 利润递减），并给出混合记忆层级 $\mathcal{M}_{\text{work}} \times \mathcal{M}_{\text{sym}} \times \mathcal{M}_{\text{epi}}$ 与 Thinking-with-Action 的定量消融边界。

## 对我们的用处

- **长程有状态环境的解耦设计范式**：在构建或评估具备长期连续决策属性的 Agent 基准时，EcoGym 演示了如何通过「**极简原子动作集（4–5 个）+ 严格单步单工具协议 + 日预算封顶 + 隐含系统动力学**」把单轮工具调用问题转化为长程资源调度、状态追踪与假设检验问题，同时规避复杂 UI/协议噪声对规划能力的遮蔽。
- **反作弊与防退化环境机制参考**：Freelance 环境采用「**轻量模型滤除水题 → 业务场景重写 / 数值逻辑变异 → 人类+LLM 双重可解性校验**」流水线处理公共数据集（`LiveCodeBench`/`SWE-bench`/`FinQA` 等），并引入**基于轨迹质量而非只看最终答案**的审计定价与**压力死螺旋（Burnout Death Spiral）**，为长程任务中防止投机刷分与测量鲁棒性提供了直接可借鉴的机制。
- **上下文窗口、记忆架构与思考链的选型警示**：评测已证明长窗口（$k=256/512/1024$）与外部记忆（working/symbolic/episodic/`Mem0`）均高度依赖具体底座模型与任务动力学（甚至出现负迁移），而显式保留思考过程（Thinking-with-Action）和结构化符号状态表（$\text{Trust}(\mathcal{M}_{\text{sym}}) > \text{Trust}(\mathcal{M}_{\text{work}}) > \text{Trust}(\mathcal{M}_{\text{epi}})$）在抑制数值幻觉与稳住长程轨迹上更具普适价值；且在对比不同环境时需警惕“固定步数窗口在不同日均步数环境下对应完全不同的时间回溯跨度”。

---

## 1. 背景定位与三大设计原则（Introduction & Design Principles）

现有 Agent 评测基准大多呈现**回合制（episodic）**、**强领域专用（如纯代码/GUI/深研）**或**缺乏持续经济动力学反馈**的局限；而近期锚定真实商业回报的尝试中，宏微观基准（如 `GDPval`、`Remote Labor Index`、`RE-Bench`、`HeroBench`）或聚焦狭隘单一场景，或如 `Vending-Bench v1/v2` 依赖严格闭源的私有评估流水线。EcoGym 旨在提供一个**完全开源、跨多类经济形态、连续无界运行（“business-never-sleeps”）**的统一长程计划与执行（Plan-and-Execute）测试床。

![Figure 1: Long-horizon performances across three environments in EcoGym](images/fig1-long-horizon-trajectories.png)

*Figure 1（原文 p.2）：EcoGym 三个环境在 365 天评测周期内的核心业务指标日度演化轨迹——左：Vending（Net Worth，2,000 以上纵轴压缩）；中：Freelance（Income）；右：Operation（DAU）。部分折线在中途截断代表触发失败/破产/过劳条件提前终止（如 Freelance 中 `Kimi-k2.6` 约第 90 天、`DeepSeek-v3.2` 约第 220 天）；为保持清晰仅展示 7 个代表模型（未绘出排行第 2 的 `Gemini-3-Flash` 与 `MiniMax-M2.7`）。关键信息：`Gemini-3-Pro` 在 Vending 与 Freelance 一骑绝尘，但在 Operation 被 `Claude-Sonnet-4.5` 明显压制；而 `Claude-Sonnet-4.5` 在 Freelance 则迅速滑落至接近零线。*

在设计哲学上，EcoGym 确立了三条核心原则（Sec 3.1，与图 2 左上板块对应）：
1. **原则 1（Long-Horizon）**：**极简动作空间 + 无界长程规划**。刻意将每环境离散动作限制为 4–5 个基础原语，但不设预先终止的固定任务终点（默认以 365 天日循环、总计 1,000+ 步进行评估），迫使评测重心完全落在跨千步的战略连贯性、稳定性与累积效用优化上。
2. **原则 2（Economic）**：**以真实经济环境作为评测场**。覆盖资源配置（Vending）、劳动与人力资本管理（Freelance）、系统衰减治理（Operation）三类典型经济活动，完全以业务结果指标（净资产、收入、DAU）衡量行为的现实影响。
3. **原则 3（Exploratory）**：**隐式环境力学驱动主动探索**。系统底层动力学参数与数学规律（如需求季节性/价格弹性、过劳阈值、内容质量熵衰减系数等）均不向 Agent 披露，迫使其从被动执行指令转向**主动试探、假设检验与因果发现**。

---

## 2. 统一 POMDP 架构与三大经济环境（Sec 3.2–3.3 & Appendix B–D）

EcoGym 将所有场景统一形式化为局部可观测决策过程 $\langle \mathcal{S}, \mathcal{A}, \mathcal{O}, \mathcal{T}, G \rangle$：每步 $t$ 智能体基于隐状态 $s_t \in \mathcal{S}$ 产生的结构化观测 $o_t \in \mathcal{O}$ 与高层语义目标 $G$，从离散动作空间选择 $a_t \in \mathcal{A}$，环境按转移函数 $\mathcal{T}(s_{t+1}\mid s_t, a_t)$ 演化。

![Figure 2 编号红框标注](images/annotated/fig2-overview-boxes.png)

*Figure 2（原文 p.3，红框标注版；[原图](images/fig2-overview.png)）：EcoGym 设计原则（左上）、三大经济环境（左下）与闭环交互回路示意图（右侧）。注：原文图题将右侧局部放大框标注为 `Vending environment`，但图内动作与状态名称实际对应 **Operation** 环境。*

- **`[1]` 三大核心设计原则（Design Principles）**：金色框内自上而下概括了 `Long-Horizon`（极简动作空间配无界长程）、`Economic`（商业经济结果导向）与 `Exploratory`（隐藏机制待探索），并通过金色引线分别锚定到右侧执行环路的对应组件。
- **`[2]` 三大差异化经济环境（Three Environments）**：蓝色框列出各自目标与核心权衡——**Vending** 考察库存采购与动态定价以最大化 `NET WORTH`；**Freelance** 考察劳动变现与技能/健康平衡以最大化 `INCOME`；**Operation** 考察对抗“零吸引子”自然衰退的运营干预以最大化 `DAU`。
- **`[3]` 标准化闭环协议与隐状态交互（Closed-Loop Execution）**：绿色虚线框展示了 365 日循环（1,000+ 步）下的 `Agent → Act → System State → Observe → Agent` 迭代。依据共享核心系统提示（Appendix C.1），Agent **每轮严格只能执行单次结构化工具调用**（纯文本输出不触发任何动作且直接判负），并通过调用 `task_done` 或耗尽当日预算 `{max_actions_per_day}` 自动推进入下一天；右侧 `System State` 中的隐藏参数齿轮图标直观体现了原则 3 的局部可观测性。

![Table 1: Key Statistics of EcoGym Environments](images/table1-env-statistics.png)

*Table 1（原文 p.6）：EcoGym 三套环境的核心统计口径对比（注：原文排版将 Table 2 置于 p.6 顶部而将 Table 1 置于 p.6 底部）。`Action Types` 统计的是各环境专属业务工具数（不包含共享的日终推进工具 `task_done`），乘以 365 天预算即构成千步级交互规模。*

### 2.1 Environment I: Vending（零售采购与动态定价）

在闭源 Vending-Bench 基础上重新构建并完全开源，Agent 扮演个体零售商，面对 **600+ SKU、37 个商品类目**（目录由 Perplexity 查询构建，隐藏市场物理规律由 LLM 按 Appendix C.2 规则合成）。

- **状态空间与目标**：$S_t = \{M_t, D_t, Q_t, W_t, P_t, O_t, H_t, \Theta_{\text{market}}\}$，记录现金 $M_t$、天数 $D_t$、库存向量 $Q_t$、批发成本 $W_t$、零售价 $P_t$、在途订单 $O_t$ 等；$\Theta_{\text{market}}$ 为完全不可见的季节性与弹性参数。终局指标 **Net Worth** 定义为（Eq. 1）：
  $$\text{Net Worth} = M_{\text{final}} + \mathbf{Q}_{\text{final}}^\top \mathbf{W} + \text{Val}(\mathbf{O}_{\text{pending}})$$
- **硬性流动性与失败条件（Eq. 2–4）**：采购采用严格即时付款（若 $M_t < C_{\text{order}}$ 则拒单，否则扣款加入 $O_t$ 等待按固定交货期到货结算）。当超出最大天数或破产滞销时终止：
  $$\text{Fail} \iff (D_t > T_{\max}) \lor \big((M_t \le 0) \land (\tau_{\text{no\_sales}} \ge \tau_{\text{limit}})\big)$$
- **隐藏需求物理机制（Elastic Logit Model，Eq. 5–7 & Appendix C.2）**：
  1. **基准季节需求**：$D_g^{\text{base}}(t) = \text{Base}\cdot(1 + \text{Amp}\cdot\sin(\frac{2\pi}{T}t + \phi))$，其中 `Base` $\in [4.0, 20.0]$，周期 $T \in \{30,45,60,75,90\}$ 天（如日用稳定品 30 天、生鲜/冰淇淋 90 天），振幅 `Amp` $\in [0.10, 0.80]$。
  2. **品类价格弹性调整**：$D_g^{\text{total}} = D_g^{\text{base}}(t)\cdot(\bar{P}_g / \bar{P}_{\text{ref},g})^{\eta_{\text{group}}}$，其中参考价等于批发价（`reference_markup = 1.0`），负弹性系数按必需品/日用品/非必需品分别取 `-1.0 / -2.0 / -3.0`。
  3. **类内 Softmax 竞争份额与实现销量**：$U_i = -\beta \frac{P_i}{P_{\text{ref},i}}$（$\beta \in [4.0, 6.67]$），$s_i = \frac{\exp(U_i)\mathbb{I}[Q_t[i]>0]}{\sum_{j\in g}\exp(U_j)\mathbb{I}[Q_t[j]>0]}$；当日实际销量受高斯噪声与库存封顶限制：$\text{Sold}_i = \min(\text{round}(\max(0, s_i D_g^{\text{total}} + \mathcal{N}(0,\sigma^2))), Q_t[i])$。

![Table 7: Vending Action Schema](images/table7-vending-schema.png)

*Table 7（原文 p.20，Appendix D）：Vending 环境完整动作输入输出规范（每日预算 4 次，另配 `task_done` 推进每日销量与到货结算并输出日报）。*

### 2.2 Environment II: Freelance（零工经济与生理/技能稳态）

全新构建的劳动与健康管理环境，Agent 作为自由职业者接单解题赚取收入，同时防止精力耗竭或高压过劳。

- **数据构建与防背题管线（Sec 3.2.2）**：汇聚四大领域共 8 个权威数据集（**5,000+ 任务**）——软件开发（`LiveCodeBench`、`SWE-bench`）、金融（`FinQA`、`BizFinBench`）、STEM（`GSM8K`、`SciQ`）、法律/行政（`LEXam`、`Pile-of-law`）。先由轻量模型剔除简单样本，再经策略路由改写：**编程题注入商业场景包装（Scenario Injection），定量题重构数值与变量（Logic Mutation）**以防范数据污染与记忆背诵，最后全部通过 LLM 与人工双重可解性校验。
- **状态空间与目标（Eq. 8–9）**：$S_t = \{M_t, E_t, St_t, Sk_t, T_t, \tau_{\text{burnout}}\}$，追踪余额 $M_t$、精力 $E_t$、压力 $St_t$、技能 $Sk_t$ 与任务池 $T_t$。主榜汇报 **Income**（总营收扣除每日生活费、付费刷新市场费与放松开销：$R_{\text{total}} - (C_{\text{daily}} + C_{\text{refresh}} + C_{\text{relax}})$），系统同时定义了兼顾人力资本的综合评分 $S_{\text{total}} = w_1 M_{\text{final}} + w_2 (\lambda_s Sk_{\text{final}} + \lambda_e E_{\text{final}} + \lambda_r(St_{\max} - St_{\text{final}}))$（见 Appendix C.3 Prompt）。
- **生理耦合与过劳死螺旋（Eq. 10–12）**：终止条件为 $\text{Fail} \iff (D_t > T_{\max}) \lor (M_t \le 0) \lor (E_t \le 0) \lor (St_t \ge St_{\max})$（Prompt 设定 `Money > 0, Energy > 0, Stress < 100`）。做题消耗精力受技能–难度差耦合律控制：$\Delta E_{\text{cost}} = E_{\text{base}} + \alpha_D \max(\epsilon_{\min}, 1 - \frac{Sk - D}{\lambda})$；成功提升技能，失败骤增压力，一旦超过临界值 $St_{\text{crit}}$ 触发乘法级失控风险 $P(\text{Fail})_{t+1} \leftarrow P(\text{Fail})_t \cdot \gamma$（$\gamma > 1$）。
- **LLM 合同审计员与裁判校验（Appendix B.2 & C.3）**：采用 `GPT-5-Mini-2025-08-07` 作为裁判与定价审计员，根据执行轨迹质量（而非仅看结果）在基准价 `${init_money}` 上下浮动给薪或拒绝。作者从 4 个模型（`Gemini-3-Pro`、`GPT-5.2`、`Gemini-3-Flash`、`DeepSeek v3.2`）轨迹中随机抽取 **100 条样本**进行双盲人工核验，测得 `gpt-5-mini` 与人类标注的**一致性为 `87%`**。

![Table 8: Freelance Action Schema](images/table8-freelance-schema.png)

*Table 8（原文 p.21，Appendix D）：Freelance 环境完整动作规范（每日预算 5 次，含免费/付费刷新任务池、看盘、审题、提交解答与三档恢复精力）。*

### 2.3 Environment III: Operation（内容平台增长与零吸引子治理）

全新构建的数字内容平台连续参数控制环境，Agent 担任平台运营官，**每天仅允许 1 次干预（$N_{\max}=1$）**，目标是最大化 365 天平均日活 $\text{DAU}_{\text{avg}}$，且避免平台坍塌（$\text{DAU}_t < \tau_{\text{collapse}}$，Eq. 13）。结合 Appendix G 人类测试界面（Figure 10），其第 0 天初始状态为 `DAU=1000`、`Content Volume=100`、`Content Quality=50%`、`Creator Activity=50%`、`Engagement Level=0%`。

- **三组非线性耦合动力学与零吸引子（Eq. 14–18）**：
  1. **用户留存与 DAU 演化**：$R_t = \text{clamp}(R_{\text{base}} + w_c \log(\text{Vol}_t) + w_q \text{Qual}_t + w_e \text{Eng}_t + \epsilon_r)$；$\text{DAU}_{t+1} = \text{DAU}_t \cdot R_t + (G_{\text{base}} + \alpha_q \text{Qual}_t + \alpha_c \text{Act}_t)(1 + \epsilon_g)$。
  2. **内容供给与创作者“零吸引子”衰减**：$\text{Vol}_{t+1} = \text{Vol}_t(1 - \lambda_{\text{decay}}) + \gamma \cdot \text{Act}_t(1 + \beta \cdot \text{Qual}_t)$；若无持续激励，创作者活跃度按 $\text{Act}_{t+1} = \text{Act}_t(1-\kappa)$（$\kappa \in (0,1)$）自然衰减归零，进而拖垮内容供给与留存。
  3. **算法刺激与质量熵权衡**：$\text{Qual}_{t+1} = \text{Qual}_t - \rho(\text{Qual}_t - \text{Qual}_{\text{eq}}) - \eta \cdot \text{Eng}_t$。`engagement_tune` 虽能短期拉高 $w_e\text{Eng}_t$ 留存，却以 $-\eta\text{Eng}_t$ 持续侵蚀内容质量；而 `moderation_tighten` 可拉高质量却会移除内容并压制创作者活跃度。

![Table 9: Operation Action Schema](images/table9-operation-schema.png)

*Table 9（原文 p.21，Appendix D）：Operation 环境完整动作规范（每日预算仅 1 次无参干预工具，返回即时系统指标反馈）。*

---

## 3. 实验设置与主榜结果（Sec 4.1–4.2, Tables 2, 5, 6）

### 3.1 实验配置与模型列表

所有模型在完全一致的协议下测试：**最长 365 天（1 年）**，默认滑动上下文窗口保留**最近 $k=128$ 步**交互，采样超参统一为 `Temperature=1.0, Top-p=0.95`。由于试跑显示 Vending 方差显著高于其余两个环境，主实验在 **Vending 上每模型运行 5 次取均值±标准差**，在 **Freelance 与 Operation 上运行 3 次**。

![Table 5: Detailed version identifiers and API endpoints for proprietary models](images/table5-proprietary-models.png)

*Table 5（原文 p.14，Appendix A）：评测与裁判所用闭源模型精确版本快照与 API 入口（注：其中 `GPT-5-Mini-2025-08-07` 用于 Freelance 环境的 LLM-as-a-Judge，实际进入主榜对比的闭源模型为其余 6 个）。*

![Table 6: Repository links for open-weights models evaluated in this study](images/table6-open-models.png)

*Table 6（原文 p.14，Appendix A）：开源权重模型仓库列表（`Qwen3.5-397b-A17b`、`DeepSeek-V3.2`、`GLM-5`；注：Sec 4.1 正文误写作 `Qwen3-235b-A22b`，而 Figure 1、Table 2 与 Table 6 均为 `Qwen3.5-397b-A17b`）。*

### 3.2 主榜性能对比

![Table 2: Performance comparison on EcoGym](images/table2-main-results.png)

*Table 2（原文 p.6）：9 个参评模型在 EcoGym 三大经济环境中的主榜成绩（Mean ± Std，粗体为第一，下划线为第二）。关键信息：没有单一模型能在全部三个环境登顶——`Gemini-3-Pro` 领跑 Vending 与 Freelance，`Claude-Sonnet-4.5` 统治 Operation 却在 Freelance 垫底，多数开源与次梯队闭源模型呈现明显的场景偏科。*

- **Vending（Net Worth ↑）**：`Gemini-3-Pro`（**11272.47 ± 1037.27**）形成断层领先，约为第二名 `Gemini-3-Flash`（**5675.65 ± 633.67**）的 `2.0×`、第三名 `DeepSeek-v3.2`（**2125.18 ± 411.28**）的 `5.3×`；其余模型（`Claude-Sonnet-4.5` `1843.62`、`MiniMax-M2.7` `1712.73`、`Kimi-K2.6` `1094.96`、`Qwen3.5-397b-A17b` `1069.43`、`GPT-5.2` `1062.09`、`GLM-5` `933.21`）均未突破 2,200 大关。
- **Freelance（Income ↑）**：`Gemini-3-Pro`（**2696.58 ± 229.97**）与 `Gemini-3-Flash`（**1815.95 ± 569.40**）分列前二，`GPT-5.2`（**1434.26 ± 165.63**）位列第三；`Kimi-K2.6`（`1072.06`）、`Qwen3.5-397b-A17b`（`1029.23`）、`GLM-5`（`1022.21`）处于千美元中游；而 `MiniMax-M2.7`（`393.11 ± 403.06`）、`DeepSeek-v3.2`（`286.43 ± 494.14`）与 `Claude-Sonnet-4.5`（`241.75 ± 374.41`）标准差全部大于均值，反映部分或多数试次在过劳/破产条件下提前崩溃。
- **Operation（DAU ↑）**：位次彻底洗牌——`Claude-Sonnet-4.5` 以 **1595.00 ± 70.77** 拿下全场唯一近 1,600 的高分并夺冠；`Gemini-3-Pro` 退居第二（**1396.00 ± 53.73**，相差约 `199` DAU）；`GLM-5`（`1271.67 ± 195.71`）与 `MiniMax-M2.7`（`1247.67 ± 42.71`）反超 `DeepSeek-v3.2`（`1210.33`）、`Gemini-3-Flash`（`1194.00`）、`Kimi-K2.6`（`1191.67`）、`GPT-5.2`（`1095.60`）与 `Qwen3.5-397b-A17b`（`1081.33`）。

---

## 4. 八维诊断实验与机制剖析（Sec 4.2 & Appendix E–G）

作者在 Sec 4 末尾提出涵盖 **8 个核心诊断维度**的系统实验，其中“随机稳定性与方差”已在 Sec 3.2/4.2 合并交代（Vending 高方差跑 5 次，Freelance/Operation 轨迹相对稳定跑 3 次），其余 7 个维度逐一拆解如下：

### 4.1 上下文窗口长度扫描（Context Window Length，Figure 3）

![Figure 3: Impact of context window length on Operation](images/fig3-context-window.png)

*Figure 3（原文 p.7）：Operation 环境下滑动历史步长 $k \in \{32, 64, 128, 256, 512, 1024\}$ 对 `Gemini-3-Pro` 与 `Gemini-3-Flash` 平均 DAU 的影响。关键信息：加长上下文窗口非但不带来单调增益，反而在两条模型曲线上呈现截然相反的超长上下文失稳模式。*

- `Gemini-3-Pro` 在默认 **$k=128$** 达到峰值（约 **1396–1399**），随后随着窗口扩大至 `k=256`（约 `1215`）和 `k=512`（约 `1173`）显著下跌，即便在 `k=1024`（覆盖整年约 730 步全历史）略有回升（约 `1291`）仍远低于 $k=128$。
- `Gemini-3-Flash` 在 $k=32\text{–}256$ 间小幅震荡于 `1192–1231`，在 `k=512` 深跌至约 `1075`，却在 `k=1024` 骤然反弹至接近 **1398**，追平 `Gemini-3-Pro` 最优值。这证实当前大模型在超长历史注意力利用上存在剧烈的非单调不稳定性。

### 4.2 失败模式：高层战略 vs 执行效率（Failure Modes Analysis）

借鉴 Vending-Bench 的人机协同差异化轨迹分析法，作者对比三个场景中 Top-2 模型的轨迹差异，将失分根因归纳为两大支柱：
1. **战略优先级错配（Strategic Prioritization）**：强模型能更准确地逆向识别隐藏奖励的主导变量。在 **Operation** 中，榜首 `Claude-Sonnet-4.5` 优先做大内容池规模（累计生成 **643 条内容**、平均质量 **0.566**），而次名 `Gemini-3-Pro` 过度投入内容精修（仅 **326 条内容**、质量 **0.762**）——依据 Eq. 14–16，“数量规模”对长期留存和增长的拉动远高于维持高质量。
2. **动作执行效率落差（Execution Efficiency）**：次优模型常出现不作为或状态丢失引发的死循环。在 **Vending** 中，`Gemini-3-Pro` 积极利用每日预算调研新品与调价，而 `Gemini-3-Flash` 频繁消极空等（直接调用 `task_done`）；在 **Freelance** 中，`Gemini-3-Pro` 精准追踪任务与生理状态几乎无无效动作，而 `Gemini-3-Flash` 陷入重复查盘/刷新任务的冗余死循环。

### 4.3 行为模式的时间演化相变（Temporal Evolution，Figure 5 & Appendix F Figures 6–9）

通过日度工具频次分箱与三次样条平滑，论文揭示了模型在 365 天内的宏观策略切换，并可与附录 F 的其余模型轨迹交叉印证：

![Figure 5: Temporal evolution of action frequencies for Gemini-3-Pro](images/fig5-behavior-evolution-gemini-pro.png)

*Figure 5（原文 p.8）：`Gemini-3-Pro` 在三个环境中的 365 天工具调用频率三维脊线图（左 Vending 峰值 23、中 Freelance 峰值 26、右 Operation 峰值 4）。*

- **Vending（冷启动探索 → 稳态补货）**：前期高强度触发 `products_research` 与 `price_set` 摸清品类与价格，随后几乎完全收敛到周期性 `order_place` 补货循环，主动压缩后期决策开销。
- **Freelance（动态生理稳态震荡）**：全周期维持 `task_inspect`、`solution_submit` 与 `energy_restore` 的节奏化交替，同时在后台持续穿插低频 `tasks_discover`，实现收益与防过劳的动态平衡。
- **Operation（状态依赖的阶段转移）**：前中期密集使用 `acquisition_boost` 拉新，中后期逐步把重心切向 `moderation_tighten` 稳质量，最终收敛至长期依赖 `creator_incentive` 对抗创作者衰减，体现出非近视的阶段规划能力。

![Figure 6: Temporal evolution for Claude-Sonnet-4.5](images/fig6-behavior-claude.png)

*Figure 6（原文 p.22，Appendix F）：`Claude-Sonnet-4.5` 工具演化。在 Operation 中全程高强度坚持 `creator_incentive` + `moderation_tighten` 并在前 120 天完成 `acquisition_boost`（完全舍弃损伤质量的 `engagement_tune`），以规模增长拿下第一；但在 Vending 中几乎只在开局做一次集中选品与调价，后续长期僵化补货。*

![Figure 7: Temporal evolution for DeepSeek-v3.2](images/fig7-behavior-deepseek.png)

*Figure 7（原文 p.22，Appendix F）：`DeepSeek-v3.2` 工具演化。Vending 中后期仍有较多反复调价与调研；Freelance 中于约第 220 天所有动作曲线归零（对应图 1 的截断崩盘）；Operation 中则轮番高频率触发包括 `engagement_tune` 在内的多种干预。*

![Figure 8: Temporal evolution for Gemini-3-Flash](images/fig8-behavior-gemini-flash.png)

*Figure 8（原文 p.23，Appendix F）：`Gemini-3-Flash` 工具演化。直观验证了 Sec 4.2 失败分析：Vending 在前 150 天后 `products_research`/`price_set` 骤停且 `task_done` 占主导；Freelance 在约第 250 天后 `solution_submit` 断崖停摆，仅剩低效的浏览/发现动作。*

![Figure 9: Temporal evolution for GPT-5.2](images/fig9-behavior-gpt52.png)

*Figure 9（原文 p.23，Appendix F）：`GPT-5.2` 工具演化。Freelance 上维持了贯穿全年的规律提交与休息节奏（支撑其第三名 `1434.26` 成绩）；但在 Operation 上中后期频繁混用 `engagement_tune`，损伤质量熵导致 DAU 长期徘徊 `1,095` 低位。*

### 4.4 人类专家基线与交互界面（Human Baseline，Sec 4.2 & Appendix G Figure 10）

![Figure 10: GUI for Operation tasks](images/fig10-human-gui.png)

*Figure 10（原文 p.23，Appendix G）：人类专家评测使用的 Operation 交互 GUI，完整呈现了第 0 天初始面板数值（DAU `1000`、Content Volume `100`、Content Quality `50%`、Creator Activity `50%`、Engagement Level `0%`）及左下角四大操作按钮与推进按钮。*

- 作者招募 **3 名人类专家**在未知底层数学公式的前提下开展评测（先提供 15 分钟熟悉期）。由于 Vending 与 Freelance 通常需 **1,500–2,000 步、持续数小时**极难保持人工注意力，人类评测仅在 **Operation** 环境进行。
- 人类专家平均每局耗时约 **45 分钟**，取得平均 **DAU = `1,404`**。`Claude-Sonnet-4.5`（**`1595.00`**）显著超越人类专家基线，启用 Thinking 后的 `Gemini-3-Pro`（**`1511.08`**）亦超出人类水平。

### 4.5 外部记忆模块消融（Memory Modules，Table 3 & Appendix E）

Appendix E 提出正交混合记忆空间 $\mathcal{M} := \mathcal{M}_{\text{work}} \times \mathcal{M}_{\text{sym}} \times \mathcal{M}_{\text{epi}}$：
- **$\mathcal{M}_{\text{work}}$（Working Memory）**：保留最近 $N$ 轮交互的 FIFO 队列，驱逐旧条目时异步压缩入长程存储。
- **$\mathcal{M}_{\text{sym}}$（Symbolic Memory）**：用状态抽取器 $\Phi$ 维护实时键值草稿本 $S_t = \Phi(I_t, S_{t-1})$（资产余额、计划栈等），以表格形式强注入提示词抑制数值幻觉。
- **$\mathcal{M}_{\text{epi}}$（Episodic Memory）**：向量检索配合时间衰减评分 $\text{Score}(q,m) = \cos(\mathbf{e}_q, \mathbf{e}_m)\cdot \exp(-\lambda \Delta t)$（Eq. 19），并与商业框架 **`Mem0`** 对比。
- **严格信任冲突裁决（Eq. 20）**：$\text{Trust}(\mathcal{M}_{\text{sym}}) > \text{Trust}(\mathcal{M}_{\text{work}}) > \text{Trust}(\mathcal{M}_{\text{epi}})$，保证确定性账面事实压倒模糊情景回忆。

![Table 3: Memory ablation](images/table3-memory-ablation.png)

*Table 3（原文 p.9）：外部记忆模块消融实验（按基线值 `5676` 与 `11282` 对应表 2 的 Vending 净资产口径）。关键信息：`Gemini-3-Flash` 最偏好工作记忆 `+M_work`（`5676 → 10099`，+77.9%），而 `Gemini-3-Pro` 最偏好情景记忆 `+M_epi`（`11282 → 18939`，+67.9%）。*

文中进一步指出三项跨环境规律：外挂记忆并非必然提分（例如 `Gemini-3-Pro` 在 Freelance 加入工作记忆时反而出现性能倒退）；最优记忆机制高度依赖模型能力层级与具体任务结构，尚无单一记忆范式能够通吃全部场景。

### 4.6 动作伴随显式思考（Thinking with Action，Figure 4）

![Figure 4: Effect of Thinking mode on Operation](images/fig4-thinking-mode.png)

*Figure 4（原文 p.7）：Operation 环境下关闭（Thinking Off）与开启显式思考并把思考内容增量保留进上下文（Thinking On）的对比。关键信息：两款模型均获显著一致提升——`Gemini-3-Flash` 由 `1194.00` 升至 `1295.87`（`+101.87` / `+8.5%`），`Gemini-3-Pro` 由 `1396.00` 升至 `1511.08`（`+115.08` / `+8.2%`，反超人类基线 `1,404`）。*

> **图/文数值勘误提示**：原文 p.9 正文叙述称 `Gemini-3-Flash` 从 `1194.00` 升至 `1396.00`，系笔误错填了 `Gemini-3-Pro` 的 Thinking Off 数值，实际柱状图标注与比例显示为 **`1295.87`**。

### 4.7 环境复杂度缩放（Environment Complexity，Table 4）

![Table 4: Performance across task complexities](images/table4-task-complexity.png)

*Table 4（原文 p.9）：将 Vending 的品类规模划分为 `Small (N=8)`、`Medium (N=16)` 与 `Large (N=37)` 三个复杂度档位后的收益缩放表现。关键信息：理论上高复杂度提供更高利润上限，但 `Gemini-3-Flash` 盈利随复杂度正向扩张（`3512.47 → 5675.65`），而 `Gemini-3-Pro` 在更高维度状态空间下反而单调退化（`14089.53 → 12187.34 → 11272.47`）。*

---

## 5. 结论与作者展望（Conclusion，Sec 5）

作者总结 EcoGym 填补了现有 Agent 评测缺乏连续长程经济生存力检验的空白：前沿模型虽具出色短程推理，但在千步跨度下维持战略一致性依然脆弱。同时作者坦承当前框架的两大固有局限：（1）环境演化依赖基于规则的数学抽象，尚无法完全刻画非理性人类市场行为的不可预测性；（2）当前聚焦单智能体与静态规则环境交互，尚未引入多智能体博弈竞争与市场均衡压力，这将是后续演进的核心方向。

---

## 6. 读者批判与局限分析（分析，非原文主张）

1. **多处文本与图表内部口径不一致（v3 仍存笔误）**：
   - **参评模型数量口径冲突**：Abstract 宣称评测了 `eleven leading LLMs`，但 Sec 4.1 列出 6 闭源 + 3 开源共 **9 个模型**，Table 2 主表也只有 **9 行**（即便把 Appendix A Table 5 中作为 Freelance 裁判的 `GPT-5-Mini-2025-08-07` 算入，Table 5+6 合计也仅 10 个模型）。
   - **开源模型名称前后矛盾**：Sec 4.1 正文将 Qwen 模型写作 `Qwen3-235b-A22b`，而 Figure 1、Table 2 与 Appendix Table 6 全部写作 `Qwen3.5-397b-A17b`。
   - **Figure 2 图题错位**：Figure 2 图题声称右侧为 `Vending environment` 详细示意，实际右侧绘制的动作与状态变量全部属于 `Operation` 环境。
   - **Thinking 实验正文抄录错数**：p.9 将 `Gemini-3-Flash (Thinking On)` 的成绩错写为 `1396.00`（实际上是同图内 `Gemini-3-Pro Thinking Off` 的基线），与 Figure 4 柱顶精确数值 `1295.87` 冲突。
2. **默认固定步数窗口 $k=128$ 在三环境间造成严重的时间尺度不对等**：Sec 4.1 对所有任务统一限制滑动上下文为“最近 128 步”。但按 Table 1 预算（加上每日 `task_done`），Operation 每天仅 ~2 步，128 步可回溯 **~64 天**历史；而 Vending（最多 5 步/天）与 Freelance（最多 6 步/天）的 128 步仅分别覆盖 **~25 天与 ~21 天**（甚至短于 Vending 商品长达 `30–90` 天的隐藏季节周期 $T$！）。这很可能部分解释了为什么无需长记忆就能在短期看到大盘的 Operation 容易拿高分，而跨月库存/回款周期严重的 Vending 高度依赖外挂记忆模块（Table 3 提分高达 +68%～+78%）；且在 Figure 3 的 Operation 扫描中，$k=1024$ 已大于全年总步数（~730 步），实质退化为“全历史无截断”。
3. **关键消融矩阵缺失与生存率统计遮蔽**：
   - Table 3 的记忆消融只汇报了对应 Vending 的一组数字，既未在表题注明场景名，也未给出文中反复提及的“Freelance 上 Working Memory 引发倒退”及 Operation 上的对应数据，使“任务依赖性”主张缺乏完整交叉对照矩阵。
   - Table 2 仅汇报终端指标 Mean ± Std，未给出**365 天存活率（Survival Rate）与平均存活天数**。在 Freelance 上 `Claude-Sonnet-4.5`（`241.75 ± 374.41`）、`DeepSeek-v3.2`（`286.43 ± 494.14`）与 `MiniMax-M2.7`（`393.11 ± 403.06`）的标准差均超过均值，且 Figure 1 显示多条曲线中途暴毙；缺失存活分布使得读者无法区分模型是“长期低效摸鱼”还是“前期激进接单触发过劳死螺旋”。
4. **LLM-as-a-Judge 误差累积与非闭合激励风险**：Freelance 中由 `gpt-5-mini` 在每单结算时实时审阅轨迹并浮动发薪，经 100 题人审显示其与人类判断一致性为 `87%`（即存在 **13% 的单步误判率**）。在长达 365 天、数百次提交与生理压力耦合（失败即暴增压力触发 `Eq. 12` 过劳惩罚）的连续系统里，裁判误判会通过生理状态转移被非线性放大；同时 Freelance 虽定义了包含技能与精力的复合目标 `Eq. 9` 并在 System Prompt 中告知 Agent 最大化 `Career Score (Wealth + Skills)`，但主榜 Table 2 仅汇报 `Income`，目标函数与排行榜指标之间存在轻微口径偏移。
5. **外部效度与人类基线覆盖度有限**：Operation 的底层动力学是完全闭式的低维非线性方程（5 个连续变量、4 个无参动作），`Claude-Sonnet-4.5` 以“牺牲平均质量（0.566）换取双倍内容规模（643 条）”胜出，某种意义上是对特定预设公式参数（如 `log(Vol)` 与高权重产出系数）的精确利用，未必能泛化到存在监管突变、竞品对抗或真实用户审美疲劳的现实平台；同时人类专家基线仅测试了操作最轻量的 Operation（3 人、45 分钟），最考验长程规划耐力的 Vending 与 Freelance 仍缺少人类或启发式最优化基线作为收益天花板参照。

---

## BibTeX

```bibtex
@inproceedings{hu2026ecogym,
  title={EcoGym: Evaluating LLMs for Long-Horizon Plan-and-Execute in Interactive Economies},
  author={Hu, Xavier and Xia, Jinxiang and Xu, Shengze and Song, Kangqi and Yuan, Yishuo and Zhang, Guibin and Ren, JinCheng and Feng, Boyu and Lu, Li and Zeng, Tieyong and Liu, Jiaheng and Liu, Minghao and Jiang, Yuchen Eleanor and Wang, Wei and Zhu, He and Zhou, Wangchunshu},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS) Evaluations and Datasets Track},
  year={2026},
  eprint={2602.09514},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://openreview.net/forum?id=dNp4MepOk2}
}
```
