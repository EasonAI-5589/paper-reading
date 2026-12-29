# Code2Anything: Agent Harness and World Model Co-Evolution

- **arXiv**: 2612.32888v1 (`cs.AI`, 30 pages — 正文 19.5 页 + 193 篇参考文献；稿件页眉为 *International Journal of Computer Vision manuscript No.*)
- **作者 / 机构**: Ziyang Xu<sup>1,\*</sup> · Wei Wu<sup>1,\*</sup> · Zeyu Zhang<sup>1,\*,†</sup> · Ling Shao<sup>2</sup> · Hao Tang<sup>1,‡</sup> — <sup>1</sup>**School of Computer Science, Peking University (北京大学)** × <sup>2</sup>**UCAS-Terminus AI Lab, University of Chinese Academy of Sciences (中国科学院大学)**（`∗` Equal contribution · `†` Project lead · `‡` Corresponding author: `bjdxtanghao@gmail.com`）
- **发表 / 日期**: arXiv 预印本 · 2026-12-20（IJCV manuscript submission）
- **链接**: [arXiv](https://arxiv.org/abs/2612.32888) | [PDF](https://arxiv.org/pdf/2612.32888) | [GitHub](https://github.com/AIGeeksGroup/Code2Anything) | [Website](https://aigeeksgroup.github.io/Code2Anything/)
- **代码与脚本核验（2026-12-29）**: 正文 p.20 `Data and code availability` 声称 GitHub 提供文献检索日志、标注与作图脚本；实查 `AIGeeksGroup/Code2Anything` 的 `main` 分支截至 2026-12-29 仅含 `README.md` 与 `assets/highlighted-works/`（4 个展示动图），上述脚本与日志尚未上传；`website` 分支托管展示页与高清 `.webp` 原图。
- **Zotero 状态**: 本机暂未同步 Zotero（详见 [../../../zotero/README.md](../../../zotero/README.md)）
- **与主题的关系**: 在 `Agent/Harness-RSI/` 的「0b. 综述与元审计」中，本篇首次把**可执行代码世界模型（Code-Driven World Modeling）**与**Agent Harness**纳入同一个跨交互协同演化闭环，与聚焦一般 RSI 设计空间的 [Two Perspectives](./../%5BArxiv%202610.14625%5D%20Survey-RSI-Two-Perspectives%20%28%E5%8C%97%E5%A4%A7%29%20%E2%AD%90/)、[What Improves, Who Drives It](./../%5BArxiv%202611.37168%5D%20Survey-RSI-Roadmap%20%E2%AD%90/)、聚焦冻结权重经验结构的 [Survey-RSI-Experience-Structure](./../%5BOpenReview%202026%5D%20Survey-RSI-Experience-Structure%20%28%E4%B8%AD%E7%A7%91%E9%99%A2%E8%87%AA%E5%8A%A8%E5%8C%96%E6%89%80-%E7%BE%8E%E5%9B%A2%29%20%E2%9C%85/) 及聚焦严格对照审计的 [Auditing the Product, Not the Recursion](./../%5BArxiv%202610.27610%5D%20Auditing-Product-Not-Recursion%20%E2%AD%90/) 互补，同时串联了 [Embodied-AI/VLA-WM](../../../Embodied-AI/VLA-WM/) 与 [Embodied-AI/Embodied-Agent](../../../Embodied-AI/Embodied-Agent/)（如 `RSI-Anything`、`SHAPER`）的前沿脉络。
- **对我们的用处**: (1) **评测协同演化/双侧改进**时可直接套用本文 Eq. (7) 的 $2\times 2$ 交互矩阵 $I_{WH}=(J_{11}-J_{10})-(J_{01}-J_{00})$、研发/部署全成本分账与 Producer–Consumer 跨模型测试协议，避免只报 $J_{11}-J_{00}$ 误把单侧涨分归因于协同；(2) 对**动作条件世界模型与具身/GUI 闭环验证**方向，`Fig. 7` 把「目标达成吗？」和「预测一致吗？」拆为并行双判定盒，有助于区分执行失误（如没抓稳）与动力学模型错误；(3) `Fig. 7` / `Fig. 10` / `Fig. 11` 的纯矢量低饱和四色虚线分区与上实下虚闭环画法可直接作为科研机制图与评测框架图的高分参考。

---

## 一句话总结

**Code2Anything** 是一篇面向可执行世界模型与 Agent Harness 协同演化的系统综述（编码 193 篇引文、93 篇世界模型与 131 篇自改进标注及 62 个基准）：它以「抽屉拉不开」贯穿全文，提出用**预测与实际执行动作对齐后的证据 $D_k$** 归因该修世界模型、Harness 还是双侧，指出现有研究仍缺受控等预算 $2\times 2$ 交互项 $I_{WH}$ 实验验证（本文自身亦无新增实证实验）。

---

## Code2Anything：论文大纲

- **论文**：Code2Anything: Agent Harness and World Model Co-Evolution（arXiv:2612.32888v1, 2026-12-20；北京大学 × 中国科学院大学）
- **类型**：综述 / 概念与评测框架论文（Survey & Evaluation Framework）
- **创新点**：把可执行代码作为统一可检查基底，打通「世界模型预测 → Harness 采集证据与执行 → 预测/观测对齐归因 → 异步留存与兼容回放」的协同演化框架，并给出 $2\times 2$ 归因交互量 $I_{WH}$ 与 62 个基准的七维覆盖全景图。

### Abstract
- **背景**：当观测结果与预测发生偏离时，智能体必须判断究竟该修正自己的世界模型，还是修正控制「如何观察与行动」的执行流程（Agent Harness）。
- **问题**：世界模型决定理解与预测，Harness 决定探索、执行、验真与收集反馈；两者在连续交互中彼此塑造，但此前缺乏统一视角对比「到底改了什么、靠什么留存、如何归因协同收益」。
- **做法**：综述可执行代码如何在状态转移预测、环境构建与观测生成三类角色中发挥作用，系统对比不同系统的**修改对象**（世界模型、策略、Harness、改进程序本身）与**留存载体**（外部记忆、学习参数、可执行代码），并提出评测与归因框架。
- **结果**：
  - 完成 **193 篇**文献聚类（Fig. 4）、**93 篇**世界模型表示×角色标注（Fig. 3a）、**131 篇**自改进反馈源×更新目标标注（Fig. 3b）及 **62 个**基准/套件七维汇总（Table 4）。
  - 区分「复用既有技能」与「修改产生技能的过程」，强调预测需对独立观测核验、构建环境需对行为规范核验、留存流程需在后续任务核验。
- **结论**：Harness 采集证据的方式是否真能改善后续世界模型修正与决策仍属**开放问题**；需要在同任务、同预算下对比联合修正 vs 单侧修正（$2\times 2$ 矩阵），长远看则是递归自改进（RSI）能否持续维持这种跨任务协同演化。

### Introduction（§1）
- **背景**：一个机器人伸手拉抽屉，抽屉没开——可能是抽屉运动模型错了，也可能是夹爪根本没抓稳。只看抽屉最终位置无法区分病因，必须看**接触瞬间的观测证据**。
- **问题**：可执行代码同时打开了两侧的可检查性（场景程序暴露把手坐标、转移规则预测拉动结果、控制流程衔接视觉与夹爪指令），但单靠命令返回成功或渲染画面不足以归因失败（Figure 1）。
- **已有不足**：既有世界模型综述聚焦表征与规划，Agent Harness / 自进化综述聚焦执行与可改组件，尚未把「实际执行动作的观测结果 vs 对应预测」作为核心纽带串联双方协同演化（Table 1）。
- **本文思路**：提出围绕「留存改动」追踪双向因果——保留的世界模型修改指导后续动作，保留的 Harness 修改（如接触检查）塑形后续用于检验和修正模型的证据；同时按机制梳理全景版图（Figure 2）。
- **研究问题**：
  1. 跨交互到底哪些组件被持久化修改、如何迁移（技能依赖控制接口，检查器可跨抽屉复用，改检查器的流程则改变未来学习方式）？
  2. 在同任务、同反馈与等预算条件下，同时更新世界模型与 Harness 是否优于单改任意一侧？
- **贡献**：
  - 以双方**留存改动**刻画协同演化闭环，追踪模型修正如何改动作、Harness 修正如何改证据（Fig. 1, Fig. 10）。
  - 系统对比各系统改哪一侧、靠什么反馈、把什么知识或流程留给后续任务（Fig. 2, Fig. 3, Fig. 9）。
  - 提出在等预算下同时对照联合更新与两种单侧更新的评测与归因方法（Table 4, Fig. 11, Eq. 7）。

![Figure 1 Code2Anything overview](./images/fig01-overview.png)
Figure 1（原文 p.1）：三栏总览图——左栏绿色 `World Model`（状态表征、转移动力学、观测生成）、中栏 `Interaction`（机器人拉抽屉示例及 `Predicted vs Observed Δ` 对比盒）、右栏蓝色 `Agent Harness`（上下文与记忆、工具、验证、恢复、规划控制），底部通栏虚线框给出四步跨交互改进闭环与三大应用域（Robotics / GUI / Simulation）。关键信息：实线表示单次交互，虚线回流强调经验证的修改分别留存回世界模型或 Harness 并用于后续交互。

![Figure 2 Research landscape](./images/fig02-landscape.png)
Figure 2（原文 p.3）：研究版图概念图——左绿枝 `Code-driven world modeling`（可执行动力学 / 世界与物理假设 / 观测生成）、右蓝枝 `Agent harnesses`（观测与执行轨迹 / 故障诊断与验证 / 代码动作接口 / 流程检索与复用）、顶粉区 `What changes across interactions?` 按演化对象分五档（预测器或记忆 / 技能或上下文 / Harness 或代码 / 模型+策略联合 / 更新程序本身）。关键信息：通过中央「抽屉拉动」虚线枢纽揭示同一系统可同时充当预测器与规划反馈源；安全抓取却偏轴→改模型，抓取不确定→加接触检查。

### Related Work & Problem Formulation（§2，含文献审计）
- **相关综述对比（§2.2, Table 1）**：梳理 2024–2026 共 15 篇代表综述（通用/具身/驾驶/视频世界模型、3D 场景、自进化 Agent、Code as Harness、Agentic World Modeling 等）。
  - **本文区别**：紧扣 **Fan et al. (2026)** 等混合框架之后更进一步，追问「当程序状态/渲染结果与实际观测矛盾时，如何把偏差追溯到需修改的组件，并隔离保留该修改的独立增益」。
- **形式化定义（§2.1 & §2.3, Table 2, Eq. 1）**：
  - 可执行世界：$W = \mathrm{Run}_e(P, \gamma)$（程序 $P$ 在运行时 $e$ 与配置 $\gamma$ 下执行）；需求规范满足性示例：锁住抽屉后拉动，$\tau_W \models \phi \iff \mathrm{closed}(s_t),\ \forall t=0,\dots,T$。
  - Harness 单步交互（Eq. 1，步索引 $t$，修订轮次 $k$）：
    $$(x_t, \mathcal{A}_t) = \mathrm{Prepare}_{H_k}(g, m_t, o_t), \quad a_t \sim \pi(\cdot \mid x_t, \mathcal{A}_t), \quad m_{t+1} = \mathrm{Record}_{H_k}(m_t, a_t, o_{t+1}, f_t)$$
  - 轨迹记录：$\tau = (o_0, a_0, f_0, o_1, \dots, a_{T-1}, f_{T-1}, o_T)$；对比字段统一为六维（表征的世界/任务、可执行基底、观测接口、反馈源、留存更新、评测目标）。
- **文献检索与定量审计（§2.4, Fig. 3, Fig. 4）**：通过 OpenAlex 检索并追溯引用、核对 arXiv 与正式出版版本（每篇仅计一次）。
  - **代表分布洞察**：在 **93 篇**世界模型论文中，可执行程序与几何/图谱主导**环境构建**（22 与 24 篇），神经/隐式模型主导**预测**（18）与**观测生成**（19），**可执行–神经混合范式仍较稀缺**（2 / 7 / 9）。
  - 在 **131 篇**自改进论文中，**验证反馈 → Harness/工作流** 是最高峰（29 篇），**环境反馈 → 策略/规划器** 次之（28 篇）；**显式更新器（Explicit updater，改进过程自身被修改）极度稀缺**（全列仅 `1+0+5+1+0+0+0 = 7` 次标注，验证驱动占 5）。

![Table 1 Comparison with related surveys](./images/table01-related-surveys.png)
Table 1（原文 p.4）：3 列（Survey / Year / Scope）对比 15 篇 2024–2026 相关综述与本文定位。关键信息：补齐了「可执行世界 × Agent Harness 跨交互协同演化」交叉空白。

![Table 2 Notation table](./images/table02-notation.png)
Table 2（原文 p.5）：全文统一数学符号表，涵盖世界/程序/运行时（$W,P,e,\gamma$）、单步交互（$t,s_t,o_t,g,m_t,x_t,\pi,\mathcal{A}_t,a_t,f_t,\tau$）、预测组件（$T_\phi,O_\psi,R_\rho$）、修订轮次（$k,W_k,H_k,D_k,C,U_k,U_k^W,U_k^H$）以及 $2\times 2$ 归因量（$J_{ij},\Delta_W,\Delta_H,I_{WH}$）。关键信息：严格区分步内索引 $t$ 与跨轮修订索引 $k$。

![Figure 3 Literature heatmaps](./images/fig03-literature-heatmaps.png)
![Figure 3 红框解读](./images/annotated/fig03-literature-heatmaps-boxes.png)
Figure 3（原文 p.5）：双面板定量计数热力图——(a) 93 篇世界模型论文按「表示 × 角色」计数；(b) 131 篇自改进论文按「反馈源 × 更新目标」计数（单篇可落入多格）。关键信息：清晰暴露现有研究在混合表示与显式更新器上的两大空白，以及验证反馈集中改造 Harness 的强趋势。
- **`[1]` 可执行–神经混合行稀缺**：`Executable-neural hybrids` 在预测/构建/观测三角色仅 `2 / 7 / 9` 篇，远低于纯可执行构建（22）与纯神经预测/观测（18/19）。
- **`[2]` 显式更新器极其罕见**：`Explicit updater` 列仅 7 次标注（`Verification` 占 5，`Environment` 1，`Model critique` 1，其余全为 0），说明真正改「改进过程本身」的系统仍属少数。
- **`[3]` 最高频热点**：`Verification → Harness/workflow` 达 **29 篇**，超过 `Environment → Policy/planner`（28 篇）与 `Environment → Harness/workflow`（20 篇）。

![Figure 4 Dendrogram of 193 cited works](./images/fig04-dendrogram.png)
Figure 4（原文 p.6）：全部 **193 篇**引文的 Ward 层次聚类树状图（基于标题与摘要的归一化 TF–IDF 词及词对，横轴为合并距离，纵向切出 12 个主题簇）。关键信息：直观印证「Harness evolution」「Skill reuse」「Persistent worlds」「Graphics & physics」「Scene generation」「Robot control」「GUI interaction」等社群目前聚类边界分明、交叉较少。

### Method（原文 §3–§5：三大机制模块）

#### §3 Code-Driven World Modeling（代码驱动世界建模）
- **设定与三类核心方程（§3.1, Eq. 2–4, Table 3）**：
  $$\hat{s}_{t+1} \sim T_\phi(\cdot \mid \hat{s}_t, a_t), \quad \hat{o}_{t+1} \sim O_\psi(\cdot \mid \hat{s}_{t+1}, c_{t+1}), \quad \hat{r}_{t+1} = R_\rho(\hat{s}_t, a_t, \hat{s}_{t+1})$$
  下标 $\phi,\psi,\rho$ 标示可编辑组件；代表方法覆盖符号规则（`LLM-DM`, `PSALM`）、Python 转移与专家组合（`WorldCoder`, `PoE-World`, `OneLife`）、部分可观测信念程序（`PatchWorld`）、3D/物理构建（`Code2Worlds-2`）、HTML/视觉代理混合渲染（`Code2World`, `Code World Model`, `Programmable World Model`）。
- **输入来源与四类构建框架（§3.2, Fig. 5, Fig. 6）**：
  - 在线/离线交互轨迹用于学习动力学；语言规范、示例布局、演示视频用于构建世界。
  - **关键对比**：视觉逼真的 Mesh 可能缺少碰撞几何、关节限位与材质参数；程序构建场景要通过**规范与物理仿真**双检验（`SceneSmith`, `Code2Worlds-2`, `SimWorlds`）。
- **执行、预测与校验修正（§3.3–§3.4）**：`VETR` 记录受支持写入与已捕获状态以防编辑破坏无关属性；`PatchWorld` 以执行失配作为反例修复信念程序；好的失败记录应指明受影响的状态/动作/物理属性，以便重跑失效案例并做回归验证。

![Table 3 Functions of executable world representations](./images/table03-world-rep-functions.png)
Table 3（原文 p.7）：5 列对比 9 个代表性可执行世界表示在 `State prediction` / `Construction` / `Observation` 三职能的覆盖（`–` 表示源材料未显式描述）。关键信息：仅混合路线（`Code World Model`, `Programmable World Model`）与 `PatchWorld` 同时横跨两项职能，单一职责仍为主流。

![Figure 5 Inputs to executable world modeling](./images/fig05-inputs.png)
Figure 5（原文 p.8）：分类树对比两类输入路径——左蓝枝 `Learning dynamics from interaction`（在线经验 `WorldCoder` / 离线轨迹 `GIF-MCTS`, `PatchWorld`），右棕金枝 `Constructing worlds from text or examples`（语言规范 `Holodeck`, `3D-GPT`, `Code2Worlds` / 场景与演示 `SceneMotifCoder`, `Real2Gym`）。关键信息：输入形态决定验证真值来源（外部独立观测 vs 行为/布局规范）。

![Figure 6 Four agentic frameworks for executable world construction](./images/fig06-four-frameworks.png)
Figure 6（原文 p.9）：AIGeeksGroup 自家四套可执行世界构建框架四宫格流水线——(a) `Code2Worlds`（文本→对象流/场景流→渲染自反思 4D 动态场景）；(b) `Code2Worlds-2`（编译为 MuJoCo 物理属性并用仿真器反馈闭环调参）；(c) `Code2Games`（游戏意图+基础世界→Blender 约束/逻辑实例化/Unreal 定制与执行反思）；(d) `Code2RSI`（内环修单个世界程序、外环跨任务更新可复用构建 Harness）。关键信息：四者构成从「视觉 4D → 物理仿真 → 可玩游戏 → 递归自改进 Harness」的演进脉络。

#### §4 The Agent Harness for World-Model Interaction（面向世界模型交互的 Harness）
- **设定**：即使世界模型预测完全正确，Harness 仍可能基于过期状态行动或在动作完成前误报成功。
- **核心流程（Fig. 7）**：`Observation & state` → `Planning & world model`（生成候选动作→查询世界模型预测→**经漏斗 `Match executed action` 将预测精准对齐实际执行动作**）→ `Execution & environment`（工具调用/执行状态→环境产出执行轨迹与新观测）→ `Feedback & recovery`（并行核验「目标达成？」与「预测一致？」→ 路由至继续/重规划/补采证据）。
- **关键设计**：
  - **观测与状态管理（§4.1, Fig. 8）**：`VIGA` 改前多视角查证，`ASPIRE` 逐调用落盘输入/输出/观测；`RegenHarness` 仅在验证后提交任务状态变更；`MMA` 按来源可靠性/新鲜度/一致性加权记忆；记忆查询分三类（既往视角：`WorldMem`/`Context as Memory`/`VMem`；实体关系与事件：`AriGraph`；可执行技能/工作流：`Voyager`/`CodeMem`）。
  - **规划与工具使用（§4.2）**：GUI 定位易出错（`SeeClick`/`ShowUI`/`OS-Atlas`）；`CodeAct`/`VoxPoser`/`Code as Policies` 暴露可调用 API；`Tycho` 把「是否建模/测试/修复/绕过」本身纳入预算权衡。
  - **执行、控制与恢复（§4.3–§4.4）**：`HarnessWAM` 与 `GaP` 用任务图约束观测门控；`RADAR` 按依赖编排物理重置顺序；恢复预算、重试上限与任务边界版本发布均属交互策略。

![Figure 7 Harness-mediated interaction and feedback](./images/fig07-harness-feedback.png)
![Figure 7 红框解读](./images/annotated/fig07-harness-feedback-boxes.png)
Figure 7（原文 p.10，**用户点赞原图**）：四区虚线边界 + 马卡龙低饱和配色 + 实线数据流 / 虚线反馈流的 Harness 交互闭环图。关键信息：最精巧之处是把**执行动作匹配漏斗**（绿框右下）与**双判定盒**（`Goal achieved?` vs `Prediction consistent?`）显式并置，直观解释为何同一失败需要分别诊断目标完成度与世界模型一致性。
- **`[1]` Observation & state（浅蓝区）**：聚合当前观测证据、状态估计与任务上下文，输出 `Current state` 并接收底栏回流的 `Verified state`（实线）或 `Acquire evidence` 补采请求（虚线）。
- **`[2]` Planning & world model（薄荷绿区）**：规划器（含粉红高亮示例目标 `Open the drawer`）向世界模型提交候选动作、获取预测结果，再经漏斗 `Match executed action` 严格把预测与真正执行的动作绑定成 `Task goal & matched prediction`。
- **`[3]` Execution & environment（奶油黄区）**：上层管理 `Tool calls` 与 `Execution status`，下层驱动机械臂与抽屉环境交互，独立输出 `Execution trace` 与 `New observation`（避免仅靠命令返回判成功）。
- **`[4]` Feedback & recovery（底部通栏）**：右侧双判定盒并行检验「目标达成吗？」和「预测一致吗？」，中部三路 `Response`（`Inspect` 证据不足 / `Replan / recover` 未达标或执行失败 / `Continue / finish` 已验证推进），左侧汇总回流至下一轮状态更新、补采或重规划。

![Figure 8 Memory queries in world-model interaction](./images/fig08-memory-queries.png)
Figure 8（原文 p.11）：记忆查询返回物分类树——蓝枝 `Observations, facts and episodes`（视角检索按位姿时间 `WorldMem` / 视场重叠 `Context as Memory` / 面元 `VMem`，及关系事件 `AriGraph`），金枝 `Executable procedures`（按描述检索技能 `Voyager` / 复用代码工作流 `CodeMem`）。关键信息：视角检索需几何对应，技能复用需动作接口兼容。

#### §5 Self-Improvement and Co-Evolution（自改进与协同演化）
- **世界模型与策略更新（§5.1–§5.2）**：模块化表示（`PoE-World`/`OneLife`）更易把失配定位到单条规则或专家；`WorldEvolver` 冻结权重将修正写入情景/语义记忆；`PROWL`/`ConfAL-WM` 主动采高误差或低置信轨迹；策略侧（`DreamPlan`/`WMPO`/`RAW-Dream`）需过滤不可靠想象轨迹。
- **Harness 更新与持久化（§5.3, Fig. 9）**：从口头建议（`Reflexion`）走向可执行检查（`Self-Harness`/`RRSI`/`HarnessFix`/`VASO`/`RegenHarness`）；`RRSI` 在提案与筛选双侧防过拟合；`RegenHarness` 严禁更新器削弱验收谓词与提交门控；`Harness-R1` 与 `Lin et al. (2026b)` 强调区分**更新生产者（producer）**与**消费执行者（consumer）**。
- **递归自改进 RSI（§5.4, Eq. 5）**：
  $$H_{k+1} = \mathrm{Accept}\!\bigl(H_k,\ U_k(H_k, D_k)\bigr)$$
  区分「用既有 $U$ 持续改进 $H$」与「编辑 $U_{k+1}$ 自身」（`STOP`, `SePO`, `DGM`, `Hyperagents`）。要证明更新器本身变强，必须看后代产出修改的质量与成本，而非只看任务得分。
- **世界模型 × Harness 协同演化（§5.5, Fig. 10, Eq. 6）**：
  $$D_k = \{\mathrm{align}(\tau_a, \hat{y}_a) : (\tau_a, \hat{y}_a) \in E_k\}, \qquad (W_{k+1}, H_{k+1}) = \mathrm{update}(W_k, H_k, D_k;\ g, C)$$
  诊断选择需修订集合 $S \subseteq \{W_k, H_k\}$；若归因未决（$\perp$），预算内先补采观测，仍不清或 $S=\emptyset$ 则保持原配；否则分别由 $U_k^W, U_k^H$ 提议修改，仅当**接口兼容**且**当前 $D_k$ 与历史案例 $C$ 回放通过**时保留（允许异步更新，单侧保留原版）。

![Figure 9 Persistent updates across interactions](./images/fig09-persistent-updates.png)
Figure 9（原文 p.14）：跨交互持久化产物分类树——蓝枝 `Updates involving the world model`（世界模型适配：`WorldEvolver`, `RSI-Anything`；模型–策略联合：`CoMAP`），金枝 `Agent-side updates only`（技能与上下文：`Voyager`, `SHAPER`；Harness 修订：`Self-Harness`, `RRSI`, `RegenHarness`；智能体与更新器修订：`DGM`, `Hyperagents`）。关键信息：把「改谁」与「留存什么具体制品」一一对应。

![Figure 10 Co-evolution of world model and harness](./images/fig10-coevolution.png)
![Figure 10 红框解读](./images/annotated/fig10-coevolution-boxes.png)
Figure 10（原文 p.15）：对应 Eq. (6) 的三阶段协同演化图——左 `Interaction round k`、中 `Revision and retention`、右 `Interaction round k+1`。关键信息：突出「异步更新 + 单侧可保持原版 + 兼容回放门控」，虚线箭头只传递被接受的新版本。
- **`[1]` Interaction round k**：世界模型 $W_k$ 与 Harness $H_k$ 围绕环境交互，对齐预测与真实观测/轨迹（`Predicted ≠ Observed`），打包为证据集 $D_k$。
- **`[2]` Revision and retention**：依据 `Revision scope` 决定修世界模型 $W'_k$、Harness $H'_k$ 或双侧；经 `Component checks` 与 `Pair compatibility`（$W \leftrightarrow H$ 接口对齐）筛选，拒绝则留原版，通过则保留 $(W_{k+1}, H_{k+1})$。
- **`[3]` Interaction round k+1**：新版本异步生效，改变下一轮决策分布与证据采集方式，产出新证据 $D_{k+1}$ 推动持续演化。

### Evaluation and Generalization（§6，对应一般综述的 Experiment / Evaluation 章）
- **本文性质说明**：Code2Anything 为综述与概念框架论文，**未开展新的端到端协同演化实验**；本节系统盘点 **62 个**基准/套件/研究并引用前人已报告定量结果。
- **62 个基准七维覆盖（§6.1, Table 4）**：分为四组——World & visual evaluation（15 项）、Embodied tasks（13 项）、Digital & tool-use tasks（14 项）、Continual learning & harness evaluation（20 项），沿 `Visual / Physics / Execution / Task / Generalization / Retention / Resources` 逐格打勾。直观可见前两组几乎空白于 `Retention`，后两组几乎空白于 `Physics`/`Visual`。
- **$2\times 2$ 归因矩阵与交互项（§6.2, Eq. 7, Fig. 11）**：
  $$I_{WH} = (J_{11} - J_{10}) - (J_{01} - J_{00})$$
  其中 $\Delta_W = J_{10}-J_{00}$、$\Delta_H = J_{01}-J_{00}$。**仅跑 $W_0+H_0$ 与 $W_1+H_1$ 无法判定协同收益**；即使 $I_{WH}=0$（纯加性），$J_{11}-\max(J_{10}, J_{01})$ 也可能为正。
- **引述代表性实证锚点（§6.2 & §7.4）**：
  - `RSI-Anything`（CodeContests）：固定 coder 与候选预算下，利用执行反馈适配预测器将隐藏测试通过率提高 **`+2.0 pp`**（p.18）；但 GUI 实验同时更新策略与世界模型，尚未隔离「仅变观测流程」的贡献（p.16）。
  - `Wang et al. (2026i)`（Terminal-Bench 2.1）：在等计算与等反馈预算下，自动 Harness 演化**未能跑赢测试时缩放（并行采样/顺序精修）基线**且泛化有限；而在长程游戏设定下，任务特化演化优于搜索（p.18）。
  - `Lin et al. (2026b)`（Producer–Consumer 解耦）：生成好 Harness 更新的能力不等于使用它的能力，更新收益跨模型档位呈非单调性（p.18）。
  - `Voyager`（Minecraft 新世界未见任务）：带技能库平均需 **18** 次提示迭代 vs 无库 **30** 次（p.20）。
  - `Hyperagents`：在论文评审或机器人奖励设计上演化的元代理，迁移到数学评分器任务上经过 **50** 代目标域生成评估（p.20；注意两者的计量单位不同）。
- **保持率、迁移与防作弊审计（§6.3–§6.4）**：`LIBERO-PRO` 扰动防背序列；`PAST-Bench`/`PATH-Bench` 开关历史记忆验净收益；`Kepler` 暴露源码读取与重建控制条件漏洞；`Auditing Harness Tampering` 警示修改评估器会扭曲记分。

![Table 4 Evaluation dimensions across 62 benchmarks](./images/table04-benchmarks.png)
Table 4（原文 p.17）：9 列（Benchmark/Study, Year, World properties: Visual/Physics, Evaluation outcomes: Execution/Task/Generalization/Retention, Resources）汇总 **62 个**资源（`15 + 13 + 14 + 20 = 62`）。关键信息：同时覆盖「物理/视觉保真 × 跨任务保持率 × 全成本资源」的基准几乎为零，是协同演化评测的核心缺口。

![Figure 11 Evaluation framework](./images/fig11-evaluation-framework.png)
![Figure 11 红框解读](./images/annotated/fig11-evaluation-framework-boxes.png)
Figure 11（原文 p.19）：协同演化评测总框架图，对应 Eq. (7) 与 §6.2–§6.4。关键信息：要求把归因矩阵、旧/新任务分开评测以及研发/部署分账成本打包为统一汇报协议。
- **`[1]` Component Attribution（左上 $2\times 2$ 矩阵）**：交叉配对原始/更新的 $W_0, W_1$ 与 $H_0, H_1$，在兼容接口与同任务/反馈/算力预算前提下分离 Baseline、单侧更新与耦合更新，从而计算 $\Delta_W, \Delta_H, I_{WH}$。
- **`[2]` Retention and Transfer（右上）**：严格切分 `Development tasks` 与接受修订版本 `v1`，分别在旧任务（`Retention`）检验是否遗忘、在未见任务/环境（`Transfer`）检验泛化，并显式记录目标期适配开销。
- **`[3]` Full-Cost Accounting（底部通栏）**：把**研发期**（Proposals · Trials · Validation）与**部署期**（Inference · Actions · Retries）分账，沿 Tokens / Time / Simulation / Physical interaction / Human input 五维计量。

### Limitations and Future Directions（§7）
- **世界模型效度与覆盖（§7.1）**：单视角遮挡与短轨迹存在模型不可辨识性（同一轨迹拟合多套摩擦/延迟/前置规则）；渲染器可能丢身份或凭空画出程序未执行的事件（`PROWBench`）。
- **反馈质量与归因风险（§7.2）**：`Phantom Guardrails` 表明错误归因后仍会保留有害补丁；**Wang (2026)** 在 **123 轮**机器人改进中发现，关系感知与早期技能失效即使过了局部检查仍阻塞整任务；修改评估器的系统必须引入独立客观结局（如物体位移而非抬升指令返回）。
- **协同演化稳定性与成本（§7.3）**：新 Harness 会访问未知状态、新预测器会改变熟悉动作的预期；被拒绝的候选同样消耗验证预算，因此需要 `RegenHarness` 式的任务边界版本发布与等成本采样基线对照。
- **迁移证据局限（§7.4）**：不同研究计量单位不可直接横比（`Voyager` 计提示迭代、`Hyperagents` 计元代理演化代数），应分开计量校准试错与正式任务尝试。
- **未来方向（§7.5）**：
  - **延迟收益隔离实验**：用完全相同的历史轨迹更新两份世界模型副本，仅给其中一份新 Harness 采到的诊断观测（例如接触力/第二视角），分别对独立观测测预测准确度、在新任务测决策收益。
  - **可持续 RSI**：追踪「哪些 Harness 修改解锁了有效观测 → 哪些观测暴露了错误规则 → 哪些修复提升了后续决策」，反过来优化改哪侧、怎么提议和怎么测试的元流程。

### 读者批判与启发（分析，非原文主张）
1. **核心承诺尚无本文自做实证闭环**：正文与摘要非常诚实地把「Harness 改观测是否真能提升下一轮世界模型修正（$I_{WH}>0$）」列为开放问题，但整篇 30 页没有任何一个受控 $2\times 2$ 原型实验（哪怕在简单仿真或 GridWorld 抽屉任务上跑出一次 $I_{WH}$）；读者需把它当作**概念坐标系与实验设计规范**，而非已证实的性能结论。
2. **数据与代码可用性承诺未兑现**：p.20 `Data and code availability` 声明文献检索日志、标注和作图脚本已托管至 GitHub，但 2026-12-29 实查 `main` 分支仅含 `README.md` 与 4 个展示动图，暂无法独立复核 `Fig. 3` 的 93/131 篇逐篇标注边界或重跑 `Fig. 4` 的聚类脚本。
3. **「可执行代码」的边界在真实连续物理上仍偏乐观**：全文频繁用「锁/开抽屉、夹爪接触」做直觉例子，但真实操控中连续摩擦、柔体形变、部分可观测遮挡与延迟传感器往往很难写成紧凑可修复的 Python 规则；`Executable-neural hybrids` 在 Fig. 3a 仅占 `2 / 7 / 9`，恰好说明打通「程序骨架 + 神经动力学/渲染」仍是硬骨头。
4. **对我们当前方向的直接借鉴**：
   - 把 `Fig. 11` 的 $2\times 2$ 矩阵和「研发期 vs 部署期五维成本分账」直接作为所有双侧协同演化/自改进实验的审稿自检门禁，防把算力或单侧涨分误归因给协同。
   - 在动作条件世界模型/具身评估设计里，参考 `Fig. 7` 把「任务完成」与「预测一致」并行独立核验，并用独立客观状态而非命令回包作为终态裁判。
   - 在 `Fig. 3` 所示稀疏地带（`Executable-neural hybrids` + `Verification` 驱动 `Explicit updater`）找新选题时，可重点结合 `Table 4` 的评测缺口补齐「物理一致性 × 保持率 × 全成本」三联指标。

---

## Verified BibTeX

来源：`https://arxiv.org/bibtex/2612.32888`（2026-12-29 核对）

```bibtex
@misc{xu2026code2anythingagentharnessworld,
      title={Code2Anything: Agent Harness and World Model Co-Evolution},
      author={Ziyang Xu and Wei Wu and Zeyu Zhang and Ling Shao and Hao Tang},
      year={2026},
      eprint={2612.32888},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.32888},
}
```
