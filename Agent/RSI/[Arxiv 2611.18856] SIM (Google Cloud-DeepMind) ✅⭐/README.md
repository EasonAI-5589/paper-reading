# SIM: Self-Improvement Memory Enables Continual Recursive Self-Improvement

| 元信息 | |
|---|---|
| **标题** | Self-Improvement Memory Enables Continual Recursive Self-Improvement |
| **作者** | Xin Yu*（1,4）, Fei Xia（1）, Jiaqi Pan（1）, Youbao Tang（1）, Chengzhi Liu（1）, Adams Yu（2）, Sicong Jiang（2）, Yanfei Chen（3）, Lingzhou Xue（4）, Ting Yu（1）（* 在 Google 实习期间完成；通讯作者 `xinyulucas@gmail.com`） |
| **机构** | （1）Google Cloud AI、（2）Google DeepMind、（3）Google Cloud AI Research、（4）The Pennsylvania State University |
| **发表** | arXiv 预印本（v1 2026-11-13，v2 2026-11-29，`cs.LG`，35 页；未见会议发表信息） |
| **arXiv** | [arXiv:2611.18856](https://arxiv.org/abs/2611.18856) |
| **代码 / 数据** | 原文正文与附录未公开 SIM 实现代码与官方仓库链接；实验采用公开基准与既有开源种子 Harness（Terminal-Bench 2.1 / 4、Meta-Harness 分类环境、RRSI 的 Workspace/Engineering 环境与 ReAct toolbelt 种子、AHE 种子、Terminus-2） |
| **类型** | 方法与实证论文（面向 Harness 优化器的持续递归自改进设定 CRSI + 按根因组织的结构化自改进记忆 SIM） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整精读 + 全图表高分辨率裁剪与红框视觉核验（2026-12-03 通读 `2611.18856v2` 全部 35 页，涵盖正文 Sec 1–5、Limitations & Ethics Statement，以及 Appendix A 扩展相关工作、Appendix B 基准与评测口径、Appendix C 实验配置、Appendix D SIM 实现与 JSON 结构、Appendix E 补充数值与消融、Appendix F 跨领域案例与机制复用图谱）。

## 一句话总结

**SIM** 针对“固定模型与基准下进化出的 Agent Harness 在切换数据集或基座模型后常发生负迁移（直接搬用最多比未进化种子低 `5.48` 分），且仅靠最终代码无法解释历次改动动机与成败证据”的痛点，提出持续递归自改进设定 **CRSI** 与面向 **Harness 优化器（Proposer / Selector）而非任务策略** 的结构化**自改进记忆（Self-Improvement Memory, SIM）**——按复发性根因组织历史，完整记录每次被采纳改动的修改内容、理由、评测前修复预测、评测后实测修好/未修好的题目清单及来源上下文（模型、基准、轮次），并在迁移后随新尝试持续追加。在编码、文本分类、工作空间与工程设计四大领域、匹配起点与预算的受控对比中，Full SIM 在 **6 组跨数据集设定（超 Harness Transfer `2.43–4.35` 分）与 4 组 Opus 5.5 → Gemini 3.8 Flash 跨模型设定（超 Harness Transfer `3.60–11.33` 分）中全部拿到最高最终分**，并在编码领域 **10 组独立源运行的配对续跑中 9 胜 1 负，均值领先 `+2.36` 分（$p = 0.003$）**；但读时也需留意：SIM 仅记录被选中改动、全量注入无检索截断、实验未拆解“继承源记忆”与“目标期启用 SIM”的各自贡献，且跨四代 Gemini 接力在最强代 `Gemini 4 Argon` 上反略低于从零重跑（`94.8` vs `95.6`）。

## 核心贡献

1. **形式化持续递归自改进设定 CRSI（Sec 3.1，Figure 1 & Figure 6）**：将常规固定设定下的 Harness RSI 拓展为“保持可执行接口兼容的前提下，在**跨数据集（策略固定）**或**跨模型（基准与切分固定）**切换后继续演化”，兼容现有 proposer–evaluator–selector 外环流程，并建立了匹配起点 Harness、轮数与候选预算的四条件受控评测框架。
2. **提出面向优化器的结构化自改进记忆 SIM（Sec 3.2–3.3，Figure 2，Appendix D）**：区别于服务任务执行策略的记忆（如 Reflexion、Voyager、ReasoningBank、ACE），SIM 服务于外层 Harness 工程师（Proposer 与 Selector），按根因假设 $c_i$ 归档所有被采纳尝试的 `(改动与理由 a_ij, 预测与实测结果 o_ij, 来源上下文 p_ij)`；评测前强制写下预期修复的任务清单、评测后核对 `fixed`/`missed`，即使后续改动覆盖或撤回旧实现，历史记录仍永久留存。
3. **跨四领域受控实证、10 组配对显著性检验与机制复用图谱（Sec 4，Tables 1–8，Figures 3–12）**：在 Coding、Text Classification、Agentic Workspace、Engineering Design 四个领域验证了 Full SIM 一致优于冷启动、仅迁移 Harness 与仅保留根因（Problem-Only），给出 10 组独立源运行的配对显著性证据（$t(9)=4.06, p=0.003, d_z=1.28$），并通过附录案例提炼出跨数据集与跨模型时的四类机制迁移规律（Table 8）。

## 对我们的用处

- **Harness / Skill 演进必须“产物 + 因果账本”一起交付**：跨模型升级或跨任务迁移时，仅保留最终版 Harness 代码或 Skill 指令极易引发两种事故——要么保留已经过时的模型特化补丁造成负迁移（如 Opus → Gemini 四域全员开局掉分），要么在缺乏背景时盲目修改继承来的核心护栏导致死锁或删掉关键规则（如 Engineering 中无 SIM 组首轮就回退了源指导语，Coding 中无 SIM 组两度修补自己改出的死锁）。把每次迭代的**根因、修改理由、评测前预测、实测 `fixed`/`missed` 与来源上下文**结构化沉淀成伴随文件，能显著降低后续演进的盲改风险。
- **“先预测再核验 + 失败/回退也留账”的记录范式可直接复用**：SIM 强制在评测前写 `predicted`、评测后写 `fixed`/`missed`，并在改动后续被改回后依然保留旧尝试记录（如 `P8`），天然对抗“只看最终代码产生幸存者偏差”的问题。工程实践中可将其与 [RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/) 结合，**额外补充被拒绝的失败候选记录**，补足 SIM 只记采纳项的短板。
- **跨任务与跨模型迁移审计清单（借鉴 Table 8）**：换数据时重点重检“完成判据与阈值”（底层执行/检索骨架多可直接复用）；换模型时重点重检“输出解析修复、解码契约与干预触发频率”（稳定环境观察层多可复用）。
- **实验设计参考——区分“单次运行多次 rollout”与“独立演化轨迹方差”**：论文在 Appendix C.4 明确区分 task rollouts（估计单条 Harness 的执行表现）与 independent RSI runs（估计优化过程本身的随机方差），并用 10 组配对独立源运行做配对 $t$ 检验与精确符号秩检验，这套口径非常适合评估任何自进化系统。

---

## 1. 动机、CRSI 问题定义与 SIM 架构（Sec 1–3 & App. C.3, D）

### 1.1 为什么“只把进化好的 Harness 搬过去”不够？

现有 Harness 递归自改进（RSI）研究大多在固定模型与固定基准上运行。当业务面临**换模型**（多模型共用一套 Harness 或模型代际升级）或**换数据**（同策略面对新任务分布）时，直接迁移源阶段进化出的 Harness $H_S$ 常出现明显负迁移（Sec 1, p.2）：
- **换模型时**：在 Workspace 任务上，用 `Claude Opus 5.5` 进化出的 Harness 直接交给 `Gemini 3.8 Flash` 执行，起点分数仅为 `68.41`，比 `Gemini` 的未进化种子 `73.89` 还低 **`5.48` 分**（Figure 1b & Figure 4c）。
- **换数据时**：在文本分类 `FewShotAll` 设定下，源阶段三数据集上提分 `+6.41` 的 Harness 迁到八数据集目标套件后，起点仅为 `72.92`，低于未进化种子的 `75.72`（Figure 3d）。

根本症结在于：**最终代码只呈现“现在长什么样”，不回答三个关键问题**——（1）某个机制当初为什么被加入？（2）原本预期修哪几道题？（3）实测到底修好了哪些、哪些没修好？缺失这份演化上下文，目标阶段的优化器要么重复踩坑，要么在不知情的情况下破坏或误删仍有价值的继承组件。

![Figure 1: Continual improvement beyond direct transfer](images/fig1-crsi-overview.png)

*Figure 1（原文 p.1）：(a) 直接迁移 vs 带 SIM 的 CRSI 范式，覆盖跨数据（四领域，策略固定）与跨模型（跨家族、跨代际、多模型共享，基准与切分固定）；(b) 跨模型工作空间续跑对比——从同一个 Opus 进化出的 Harness（起点 `68.41`）出发，相同轮数与候选预算下，带 SIM 升至 `84.75`，不带 SIM 仅至 `73.42`。*

### 1.2 问题形式化与四组受控对比条件（Sec 3.1 & 3.3，Figure 6）

沿用 [Meta-Harness](../%5BArxiv%202603.28052%5D%20Meta-Harness%20%28Stanford%29%20%E2%AD%90/) 设定，令一个环境设定为 $\sigma = (M, \mathcal{X})$，其中 $M$ 为权重冻结的策略模型，任务集切分为互不相交的演化集 $\mathcal{X}^{\text{evo}}$ 与留出评测集 $\mathcal{X}^{\text{eval}}$，**只有 $\mathcal{X}^{\text{evo}}$ 的得分与轨迹允许进入优化闭环**。一轮 RSI（共 $N$ 轮）由三个角色组成（Eq. 1, p.3）：
- **Evaluator**：在 $\mathcal{X}^{\text{evo}}$ 上用当前 Harness $H_t$ 运行冻结策略 $M$，返回分数、轨迹与报错 $F_t$，同时将代码、日志、diff 记入本轮运行常规历史 $\mathcal{D}_t$。
- **Proposer $\mathcal{P}$**：读取 $H_t, F_t, \mathcal{D}_t$，每轮提出 $k$ 个候选 Harness $\mathcal{C}_t = \mathcal{P}(H_t, F_t, \mathcal{D}_t)$。
- **Selector $\mathcal{S}$**：先在执行前预筛候选（被筛掉的候选不消耗 rollout 评测），再综合评测反馈 $F_t^{\mathcal{C}}$、复杂度、领域特化度与回归风险择优留存 $H_{t+1} = \mathcal{S}(H_t, F_t, \mathcal{C}_t, F_t^{\mathcal{C}})$；若无候选被接受则保持 $H_{t+1} = H_t$。

在 **CRSI** 中，源阶段在 $\sigma_S = (M_S, \mathcal{X}_S)$ 跑完产出 $(H_S, \mathcal{M}_S)$，目标阶段在兼容可执行接口的新设定 $\sigma_T = (M_T, \mathcal{X}_T)$ 续跑：
- **跨数据集 CRSI**：$\mathcal{X}_S \neq \mathcal{X}_T, \; M_S = M_T$；
- **跨模型 CRSI**：$M_S \neq M_T, \; \mathcal{X}_S = \mathcal{X}_T$。

为严格分离“起始代码”与“演化记忆”的贡献，论文在匹配目标策略、任务集、轮数 $N$ 与候选数 $k$ 的前提下对比四种条件（Sec 3.3 & App. C.3，Figure 6）：

![Figure 6: Transfer conditions](images/fig6-transfer-conditions.png)

*Figure 6（原文 Appendix C.3，p.20）：四种对比条件。后三种均从同一个源进化 Harness $H_S$ 起步，且各自指定的记忆条件贯穿整个目标 RSI 过程（同时所有条件均保留常规目标期运行历史 $\mathcal{D}_t$）。*

### 1.3 SIM 架构与外环工作机制（Sec 3.2，Figure 2，Appendix D）

![Figure 2 编号红框标注](images/annotated/fig2-sim-loop-boxes.png)

*Figure 2（原文 p.4，红框标注版；[原图](images/fig2-sim-loop.png)）：SIM 嵌入 Agentic 外层自改进闭环的数据流总览。留出集 $\mathcal{X}^{\text{eval}}$ 始终在闭环之外。*

对照红框 `[1]`–`[5]` 拆解外环运作与 SIM 实现细节：

- **`[1]` 演化集评测与常规历史 $\mathcal{D}_t$**：Evaluator 仅在 $\mathcal{X}^{\text{evo}}$ 上执行冻结策略 $M$ 与当前 Harness $H_t$，输出当轮反馈 $F_t$，并把原始代码、日志与 diff 写入单次运行内部的常规历史 $\mathcal{D}_t$（所有对比条件都有 $\mathcal{D}_t$，但源运行历史只能经由 SIM 传入目标运行）。
- **`[2]` 带 SIM 咨询的 Proposer $\mathcal{P}$**（Eq. 3）：$\mathcal{C}_t = \mathcal{P}(H_t, F_t, \mathcal{D}_t; \mathcal{M}_t)$。每轮将**完整 SIM 账本直接放入系统提示词（不做检索、不做截断）**。Proposer 生成 $k$ 个候选改动时，必须为每个提案指定它对应已有根因还是新建根因，并在**评测前**写下预期能修好的具体任务列表 `predicted` 存入变更清单（App. D.1）。
- **`[3]` 带 SIM 咨询的 Selector $\mathcal{S}$**（Eq. 3）：$H_{t+1} = \mathcal{S}(H_t, F_t, \mathcal{C}_t, F_t^{\mathcal{C}}; \mathcal{M}_t)$。Selector 同样读取完整 SIM，先静态预筛候选再结合实测反馈择优，并在选定后将本轮结果写回 SIM（青色箭头）。
- **`[4]` Self-Improvement Memory $\mathcal{M}_t$ 本体与更新规则**（Eq. 2 & App. D）：
  - **数据结构**：以复发性根因假设 $c_i$（如“无执行验证即过早结束”）为键组织条目：
    $$m_i = \big(c_i,\; [(a_{ij}, o_{ij}, p_{ij})]_j\big), \qquad \mathcal{M}_t = \{m_i\}$$
    每次尝试记录改动与理由 $a_{ij}$、评测前预测与评测后实测结果 $o_{ij}$、来源上下文 $p_{ij}$（领域、基准、策略模型、轮次）。
  - **只记采纳、不丢历史**：只有被 Selector 选中的候选才会形成更新项 $e_t$ 并通过 $\mathcal{M}_{t+1} = \mathcal{U}(\mathcal{M}_t, e_t)$ 追加到对应根因条目或新建条目（若本轮未采纳任何候选，则 $e_t = \emptyset$，记忆不变）。即使某次被选改动出现回归或完全没修好预期任务，也照实记入 `missed`；即使该代码后来被后续轮次覆写或撤销，历史记录仍永久保留。
  - **无额外嵌入模型的条目匹配（App. D.1）**：由 Proposer 自身判断新诊断是否匹配已有根因；当根因文本**完全一致**时做确定性合并，保留全部尝试记录，并在 JSON 的 `aliases` 中记录合并映射（如 `P6 → P5`）。
  - **JSON 存储字段（App. D.3）**：单文件 JSON 顶层含 `next_id`、`carried_from`（记录源运行与目标运行）、`aliases`、`problems[]`；每条 problem 含 `{id, name, opened_round, attempts[]}`；每条 attempt 含 `{round, sample, accepted, backfilled, what, files, predicted, fixed, missed, passed, total, domain}`。
  - **给优化器的 8 条 SIM 使用指引（App. D.2）**：将条目视作先验经验而非死规矩；先核查 `domain`/基准/模型来源；复用根因推理但在换数据/换模型后重估具体实现；有新证据时大胆修改、替换或覆写旧改法；仅在有新证据时重探已试过的方向；相似设定下更看重任务级证据，数据与模型双变时降低其权重。
- **`[5]` 留存 Harness $H_{t+1}$ 与跨轮迭代**：若本轮选出优胜候选则更新为 $H_{t+1}$，否则维持 $H_t$ 进入下一轮，共执行 $N$ 轮。

---

## 2. 实验设置、基准清单与源阶段基线（Sec 4.1 & App. B–C, E.1）

### 2.1 四领域基准、切分与评测口径（App. B，Table 4）

![Table 4: Benchmark inventory](images/table4-benchmarks.png)

*Table 4（原文 Appendix B，p.18）：四领域源（S）/ 目标（T）基准任务数、rollout 预算与评测指标汇总。*

关键协议细节（Appendix B–C）：
1. **数据切分与防泄漏（App. B.2）**：所有基准按约 50/50 **无分层均匀随机**切分为互不相交的 `Evolve` 与 `Held-out` 两半（奇数题时 `Evolve` 取偶数）。留出集分数与轨迹绝不传入 Proposer、Selector 或 SIM。
2. **Rollout 与失败计分规则（App. B.2–B.6）**：
   - 主实验与 10 组配对实验均对每题跑 **5 次 rollout**（全部计入分母，不剔除任何题或 rollout；Coding 中因容器/基建报错失败的 rollout 留在分母记 `0` 分）。
   - **Text classification**（App. B.4）：源套件合并 LawBench、Symptom2Disease（Gretel 版）、USPTO-50k（共 412 题）；目标套件合并源阶段完全未见的 8 个数据集（AG News、GoEmotions、Banking77、Financial PhraseBank、SciCite、TweetEval-Hate、Amazon5、SciTail，共 1,000 题）。任务策略的示例记忆只从训练/演化集读取，5 次重复评测每次从同一初始示例记忆启动（与服务优化器的 SIM 严格分离）；得分按样本等权池化准确率计算。
   - **Agentic workspace**（App. B.5）：源为 Harvey LAB，目标为 JobBench（加权 rubric）、GDPval（对比专家交付物的胜率）与 APEX-Agents（rubric pass@1）三个基准**联合演化、等权三分之一均值**汇报。注意本文统一使用 **`Gemini 3.8 Flash` 作为全部工作空间基准的 LLM 裁判**（与 RRSI 原文的混合裁判配置和 GDPval 投票面板不同）。
   - **Engineering design**（App. B.6）：源为 EngDesign（二值验证器通过率），目标为 Frontier-Eng（复用 EngDesign 的 runner 与 MCP 网关，按冻结阈值映射金/银/铜牌为 `1.00 / 0.67 / 0.33`，无 LLM 裁判）。Frontier-Eng 包含 7 个源自 EngDesign 的重叠子题，沿用 RRSI 规则将其**赋 0 分但保留在原始分母中**。
3. **模型、种子与预算（App. C.1–C.2）**：
   - 跨数据集主实验：源与目标策略均为 `Gemini 3.8 Flash`；跨模型家族实验：源策略为 `Claude Opus 5.5`，目标策略为 `Gemini 3.8 Flash`（同用 Table 4 中的 `T` 基准与切分）。主实验中 **Proposer 与 Selector 始终由 `Gemini 3.8 Flash` 担任**（哪怕策略是 Opus）。
   - 种子 Harness：Coding 用极简 AHE 种子与 Harbor 的 Terminus-2；Text cls. 用 NoMemory 与 FewShotAll；Workspace（6 文件 1,743 行）与 Engineering（7 文件 1,857 行）采用 RRSI 的 MCP ReAct toolbelt 代理。
   - 优化预算：每次源/目标 RSI 固定 **$N = 10$ 轮、每轮 $k = 5$ 个候选**。单轮 Coding 约耗时 **4 小时**（其中 1.7h 评测 + 34min 采样候选）。**实验匹配轮数与候选数，但不同方法的 token 消耗与实际耗时可能不同**（App. C.1）。

### 2.2 源阶段 RSI 基线表现（App. E.1，Figure 7）

![Figure 7: Source RSI with Gemini 3.8 Flash](images/fig7-source-rsi.png)

*Figure 7（原文 Appendix E.1，p.23）：源阶段 RSI（Gemini 3.8 Flash）在 6 组设定上的 Evolve 与 Held-out 源集得分。所有 6 组在源留出集上均取得 `+2.75` 至 `+6.41` 分的真实提升，且 5/6 组留出集涨幅高于演化集（唯一例外是 FewShotAll：`+6.41` vs `+6.60`）。然而这并不保证迁到目标域后起点更高。*

---

## 3. 主实验结果拆解（Sec 4.2–4.3 & App. E.2）

### 3.1 跨数据集 CRSI：6 组设定全胜与负迁移逆转（Sec 4.2，Figure 3 & Table 5）

![Figure 3: Cross-dataset CRSI](images/fig3-cross-dataset.png)

*Figure 3（原文 p.7）：跨数据集 CRSI（策略固定为 Gemini 3.8 Flash）在 6 组设定上目标留出集 Before（空心柱）与 After（实心柱）对比。精确数值见下方 Table 5。*

![Table 5 编号红框标注](images/annotated/table5-cross-dataset-boxes.png)

*Table 5（原文 Appendix E.2，p.23，红框标注版；[原图](images/table5-cross-dataset.png)）：跨数据集 6 组设定的目标留出集精确得分。*

对照红框 `[1]`–`[3]` 拆解核心发现：
- **`[1]` 仅迁 Harness（Harness Transfer）表现参差，甚至不如冷启动**：在 6 组设定中，不带 SIM 的续跑在 `Coding / Terminus-2` 上 10 轮原地踏步（`19.39 → 19.39`），在 `Text cls. / NoMemory` 上反而轻微退步（`71.40 → 71.00`，低于 Cold Start 的 `72.00`）；在 `Text cls. / FewShotAll` 上，源进化 Harness 开局即负迁移（`72.92` vs 种子 `75.72`，低 `2.80` 分），续跑 10 轮后仅到 `74.12`，依旧跑输 Cold Start（`75.92`）。
- **`[2]` 仅留根因名（Problem-Only Memory）不稳定**：相比 Harness Transfer，只保留根因名而不留修改历史与实测证据，效果区间横跨 **`-1.82` 分到 `+2.40` 分**——例如在 `Coding / AHE` 上从 `20.61` 掉到 `18.79`（反而不如不带记忆），在 `Engineering / ReAct` 上与无记忆持平（`42.61`），说明**脱离“试过什么、修好了没”的纯根因标签不足以稳定指导续跑**。
- **`[3]` Full SIM 在全部 6 组设定中均获最高终值**：相对同起点的 Harness Transfer 领先 **`2.43–4.35` 分**（Coding/AHE `+4.24` 至 `24.85`，Terminus-2 `+2.43` 至 `21.82`，NoMemory `+2.60` 至 `73.60`，FewShotAll `+3.80` 至 `77.92`，Workspace `+2.82` 至 `87.89`，Engineering `+4.35` 至 `46.96`）；相对 Problem-Only 领先 **`0.20–6.06` 分**（最小优势为 NoMemory 的 `+0.20`，最大优势为 Coding/AHE 的 `+6.06`）。在 `FewShotAll` 上，Full SIM 是唯一成功逆转负迁移起点并显著反超 Cold Start（`+2.00` 分）的方法。

### 3.2 跨模型家族 CRSI：Opus 5.5 → Gemini 3.8 Flash（Sec 4.3.1，Figure 4 & Table 6）

![Figure 4: Cross-model CRSI](images/fig4-cross-model.png)

*Figure 4（原文 p.7）：基准与切分固定、策略从 Claude Opus 5.5 切换至 Gemini 3.8 Flash 的跨模型 CRSI 对比。精确数值见下方 Table 6。*

![Table 6 编号红框标注](images/annotated/table6-cross-model-boxes.png)

*Table 6（原文 Appendix E.2，p.24，红框标注版；[原图](images/table6-cross-model.png)）：Opus 5.5 → Gemini 3.8 Flash 跨模型四领域精确得分。*

对照红框 `[1]`–`[4]` 拆解：
- **`[1]` 跨模型直接迁移 4/4 全员负迁移**：把 Opus 进化好的 Harness 直接交给 Gemini 执行，四个领域开局分数**全部低于 Gemini 自身未进化种子**——Coding/AHE `13.94` vs `16.36`（`-2.42`）、Text cls./FewShotAll `77.72` vs `78.32`（`-0.60`）、Workspace `68.41` vs `73.89`（`-5.48`）、Engineering `34.78` vs `39.13`（`-4.35`）。这坐实了“针对强模型交互特化的 Harness 直接平移给另一模型家族几乎必然水土不服”。
- **`[2]` 无记忆续跑（Harness Transfer）在 3/4 领域仍追不上冷启动**：10 轮目标 RSI 后，Coding（`18.18 < 19.39`）、Text cls.（`80.20 < 82.72`）与 Workspace（`73.42 < 82.98`，差了 `9.56` 分！）全都打不过从原始种子冷启动的 Gemini，只有在 Engineering 上超过 Cold Start（`42.61 > 40.87`）。
- **`[3]` Problem-Only Memory 明显好于无记忆，但仍受限于无历史细节**：在四个领域上较 Harness Transfer 提升 `1.12–5.80` 分，但在 Text cls.（`81.32 < 82.72`）和 Workspace（`79.22 < 82.98`）仍未能追平 Cold Start。
- **`[4]` Full SIM 4/4 全面夺冠并彻底扭转开局劣势**：超越 Harness Transfer **`3.60–11.33` 分**，超越 Problem-Only **`1.21–5.53` 分**，且四域全部反超 Cold Start——Workspace 从 `68.41` 一举拉升至 **`84.75`**（净涨 `+16.34` 分，超 Harness Transfer `+11.33` 分），Engineering 从 `34.78` 升至 **`50.43`**（净涨 `+15.65` 分，超 Cold Start `+9.56` 分）。

### 3.3 跨模型代际接力（Sec 4.3.2 & App. C.5，Table 1）

![Table 1: Success rates across Gemini generations](images/table1-generations.png)

*Table 1（原文 p.6）：在固定 TB2.1 上沿四代 Gemini（2.5 Flash → 3.5 Flash → 3.8 Flash → 4 Argon）顺序接力演化，与每代独立冷启动（Fresh RSI）的对比（保留一位小数）。*

- **首代结果（Gemini 2.5 Flash）**：两者同从 seed 起步，仅测单阶段开启 SIM 的效果——CRSI 比 Fresh RSI 高 **`+1.0` 分**（`22.4` vs `21.4`）。
- **后三代迁移接力**：在 `3.5 Flash`（`76.8` vs `73.3`，**`+3.5`**）与 `3.8 Flash`（`90.5` vs `88.9`，**`+1.6`**）上，继承前代 Harness + SIM 的 CRSI 均明显优于重新进化；**但在最强代 `Gemini 4 Argon` 上，CRSI（`94.8`）反而比 Fresh RSI（`95.6`）低 `0.8` 分**。这一诚实反例值得高度关注（见第 6 节批判）。

### 3.4 多模型共享单一 Harness（Sec 4.3.3 & App. C.6，Table 2）

![Table 2: One harness for multiple models](images/table2-shared-harness.png)

*Table 2（原文 p.8）：在文本分类 8 数据集目标套件上，跨 Grok 4.20 Reasoning、Claude Opus 5.5、Gemini 3.8 Flash 三模型等权均值对比。*

- **单模型进化直接共用（S3）跨迁严重掉分**：分别只用某一模型进化再给三模型共用，Held-out 均值仅 `66.84–72.24`，甚至全部不如未进化的共享种子 B2（`73.28`）。
- **顺序接力 CRSI（S1）与联合综合（S2）**：按弱到强顺序（Grok → Gemini → Opus）传递 Harness + SIM 的 `S1` 拿到 `74.20`（高于共享种子但低于各模型独立定制 B1 的 `75.20`）；每轮汇集三模型轨迹反馈共同更新一套 Harness 的 `S2` 拿到 **`75.24`**，在留出集上追平每模型各维护一套 Harness 的 B1（`75.20`），全集 `All` 达 `77.08`。作者也严谨注明该表为单次描述性实验且未对比优化成本（App. C.6）。

---

## 4. 统计显著性、演化动态、源保持与消融分析（Sec 4.4 & App. E.3–E.4）

### 4.1 10 组独立源运行的配对 Coding 显著性检验与逐轮动态（Table 3 & Figure 5）

由于单次优化运行可能受演化过程随机性影响，作者在 `Coding / Terminus-2`（`TB2.1 → TB4`）上进行了**10 次完全独立的源 RSI 运行**，从产出的 10 份独立源 Harness 出发，各自配对启动两条 10 轮 TB4 续跑（一条带该源运行的 SIM 并持续更新，一条不带 SIM，其余条件完全一致），以独立源运行为统计分析单元（Sec 4.4 & App. C.4）。

![Table 3: Paired coding continuations from ten independent source runs](images/table3-paired-coding.png)

*Table 3（原文 p.8）：10 组独立 Terminus-2 源运行在 TB4 留出集上的配对续跑结果。*

![Figure 5 编号红框标注](images/annotated/fig5-coding-dynamics-boxes.png)

*Figure 5（原文 p.9，红框标注版；[原图](images/fig5-coding-dynamics.png)）：TB2.1 → TB4 编码演化逐轮留出集得分曲线（非 running max，每轮展示真实留存版本得分）与 10 组配对净优势。*

对照红框 `[1]`–`[3]` 拆解关键结论：
- **`[1]` AHE 种子逐轮动态（Fig 5a）**：Full SIM 在第 1–10 轮始终领跑或并列第一，**到第 5 轮就超过了最强对照组（Harness Transfer）跑满 10 轮才达到的终值 `20.61`**，最终爬升至 **`24.85`**；而 Problem-Only 几乎全程横盘（终值 `18.79`）。
- **`[2]` Terminus-2 种子逐轮动态（Fig 5b）**：Full SIM **仅用 2 轮**就跃升至高于最强对照组终值（`20.61`）的水平并一路领跑至 `21.82`；反观 Harness Transfer 在第 1 轮还先跌了一次，跑满 10 轮仅回到起点 `19.39`。
- **`[3]` 10 组配对统计检验（Fig 5c & Table 3）**：从相同的平均起点 `18.36` 出发，不带 SIM 均值升至 `19.33`（`+0.97`），带 SIM 均值升至 **`21.70`**（`+3.34`）。**10 对中 SIM 赢 9 对、仅 Run 8 负 `-0.61`**（单对最大优势为 Run 4 的 `+5.46`、Run 9 的 `+4.85`）；配对均值差 **`+2.36` 分**，95% 置信区间 **`[1.05, 3.68]`**，双侧配对 $t(9) = 4.06, \; p = 0.003$，精确符号秩检验（枚举全部 $2^{10}$ 种符号分配）$p = 0.006$，配对效应量 $d_z = 1.28$。这是全篇最硬的统计证据。

### 4.2 源任务性能保留：续跑目标域时有没有严重遗忘源域？（App. E.3，Figure 8）

![Figure 8: Source scores during target RSI](images/fig8-source-retention.png)

*Figure 8（原文 Appendix E.3，p.24）：Coding（TB2.1 → TB4，AHE 种子）目标 RSI 期间，每轮留存 Harness 回到源留出集 TB2.1（45 题、225 rollouts，单个 rollout 折合 `0.44` 分）的实测保留曲线。*

- 三条迁移线同从 `90.22` 起步。跑完 10 轮 TB4 后：**Full SIM 终值 `88.89`（仅丢 `3/225` 个成功 rollout，全程最低 `88.44`）**，Problem-Only 终值 `88.44`（丢 4 个），Harness Transfer 终值 `87.56`（丢 6 个，且在第 2 轮曾大幅下挫至 `86.67`）。
- 结合目标域涨幅看：Full SIM 与 Problem-Only 对源任务的遗忘控制相近，但 **Full SIM 在目标 TB4 上大涨 `+6.67` 分，而 Problem-Only 几乎原地踏步仅涨 `+0.61` 分**——说明 SIM 并非靠“什么都不改”来保源分，而是在保护源能力的同时做出了更精准的目标域扩展。

### 4.3 优化器（Harness Agent）模型强弱消融（App. E.4.2，Table 7）

![Table 7: Source RSI with Gemini 3.8 Flash vs Claude Opus 5.5 as harness agent](images/table7-harness-agent.png)

*Table 7（原文 Appendix E.4.2，p.25）：在 TB2.1 源 RSI 中将 Proposer & Selector 从 Gemini 3.8 Flash 替换为 Claude Opus 5.5 的对比。*

- 将外层优化器换成更强的 `Claude Opus 5.5` 后，Evolve 与 Held-out 均有所抬升，但留出集差距显著依赖种子：`AHE` 极简种子上 Opus 高 `+1.06` 分（`91.28` vs `90.22`），而在相对成熟的 `Terminus-2` 种子上仅微涨 `+0.05` 分（`91.61` vs `91.56`，尽管 Evolve 集多涨了 `+3.12` 分，提示更强优化器在演化集上也有轻微过拟合倾向）。

---

## 5. 案例解剖与跨领域机制复用图谱（Appendix F）

Appendix F 用大量一线代码片段与原始存储 JSON 还原了 SIM 在真实演化中的作用机理，远比抽象论述更有说服力。

### 5.1 源阶段问题修复与 `P5 → P8` 完成门控跨数据演化（App. F.1–F.3，Figures 9–11）

在 `TB2.1` 源阶段（App. F.1–F.2），RSI 发现了三类典型 Harness 缺陷：命令传输超长静默丢失（22.8 KB 超出 ~16 KB 限制 → 拆成 2,048 字符分块，任务 `adaptive-rejection-sampler` 成功率 `1/5 → 5/5`）、C 代码未转义双引号导致 JSON 解析失败（补回退修复器），以及最核心的 **`P5` 过早宣布完成**：种子 `Terminus-2` 的完成确认只问模型“你确定完成了吗？”而不查执行证据。源 RSI 在第 6、8、10 轮三次迭代构建了 275 行的跨轮状态机 `execution_gating_interlock.py`（4 条拒签路径 + 连续拒签上限 3 次防锁死），将 `configure-git-webserver` 和 `circuit-fibsqrt` 均从 `1/5` 拉至 `5/5`。

![Figure 9: SIM entry P5 as carried into target run](images/fig9-sim-entry-p5.png)

*Figure 9（原文 Appendix F.2，p.28）：带入目标运行的原始 SIM 条目 `P5`（`domain: "coding_enriched"`），完整保存了源阶段 r6、r8、r10 三次采纳改动的 `what`（存储时截断）、涉及文件、预测任务与实测 `fixed`/`missed`。*

当该 Harness 迁到 `TB4` 后，遇到优化题 `photonic-waveguide-routing`：自带的 `check_routing.py` 只检验约束**可行性**，而真实得分取决于路径代价**最优性**。智能体写出一个很差但可行的方案、跑通校验脚本后无报错退出——源门控 4 条规则全部放行！此时目标 RSI 读懂 `P5` 后，**没有推翻原状态机**，而是新建了目标原生的条目 **`P8`**（`domain: "tb4"`），并在 R2 加入软提示、R4 尝试加第 5 条硬阻断路径（后续轮次发现阻断效果不佳又改回“只阻断显式不可行、对次优仅告警”，但 R4 的尝试及 `0/2` 失败记录完整留在 `P8` 中）：

![Figure 10: SIM entry P8 opened in target RSI](images/fig10-sim-entry-p8.png)

*Figure 10（原文 Appendix F.2，p.29）：目标 RSI 在第 2 轮新建的 SIM 条目 `P8`。值得注意：R2 与 R4 两次改动虽被 Selector 采纳（综合演化集表现通过），但对其预测靶点 `photonic-waveguide-routing` 与 `production-planning` 均是 `fixed: []`，SIM 如实记下未解状态，且在 R4 硬阻断后来被覆写后仍保留该失败尝试。*

对比同一份继承门控在**有 SIM vs 无 SIM** 下 R1–R9 的真实编辑史（Figure 11b），机制差异一目了然：

![Figure 11: Target gains and edit histories with and without SIM](images/fig11-edits-comparison.png)

*Figure 11（原文 Appendix F.3，p.30）：(a) 6 组跨数据集目标域净增益对比；(b) Terminus-2（TB2.1 → TB4）R1–R9 留存编辑对照——有 SIM 组 8 次增量式扩展门控与传输，而无 SIM 组在不知道门控来历的情况下强行加严门控，导致 R3 和 R7 两度被迫修补自己改出的完成死锁，且在 R3 理由里把源阶段继承来的门控误归因为自己 R1 写的。*

### 5.2 同一根因跨阶段持续累积正负证据：`P3`（App. F.4，Figure 12）

![Figure 12: SIM entry P3 across source and target RSI](images/fig12-sim-entry-p3.png)

*Figure 12（原文 Appendix F.4，p.32）：SIM 条目 `P3`（交付物内部正确但违反验证器外部契约）跨越源 TB2.1（R4 系统提示词：`1/4` 修复）与目标 TB4（R5 验证层清单：`0/2` 修复；R6 防御契约检测：`1/2` 修复），在同一根因下保留跨阶段的尝试、成败与未解题清单。*

### 5.3 四领域 × 双切换维度的机制复用全景（App. F.5，Table 8）

![Table 8: Mechanism reuse across datasets and models](images/table8-mechanism-reuse.png)

*Table 8（原文 Appendix F.5，p.31）：跨四领域在“换数据集”与“换模型”下的机制复用分类（直接复用 / 适配后复用 / 继承并扩展 / 强设定依赖或闲置移除）。*

Table 8 提炼出极有工程价值的一条总规律（App. F.5.4, p.34）：
- **换数据集**改变的是**“何为充分完成证据”与数据格式假设**（如 Coding 从执行报错扩展到最优性审计；Text cls. 的 BM25 索引骨架复用但 SMILES 规范化闲置；Workspace 从扫描文件系统改为追踪 `write_file` 调用历史；Engineering 从单次检查升级为持续 checkpointing）；
- **换模型**保留了任务成败标准，改变的是**策略出错模式与干预节奏**（如 Coding 解析器修复强绑定模型输出格式；Text cls. 的 answer-first schema 专治 Gemini 推理截断；Engineering 中 Opus 零分率 `0.09%`、用每 600s 墙钟触发，而 Gemini 零分率 `4.49%`、改为按步数预算 `75%`/`80%` 触发）。
- **核心经验**：**围绕稳定环境接口设计的机制最易复用；紧耦合数据格式或模型输出习惯的启发式与阈值必须在迁移后重新核验**。

---

## 6. 局限与读者批判

### 6.1 作者写明的局限与伦理考量（p.10 Limitations & Ethics Statement）

1. **多次独立重复仅限于 Coding**：受算力预算限制，10 组独立源运行的配对重复只做在编码域，其余三个领域及跨模型/跨代际实验均为每条件单次优化运行。
2. **前提限制与外环固定**：实验要求源与目标共享兼容的 Harness 可执行接口，且外层优化器的规划、搜索流程与预算分配固定不变。
3. **整体评估未拆解**：作者明确承认当前实验把 SIM 作为一个完整流程（继承源记忆 + 目标期持续更新）来评估，未拆开两者。
4. **自修改 Harness 的评测作弊与裁判偏差风险**：Ethics Statement 指出自修改 Harness 存在“迎合评估器而非真正解决任务”的风险（本文通过隔离留出集与披露未修复采纳案例 P8 缓解），且 Workspace 分数受 LLM 裁判固有偏差影响。

### 6.2 读者批判与启发（阅读分析，非原文主张）

1. **最核心的方法归因缺口——未拆分“源记忆继承”与“目标期自身启用 SIM”的贡献**：
   仔细对照 Figure 6 与 Table 1 第一行就会发现：在 `Gemini 2.5 Flash` 的首代冷启动对比中（无任何继承记忆），单靠在本阶段启用 SIM 就比无 SIM 多涨了 **`+1.0` 分**（`22.4` vs `21.4`）。而在主实验的 4 个条件里，`Harness Transfer` 既没有源记忆 $\mathcal{M}_S$，在目标 10 轮里也**不维护目标期 SIM**（只用原始日志 $\mathcal{D}_t$）；`Full SIM` 则同时享受“继承 $\mathcal{M}_S$”与“目标期用结构化 SIM 记账”两重加成。论文缺失最关键的两个消融组——**Target-Only SIM**（$H_S$ + 空起点 SIM 但在目标期正常写入）与 **Read-Only Source SIM**（带入 $\mathcal{M}_S$ 但目标期不追加），因此无法精确量化 `+2.36` 分或 `+3.60–11.33` 分中究竟多少来自“跨阶段记忆迁移”、多少来自“结构化因果账本本身比杂乱日志 $\mathcal{D}_t$ 更适合单阶段 RSI”。
2. **全量注入、只记采纳、文本精确合并三大设计在长生命周期下的扩展瓶颈**：
   - Sec 3.2 明确“Proposer 和 Selector 每轮无检索、无截断地读取全部 SIM”，这在 10+10 轮（约 8–15 个条目）下没问题，但若真正做长期多代 CRSI，提示词上下文必将膨胀并稀释注意力。
   - SIM 只记录被 Selector 采纳的候选，**完全丢弃了大量被预筛淘汰或评测后落选的失败方案**（每轮 $k=5$ 至少丢掉 4 个），导致跨阶段后仍可能反复提出曾经被证明无效但未被选中的改法（这一点反不如 [RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/) 记录 rejected edits）。
   - App. D.1 用字符串完全一致合并条目，且无显式因果/演进图边，连作者自己在 App. F.2 都指出 `P5` 与 `P8` 明明改同一个门控模块却缺乏父子/细化链接。
3. **跨代际接力在最强模型（Gemini 4 Argon）上的反超失灵值得警惕**：
   Table 1 中当策略从弱模型（`17.8`）一路跃升到强模型 `Gemini 4 Argon`（种子已 `89.7`），背着前三代历史 Harness 与历史 SIM 的 CRSI（`94.8`）反而不如一张白纸重做的 Fresh RSI（`95.6`）。这暴露了一个深层矛盾：**为弱模型打的大量护栏补丁和历史根因，在基座模型能力大幅跃升后可能变成过度干预或思维锚定**。SIM 目前是“只增不减（append-only）”的，缺乏面向能力跃升时的**条目过时标记、剪枝或重构机制**。
4. **未报告额外 Token 与墙钟成本，预算“匹配”仅停留在轮数与候选数**：
   App. C.1 坦白“token use and runtime can differ”。Full SIM 每轮向 Proposer 与 Selector 注入全量历史账本，且在案例中触发了更多保留修改（如 Fig 11b 中 SIM 采纳 8 轮 vs 无 SIM 5 轮），但全文未给出各组总 token 消耗、API 费用或墙钟耗时对比，无法判断单位算力下的真实性价比。
5. **Workspace 域存在“同模型四重身”的潜在自评偏差**：
   在跨模型与跨数据集的 Workspace 实验中，`Gemini 3.8 Flash` 同时担任了目标执行策略、Proposer、Selector 以及全部三个工作空间基准的 **LLM 裁判**（App. B.5 注明不同于 RRSI 的多模型投票面板）。虽然各对比条件使用相同裁判，但进化由 Gemini 自身提出并经 Gemini 裁判打分筛选，难以完全排除“优化器学到迎合 Gemini 裁判偏好的表述风格”的效应（相比之下，Coding 与 Engineering 使用完全冻结的程序验证器，结果可信度最高）。
6. **单次运行占多数且跨数据集优势存在极窄个案**：
   除 Coding / Terminus-2 的 10 组配对实验外，其余主结果均为单次运行；在 Text cls. / NoMemory 上 Full SIM 仅领先 Problem-Only `0.20` 分（`73.60` vs `73.40`），在单次优化方差下并不构成稳健优势。此外全文未开源代码与完整 SIM 日志，降低了社区复现与二次消融的便利性。

---

## 7. 与相关工作及 Agent 主线的关系

| 论文 | 关系 |
|---|---|
| [Meta-Harness](../%5BArxiv%202603.28052%5D%20Meta-Harness%20%28Stanford%29%20%E2%AD%90/) | 本文直接沿用的 Harness RSI 形式化框架、文件系统轨迹外环与 Text classification 在线评测环境；Meta-Harness 留存候选代码与日志，本文在此基础上增加跨迁移的按根因结构化 SIM |
| [RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/) | 本文直接复用其 Workspace / Engineering 环境、ReAct toolbelt 种子与评测接口；RRSI 记录了包括被拒候选在内的假设/diff 历史用于单阶段正则搜索，SIM 聚焦跨数据集/跨模型续跑但只记被采纳改动 |
| [Harness2](../%5BArxiv%202610.14224%5D%20Harness2%20%28Google%20Cloud%29%20%E2%9C%85%E2%AD%90/) | 同为跨基准复用 Harness 优化经验库；本文在 Appendix A.2 将其列为相近工作，区别在于本文严格控制同一源进化起点做有/无/部分记忆的受控续跑消融 |
| [Harmony-Harness](../%5BArxiv%202610.15150%5D%20Harmony-Harness%20%28Google%20Cloud-DeepMind%29%20%E2%AD%90/) | 通过分离通用机制与基准特化适配来提升 Harness 迁移性；与本文 Table 8 总结的跨领域机制复用分层结论高度呼应 |
| [Rethinking-Harness-Evolution](../%5BArxiv%202607.12227%5D%20Rethinking-Harness-Evolution%20%28UW-AI2%29/) | 本文引用的“模型与 Harness 存在强交互、迁移需针对模型重调”的关键佐证之一 |
| [Self-Harness](../%5BArxiv%202606.09498%5D%20Self-Harness%20%28%E4%B8%8A%E6%B5%B7AI%20Lab%29/)、[DGM](../%5BArxiv%202505.22954%5D%20DGM%20%28Sakana%20AI%29%20%E2%AD%90/)、[Hyperagents](../%5BArxiv%202603.19461%5D%20Hyperagents%20%28Meta%29%20%E2%AD%90/)、[GEPA](../%5BICLR%202026%20Oral%5D%20GEPA%20%28Berkeley-Stanford-MIT%29%20%E2%AD%90/) | 同属自改进与 Harness/Prompt 演化谱系；本文重点不在于发明新搜索算子，而在于为这类外环提供跨迁移的记忆层 |
| [ReasoningBank](../%5BICLR%202026%5D%20ReasoningBank%20%28Google%20Cloud%29%20%E2%AD%90/)、[HSAD](../%5BArxiv%202610.13000%20TR%5D%20HSAD%20%E2%9C%85/) | 面向**任务执行策略**的经验记忆或外置建议蒸馏；SIM 明确划清界限——服务对象是**外层 Harness 优化器**而非任务求解策略 |
| [BaseRSI](../%5BArxiv%202611.24578%5D%20BaseRSI%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-NUS%29%20%E2%9C%85/)、[MASS](../%5BArxiv%202610.12176%5D%20MASS%20%28Berkeley-Sakana%20AI%29%20%E2%AD%90/) | 尝试将进化出的 Harness 内化进模型权重；SIM 保持策略权重完全冻结，解决权重升级/换代后外层 Harness 的持续演进问题 |

---

## BibTeX

来自 arXiv 官方导出（2026-12-03 核对）：

```bibtex
@misc{yu2026selfimprovementmemoryenablescontinual,
      title={Self-Improvement Memory Enables Continual Recursive Self-Improvement},
      author={Xin Yu and Fei Xia and Jiaqi Pan and Youbao Tang and Chengzhi Liu and Adams Yu and Sicong Jiang and Yanfei Chen and Lingzhou Xue and Ting Yu},
      year={2026},
      eprint={2611.18856},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2611.18856},
}
```
