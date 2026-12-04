# RRSI: Regularized Recursive Self-Improvement of Agent Harnesses

| 元信息 | |
|---|---|
| **标题** | RRSI: Regularized Recursive Self-Improvement of Agent Harnesses |
| **作者** | Peng Xia*, Rujun Han, Zifeng Wang, Yanfei Chen, Yufan Zhuang, Yoonho Lee, Chengsong Huang, Han Yu, Zhongying CuiZhu, Yifei Ming, Huaxiu Yao, Burak Gokturk, Tomas Pfister, Chen-Yu Lee（* Peng Xia 于 Google Cloud AI Research 实习期间完成；通讯作者 `pxia@cs.unc.edu`, `{rujunh, chenyulee}@google.com`） |
| **机构** | Google Cloud AI Research、UNC-Chapel Hill、Stanford University、Washington University in St. Louis |
| **发表** | arXiv 预印本（v1 2026-09-21，v2 2026-09-23，v3 2026-10-04，PDF 首页印制日期 2026-10-06；27 页，cs.LG / cs.AI / cs.CL） |
| **arXiv** | [arXiv:2609.24972](https://arxiv.org/abs/2609.24972) |
| **代码 / 项目页** | [google-research/rrsi](https://github.com/google-research/rrsi)（Apache-2.0，含完整演化框架与三域 Adapter）、[regularized-rsi.com](https://regularized-rsi.com/)（含完整逐轮演化轨迹、Critic 判决与精确 diff） |
| **类型** | 方法论文（面向 Agent Harness 递归自进化的提案侧与筛选侧系统性正则化框架） |
| **Zotero** | 待同步（Zotero 启动后 `zot.py add-arxiv 2609.24972`） |

> **当前深度**：完整通读 + 全图表视觉核验（2026-12-03 通读官方 `2609.24972v3` 全文 27 页，涵盖正文 Sec 1–6 及 Appendix A–F，并对全部 4 张 Figure、9 张 Table 与 2 个 Algorithm 完成高分辨率裁剪及核心图/表编号红框核验）。
> **勘误记录**：旧基础收录卡片曾误将作者列表写成包含 `Leshem Choshen`、`Hamid Palangi`、`Yinfei Yang` 且遗漏 `Zhongying CuiZhu`、`Yifei Ming`、`Burak Gokturk`（且 `Huaxiu Yao` 排序有误）；现已按官方 v3 PDF 与 arXiv 元信息彻底修正。同时原文实际由 **7 个正则化模块（A–G）** 构成（提案侧 3 项 + 筛选侧 4 项），旧卡片合并表述为“六项”，下文按原文精确拆分。

## 一句话总结

**RRSI** 针对「无约束 Agent Harness 自进化在有限开发集（evolve split）上反复自适应寻优导致过拟合——开发集分数虚高、分布外（OOD）测试集坍缩甚至跌破初始基线 $H_0$、推理 Token 开销暴涨 2.4 倍」的核心痛点，提出**保持完整编辑空间 $\Omega(H)$ 开放，但对演化轨迹的提案侧（$L_0$ 式余弦退火稀疏编辑预算、全历史证据感知信用分配、停滞期未探索组件探索）与筛选侧（评测前基于 diff 的泄漏审查、实测噪声地板 $\delta$、Ridge/$L_2$ 式复杂度感知成本自证规则、Lasso/$L_1$ 式无效组件结构化剪枝）同步施加 7 项正则化约束**。在编程（Terminal-Bench 2.1 → SWE-bench Verified）、代理工作区（Harvey LAB → JobBench / GDPval / APEX-Agents）与工程设计（EngDesign → Frontier-Eng）三大领域共 8 个基准上，RRSI 在开发集获得至多 **`+6.0`** 分提升（且在代理工作区刻意取得所有演化方法中最小的开发集增幅 `+1.1`），但在全部 6 个未见留出切分实现无一退步的正向泛化（OOD 增益 **`+1.8` 至 `+4.7`** 分，Frontier-Eng 确定性仿真器相对提升 **`+24.3%`**；代理工作区 OOD 均值 **`43.6`** 对比 $H_0$ `39.7` 与最强先驱基线 Meta-Harness `40.6`），同时单次试验策略 Token 较无正则化演化下降 **`36.3%`**（`3.80M → 2.42M`，仍高于初始 $H_0$ `1.56M`）。

## 核心贡献

1. **将 Agent Harness 自进化中的泛化崩溃正式归因为“自适应数据复用下的三类耦合过拟合”（Sec 1–2，Figure 1）**：指出在有限 `evolve` 集上反复用上一轮结果生成下一轮候选，本质是极高表达空间上的自适应经验优化，会诱发**基准特化拟合（benchmark-specific fitting）**、**追逐评测噪声（noise chasing）**与**无收益复杂度堆积（complexity accumulation）**，实证展示四类代表性先驱演化方法（Meta-Harness、AHE、TTHE、HarnessX）在 OOD 迁移时排名彻底反转，其中 AHE 与 TTHE 甚至跌破初始未演化基线 $H_0$。
2. **提出“开放编辑空间 + 双侧轨迹正则化”框架 RRSI（Sec 3，Figure 2，Algorithms 1–2，App. D）**：不锁死提示词、控制流、工具、技能、记忆或子代理等任意组件的可修改性，而是在**提案分布**施加 A–C 三项搜索容量约束，在**候选筛选**施加 D–G 四项非补偿准入与剪枝门禁，使演化轨迹从“凑开发集高分”转向“保留可跨环境复用的通用机制”。
3. **跨三域八基准（含确定性物理/工程仿真器与跨模型迁移）的系统验证（Sec 4，Tables 1–9，Figures 3–4）**：通过 EngDesign / Frontier-Eng 的确定性仿真评测排除了“迎合 LLM-as-a-judge 评分偏好”的假象；通过配对任务级 Bootstrap（Table 6）、两次独立完整演化复现（Table 7）、跨模型家族（Claude Opus 4.8 vs Gemini 3.5 Flash，Table 3）及向未参与搜索的更弱模型迁移（Gemini 3.1 Flash Lite，Table 4）证实增益的统计稳健性与跨底座可复用性。

## 对我们的用处

- **直接可用的技能库与 Harness 迭代四道硬门禁**：维护自进化技能集或评测脚手架时，可直接落地 RRSI 的核心机制——① **单轮改小（退火编辑预算）**，后期强约束单次只改一个可独立归因的机制；② **全历史负证据账本**，把被证伪过的假设、diff、分数与成本变动落盘喂给下一轮 proposer，杜绝原地打转；③ **只审 diff 的防泄漏 Critic**，允许提案理由里讨论错题，但严禁题名、特定评分细则词汇或单一文档体裁逻辑溜进代码/提示词；④ **非补偿噪声地板 + 成本自证 + 无效组件剪枝**，涨分不超过重复评测噪声带 $\delta$ 时不凭涨分录用，涨成本必须用超噪声线的真实提分买单，连续 $n_{\text{prune}}$ 轮无严格正贡献的模块列入删除清单。
- **警惕“看似通用、实则过拟合评分器”的伪通用规则**：Table 9 的定性对比极有警示意义——Meta-Harness 没写任何题名却在系统提示里硬塞了一套 730 词的“按逐条 rubric 检查覆盖矩阵”，TTHE 堆了 8,500 词防压缩协议块（其中 1,000 词专治红线修订稿），两者全都能绕过简单的关键词泄漏检查，但在 OOD 上或停滞或大幅倒退；真正迁移的是 RRSI 那类挂在结束前检查节点上的**无领域词汇、无评分词汇的通用交付物回读探针**。
- **区分开发集排名与 OOD 泛化，并用“实测未改基线方差”标定阈值**：做提示词/工作流优化时，先对未改动的基线 $H_0$ 多次重跑测出实证噪声带宽 $\delta$，绝不把 $\delta$ 当超参往下调；只要验证集上的最优方法伴随着 Token 长度暴涨或冗长规则堆积，就要高度怀疑已经进入“花测试时算力买开发集分数”的过拟合区。

---

## 1. 问题动机、形式化定义与正则化视角（Sec 1–3.1）

现代 LLM Agent 是一个由冻结底座策略 $\pi$ 与外围 Harness $H$ 共同组成的系统 $A = (\pi, H)$（Sec 2, p.3）。Harness 涵盖了权重之外的一切：系统/任务提示词、规划-执行-反思-终止控制流、工具接口与描述、可检索的记忆/技能文件以及上下文管理。在任务集 $\mathcal{D}$ 上，每条轨迹 $\tau \sim A(\cdot \mid x)$ 获得验证器打分 $r(x, \tau) \in [0, 1]$ 与策略 Token 消耗 $c(\tau)$，目标性能与成本定义为（Eq. 1, p.3）：

$$S(H; \mathcal{D}) = \mathbb{E}_{x \sim \mathcal{D}}\mathbb{E}_{\tau \sim A(\cdot \mid x)}[r(x, \tau)], \qquad C(H; \mathcal{D}) = \mathbb{E}_{x \sim \mathcal{D}}\mathbb{E}_{\tau \sim A(\cdot \mid x)}[c(\tau)]$$

在有限演化集 $\mathcal{D}_{\text{evolve}}$ 上每题采样 $k$ 次，得到经验估计 $\hat{S}(H)$ 与 $\hat{C}(H)$（Eq. 3, p.3）。标准 Harness 演化循环在第 $t$ 轮根据当前 Harness $H_t$ 的执行轨迹反馈 $\mathcal{F}_t$ 采样候选集 $\mathcal{H}_t \sim P_0(\cdot \mid H_t, \mathcal{F}_t)$，再贪心地选出经验分数最高者 $H_{t+1} = \arg\max_{H' \in \mathcal{H}_t \cup \{H_t\}} \hat{S}(H'; \mathcal{D}_{\text{evolve}})$（Eq. 2, p.3）。

由于第 $t$ 轮的候选显式依赖于同一批有限任务 $\mathcal{D}_{\text{evolve}}$ 在前 $t-1$ 轮的测量结果，这一过程属于**极高表达空间上的自适应经验优化**，极易滋生三种相互耦合的过拟合病理（Sec 1, p.2）：
1. **基准特化拟合（benchmark-specific fitting）**：把演化集的评分细则结构、文档体裁甚至特定任务模式写死进提示或流程；
2. **追逐评测噪声（noise chasing）**：把单次随机采样的幸运波动固化进永久状态，甚至在微小波动下累积隐性退化；
3. **复杂度堆积（complexity accumulation）**：不断追加冗长协议与多余步骤，用暴涨的测试时 Token 换取开发集微弱提分，却未建立可迁移机制。

![Figure 1: Evolution overfits on the evolve split whereas RRSI generalizes](images/fig1-overfitting-generalization.png)

*Figure 1（原文 p.2）：(a) 代理工作区（Harvey LAB → JobBench / GDPval / APEX-Agents）上开发集相对增益 vs OOD 留出集相对增益散点图。先驱方法 Meta-Harness、HarnessX、AHE、TTHE 以及无正则化演化均落在 `1:1 transfer` 虚线下方，AHE 与 TTHE 更跌入淡红色负迁移区（低于初始 $H_0$）；唯独 RRSI 以最小的开发集涨幅在 OOD 取得大幅正迁移。(b–d) 三大领域 OOD 留出分对比：相比 $H_0$ 与四先驱方法均值 `prior`，RRSI 在 SWE-bench Verified（`83.8` vs `82.0 / 82.3`）、代理工作区 OOD 三集均值（`43.6` vs `39.7 / 39.4`）与 Frontier-Eng（`22.0` vs `17.7 / 17.9`）全面胜出（超过先驱基线均值至多 12.5%—注：正文 p.2 称 `up to 12.5%`，对应代理工作区 `43.6` vs `39.4` 为 `+10.7%`，Frontier-Eng `22.0` vs `17.9` 为 `+22.9%`，具体以各单表数字为准）。*

---

## 2. RRSI 方法体系：开放空间与双侧七项正则化（Sec 3 & App. D）

令 $\Omega(H)$ 表示从当前 Harness $H$ 出发通过任意源码修改可达的全部 Harness 集合。**RRSI 刻意保持 $\Omega(H)$ 完全开放**——提示词、控制流、配置、输出管道、上下文管理、客户端工具、技能、记忆与子代理全部允许增删改——而是将机器学习中的正则化思想映射为对**搜索轨迹**的双侧约束（Sec 3.1, p.4；App. D, p.19）。

> **术语边界（作者明确声明，Sec 3.1 & App. D, p.4, 19–22）**：文中 $L_0$、Lasso/$L_1$、Ridge/$L_2$ 均为**复杂度控制角色的功能类比（functional analogy）**，并非在连续参数空间中直接优化范数惩罚目标，异质 Harness 组件也不被视作同一向量空间的坐标。

![Figure 2 编号红框标注](images/annotated/fig2-rrsi-overview-boxes.png)

*Figure 2（原文 p.4，红框标注版；[原图](images/fig2-rrsi-overview.png)）：RRSI 整体架构图，展示提案侧正则化（A–C）、中间轮级正则化状态转移规则，以及筛选侧正则化（D–G）。*

### `[1]` 提案侧正则化（A–C）：控制单轮搜索容量与去向（Sec 3.2 & App. D.2）

- **A. $L_0$-Style 退火更新稀疏度（Annealed update sparsity，Eq. 4 & Eq. 9）**：
  无约束提案器容易把大量无关修改打包进同一个候选，既提高拟合特异噪声的有效容量，又导致结果不可归因。第 $t$ 轮提案器从开放空间草拟原子编辑池 $E_t$（App. E.1 提及池规模约 80 个原子编辑），每个候选选取子集 $z_t \in \{0, 1\}^{|E_t|}$，强制满足基数约束 $\|z_t\|_0 \le b_t$，且单候选最大独立编辑数按余弦退火随轮次 $t \in \{0, \dots, T-1\}$ 递减：
  $$b_t = \left\lceil b_{\min} + (b_{\max} - b_{\min}) \cdot \frac{1}{2}\left(1 + \cos\frac{\pi t}{T}\right) \right\rceil$$
  前期允许较宽（$b_{\max} \in \{3, 4\}$）的协同改动以发现新机制，后期收敛至 $b_{\min} = 1$ 的单点改动以确保每次测量增益都能清晰归因。
- **B. 证据感知信用分配（Evidence-aware credit assignment，Eq. 10–11）**：
  避免在有限演化集上反复测试已被证伪的假设。RRSI 为每个完成有效评测的原子编辑记录全历史账本：
  $$\mathcal{L}_t = \{(t_i, \ell_i, h_i, d_i, \Delta S_i, \Delta C_i, a_i) : i \le n_t\}, \quad a_i \in \{0, 1\}$$
  其中 $\ell_i$ 为改动组件类型、$h_i$ 为测试假设、$d_i$ 为候选源码 diff、$\Delta S_i, \Delta C_i$ 为该候选的实测分数与成本变化、$a_i = 1$ 仅当该编辑所在候选赢得该轮并成为 $H_{t+1} \neq H_t$（通过门禁但败给更高分候选者亦记 $a_i = 0$）。多编辑打包候选的每个原子编辑共享候选级测量结果，随 $b_t \to 1$ 归因越来越清晰。后续提案器以整部 $\mathcal{L}_t$ 为条件，拒绝过的机制作为明确负证据留档，而非只看上一次胜出记录。
- **C. 结构化探索（Structured exploration，Eq. 12–13）**：
  定义可编辑组件词表（共 9 类）：
  $$\mathcal{K} = \{\texttt{prompt}, \texttt{control\_flow}, \texttt{config}, \texttt{output\_plumbing}, \texttt{context\_mgmt}, \texttt{client\_tool}, \texttt{skill}, \texttt{memory}, \texttt{subagent}\}$$
  基于历史统计已尝试组件集 $\mathcal{T}_t = \{\ell_i : i \le n_t\}$ 与未探索集 $\mathcal{U}_t = \mathcal{K} \setminus \mathcal{T}_t$。若过去 $w$ 轮的净提升落入实证噪声带内（停滞标志 $\sigma_t = \mathbb{1}[\hat{S}_t - \hat{S}_{t-w} \le \delta] = 1$），探索指令 $\mathcal{E}_t = (\sigma_t, \mathcal{U}_t, m_{\text{draft}})$ 将在每轮候选中预留 $m_{\text{draft}}$ 个名额（实验中为 2 个候选里的 1 个），强迫搜索跳出“反复重写提示词”的局部坍缩，转向尚未触及的架构组件（类比最大熵/多样性正则）。

### `[2]` 轮级正则化状态转移（Eq. 8，App. D.1）

每轮演化把提案侧与筛选侧闭环为：
$$\mathcal{H}_t \sim P_{\text{reg}}(\cdot \mid H_t, \mathcal{F}_t, \mathcal{L}_t, b_t, \mathcal{E}_t, \mathcal{B}_t) \subseteq \Omega(H_t), \qquad H_{t+1} = \arg\max_{H' \in \mathcal{H}_t \cap \mathcal{A}_t} \hat{S}(H')$$
若可接受候选集 $\mathcal{A}_t = \emptyset$ 则保留 $H_{t+1} = H_t$。在官方实现（`google-research/rrsi`）中，每个候选都在独立的 `git worktree` 中生成、审查并并行评测，胜出后 fast-forward 分支，确保每代 incumbent 对应一个可审计 commit。

### `[3]` 筛选侧硬门禁（D–E）：先堵泄漏，再防噪声滑坡（Sec 3.3 & App. D.3）

- **D. 评测前泄漏审查（Leakage screening）**：
  在昂贵的完整评测**之前**，由 Critic 直接审阅候选的**源码 diff（而非提案理由文本）**，拒绝显式硬编码任务名、实体名、特定任务值/答案、演化集专属逻辑或惰性冗余代码（inert machinery）的候选，同时放行通用的提示或工具描述改进。App. F（p.25）特别强调：**允许提案理由中提到预期修复的任务名，但这些专有信息绝不允许越界进入交付的 diff**；在评测前拦截，确保泄漏候选永远拿不到虚高的演化集分数来污染后续历史。官方实现结合了领域正则黑名单 + LLM 审查与有界修复（`rrsi/critic.py`）。
- **E. 噪声调整性能地板（Noise-adjusted performance floor，Eq. 5）**：
  演化前先多次重复评测未改动的初始基线 $H_0$，实测得到经验噪声带宽 $\delta$。记迄今观测到的历史最高演化集分为 $S^\star$（且只升不降：$S^\star \leftarrow \max(S^\star, \hat{S}_{t+1})$），任何候选必须首先通过非补偿地板门禁：
  $$\hat{S}(H') \ge S^\star - \delta$$
  从而允许噪声带内的合理波动，但杜绝系统通过一连串看似“小幅波动”的退步一路向下滑坡。

### `[4]` 筛选侧双轨控膨胀（F–G）：成本自证、带内准入与结构化剪枝（Sec 3.3 & App. D.3）

- **F. Ridge/$L_2$-Style 复杂度感知接收规则（Complexity-aware acceptance，Eq. 6–7 & Eq. 15–17）**：
  定义候选相对当前 incumbent $H_t$ 的分数变化 $\Delta S = \hat{S}(H') - \hat{S}(H_t)$ 与相对策略 Token 成本变化 $\Delta C = (\hat{C}(H') - \hat{C}(H_t)) / \hat{C}(H_t)$，按 $\Delta S$ 是否突破噪声带分两条分支判定（另外还需通过各领域特定的非补偿检查 `DomainGuard(H_t, H')`，如官方代码 README 披露工程域检查 `valid-rate drop` 与 `no-submission rise`）：
  1. **超噪声带增益（$\Delta S > \delta$，Eq. 7）**：要求新增推理成本必须由可度量的性能增益买单：
     $$\Delta C \le \beta_0 + \beta_1 \Delta S$$
     其中 $\beta_0$ 为零证明增益下的基础容忍度，$\beta_1$ 为单位增益换取的额外 Token 额度（类比 Ridge/$L_2$ 抑制总体资源规模无节制膨胀，但不强制删掉特定组件）。
     > 注：正文 Sec 4.3（p.9 倒数第 3 行）讨论 Figure 4 时笔误将该规则写成 *"the $L_1$-style budget"*，对照 Sec 3.1/3.3、Figure 2 及 App. D.3 可确认成本接收规则属于 **Ridge/$L_2$-style**，结构化剪枝属于 **Lasso/$L_1$-style**。
  2. **噪声带内（$\Delta S \le \delta$，Eq. 15–17）**：不套用 Eq. (7)，改用带内塑形准入条件防止把随机噪声当有效证据：
     $$w_s \Delta S - w_c \Delta C + w_n \nu_t(H') > 0$$
     其中结构新颖性 $\nu_t(H') = \sum_{\ell \in \mathcal{K}_{\text{str}}} \mathbb{1}[\ell \in \text{comp}(H') \wedge N_t(\ell) = 0]$ 仅对四类结构组件 $\mathcal{K}_{\text{str}} = \{\texttt{client\_tool}, \texttt{skill}, \texttt{memory}, \texttt{subagent}\}$ 中**从未出现在历史胜出编辑里**的新组件计分（提示词/控制流等常规改动不享新颖性加分）。在 Coding 域中直接设 $w_s = 0$，即噪声带内的涨分本身得 0 信用，必须靠显著省 Token（$-\Delta C > 0$）或引入全新结构组件才能过关；Agentic workspace 与 Engineering design 域则使用正的 $w_s$。
- **G. Lasso/$L_1$-Style 结构化剪枝（Structural pruning，Eq. 11 & Eq. 14）**：
  退火预算（A）稀疏化单次更新，结构化剪枝则稀疏化**留存的 Harness 本身**。在最近剪枝窗口 $n_{\text{prune}}$ 轮内计算已探索组件的最高测量增益 $g_t(\ell) = \max\{\Delta S_i : \ell_i = \ell, t - t_i \le n_{\text{prune}}\}$（空集记 $-\infty$），将所有近期无严格正贡献的组件列入剪枝目标集：
  $$\mathcal{B}_t = \{\ell \in \mathcal{T}_t : g_t(\ell) \le 0\}$$
  连同这些组件此前已接受的改动一并交回提案器，指示其在后续轮次中移除无效机制，避免“只按分数演化的系统永远没有动力删掉过时代码”。

![Algorithms 1 and 2: Proposal-side and selection-side pseudocode](images/alg1-2-rrsi-algorithms.png)

*Algorithm 1 & 2（原文 Appendix D.1, p.20）：RRSI 单轮提案生成（Algorithm 1）与候选并行评测/多门禁筛选（Algorithm 2）完整伪代码。*

---

## 3. 实验设置与全维度结果拆解（Sec 4 & App. B–C, E–F）

### 3.1 三大领域、八大基准、基线与超参标定（Sec 4.1 & App. B, C, E.1）

所有实验中，**默认冻结策略模型、提案器（proposer）、跨轮失败分析师（analyst）及泄漏审查 Critic 均为 `Claude Opus 4.8`**（仅跨模型实验换用 Gemini 家族）；同一对比中的所有臂在同一时间窗口、同一工具环境、同一裁判与相同试验次数 $k$ 下运行。三个领域各自在**单一 evolve 集**上演化，所得最终 Harness **原封不动**迁移至未见过的留出/OOD 基准评测：

- **Coding（编程）**：基础 Harness $H_0$ 为 `Terminus-2`。
  - **Evolve — Terminal-Bench 2.1**（89 道容器化真实终端任务，隐藏单元测试精确判分；每臂间销毁重建容器，无状态泄漏）。
  - **OOD — SWE-bench Verified**（真实 GitHub 仓库级修 Bug，fail-to-pass 与 pass-to-pass 单元测试解决率）。
- **Agentic workspace（代理工作区）**：基础 Harness $H_0$ 为 `ReAct 循环 + MCP 工具网关 + 动态工具带（dynamic toolbelt）+ ReSum 风格上下文管理`。
  - **Evolve (120 题) & ID held-out (40 题) — Harvey LAB**（共 160 题覆盖 25 个法律实务领域，需生成指定文件名的 Word/Excel/PDF 交付物；每题 20–100 条独立细则，全评约 **14,000 条** criterion verdicts，由 `Gemini-3.5-Flash` 逐条判分，缺文件则全条计 0；120/40 切分一次性固定）。
  - **OOD 1 — JobBench**（真实专业工作流，刻意隐去参考资料考察检索 + 办公/PDF 生成，由 `Gemini-3.5-Flash` 与 `Claude Opus 4.8` 双裁判加权细则均值打分）。
  - **OOD 2 — GDPval**（185 题，与人类专家交付物成对对比；由本地开源 `Qwen3.6-35B-A3B` + `Claude Sonnet 4.6` + `Gemini-3.1 Pro` 三家异构裁判在正反双序下多数投票取胜率，每裁判出 204 次对比，>50% 即胜过人类专家）。
  - **OOD 3 — APEX-Agents**（完整 480 题，跨三大专业域的沙盒多工具 MCP 世界，含文件/PDF/表格/邮件/聊天/日历/代码；`Gemini-3.5-Flash` 判分 pass@1，基础设施崩溃缺失 rollout 一律计 0 且分母恒为 480）。
- **Engineering design（工程设计，全确定性仿真器，零 LLM 裁判）**：基础 Harness $H_0$ 同代理工作区架构。
  - **Evolve — EngDesign**（免商业许可证子集 61 题，每题由各自冻结物理仿真器或 testbench 确定性判分；因题量小未拆 ID 留出集）。
  - **OOD — Frontier-Eng**（26 领域真实工程优化，v1 共 47 题按金/银/铜阈值计 1/0.67/0.33 得 Medal Score 百分比；排除与 EngDesign 重叠子域且无法在沙盒构建的环境双臂均计 0，共 38/47 题实际贡献得分）。
- **四大先驱基线（App. C, p.19）**：`Meta-Harness`（基于历史源码、分数与轨迹的外循环代码优化）、`AHE`（可观测性驱动的显式组件/经验演化循环）、`TTHE`（测试时多候选演化与代理裁判筛选）、`HarnessX`（模块化类型原语组合与轨迹驱动适配），全部从同一 $H_0$、同一策略、同一 evolve 集与相同候选预算出发。

![Table 5: Hyperparameters used by RRSI](images/table5-hyperparameters.png)

*Table 5（原文 Appendix E.1, p.23）：三大领域全部固定超参（全程不看留出集或 OOD，不做网格扫参）。*

超参按三条原则设定（App. E.1, p.23）：
1. **实测而非调参（$\delta$）**：反复评测未改动 $H_0$ 的离散度，折算为 Coding `3/178` passes（`0.017`）、Agentic workspace `60/~14,100` verdicts（`0.004`）、Engineering design `5/244` passes（`0.020`，来自基础评测半切分 null 分布的第 1 百分位）。作者强调绝不可下调 $\delta$。
2. **可归因性（$b_{\min}, b_{\max}, w, n_{\text{prune}}, m_{\text{draft}}$）**：终轮 $b_{\min}=1$、首轮 $b_{\max}\in\{3,4\}$（远低于 ~80 编辑池）；停滞窗 $w=3$、剪枝窗 $n_{\text{prune}}\in\{4,5\}$；每轮 $m=2$ 候选中预留 $m_{\text{draft}}=1$ 个探索位。
3. **开局轮次标定（$\beta_0, \beta_1$）**：按基准自然单位换算——每多通过 1 题（Coding）或每多通过 100 条细则（Agentic workspace）容许 `+25%` 策略 Token，Engineering design 每多通过 1 题容许 `+10%`（例如 Coding 某开局候选多过 7 题，容许 `10% + 7×25% = 185%` 增长，实测 `+130%` 获准；若仅多过 1 题则限 `35%`，同成本被拒）。

---

### 3.2 主结果：跨三域全正迁移与基线排名反转（Sec 4.2）

![Figure 3 编号红框标注](images/annotated/fig3-main-results-boxes.png)

*Figure 3（原文 p.8，红框标注版；[原图](images/fig3-main-results.png)）：三大领域全部 8 个基准、9 个切分上 RRSI 与未演化基线 $H_0$ 的对比。*

- **`[1]` Coding 域**：在 Terminal-Bench 2.1 开发集从 `74.2 → 80.2`（**`+6.0`**）的同时，从未参与搜索的仓库级修 Bug 基准 SWE-bench Verified 从 `82.0 → 83.8`（**`+1.8`**）。
- **`[2]` Agentic workspace 域**：呈现最典型的“开发集克制、分布外大爆发”——Harvey LAB 开发集仅微涨 `+1.1`（`89.4 → 90.5`），ID 留出集反而涨得更多 `+2.3`（`86.9 → 89.2`），而在三项跨环境 OOD 基准上全面跃升：JobBench `36.0 → 40.7`（**`+4.7`**，相对 `+13.1%`）、GDPval `48.8 → 52.3`（**`+3.5`**，相对 `+7.2%`，跨过 50% 人类专家胜率线）、APEX-Agents `34.2 → 37.9`（**`+3.7`**，相对 `+10.8%`）。
- **`[3]` Engineering design 域**：确定性仿真器评测彻底排除了“讨好 LLM 裁判写作风格”的可能——EngDesign `50.0 → 54.9`（**`+4.9`**），Frontier-Eng Medal Score `17.7 → 22.0`（**`+4.3`**，相对提升 **`+24.3%`**）。所有 6 个未见切分零退步。

![Table 1 编号红框标注](images/annotated/table1-baseline-comparison-boxes.png)

*Table 1（原文 p.8，红框标注版；[原图](images/table1-baseline-comparison.png)）：Agentic workspace 领域中 RRSI 与四大先驱 Harness 演化方法在同一 $H_0$、策略与预算下的对比。*

- **`[1]` 开发集（Evolve）上的“假领先”**：所有演化方法在 Harvey LAB 开发集和 ID 留出集（`88.5–89.2`）上都表现不俗，其中 `Meta-Harness` 在开发集冲到最高 **`93.0`**（`+3.6`），`HarnessX` 达 `91.8`，而 **RRSI 的开发集分 `90.5` 在所有演化方法中垫底**。
- **`[2]` 分布外（OOD）上的“排名彻底反转”**：离开演化集后差距瞬间拉大——开发集冠军 `Meta-Harness` 的 OOD 均值仅比 $H_0$（`39.7`）多 `0.9` 分（`40.6`）；`HarnessX`（`39.7`）原地踏步；`AHE`（`39.2`）和 `TTHE`（`38.0`）双双**跌破未演化的 $H_0$**（TTHE 倒跌 `1.7` 分）；唯有 **RRSI** 在 JobBench（`40.7`）、GDPval（`52.3`）、APEX-Agents（`37.9`）三项全居第一，OOD 均值达 **`43.6`**（超出 $H_0$ `+3.9` 分，唯一高出基线超过 1 分的方法）。

---

### 3.3 正则化消融、策略鲁棒性、跨模型迁移与推理成本（Sec 4.3）

![Table 2 编号红框标注](images/annotated/table2-ablation-boxes.png)

*Table 2（原文 p.9，红框标注版；[原图](images/table2-ablation.png)）：代理工作区任务上提案侧与筛选侧正则化的分组消融及单次试验 Token 成本（百万）。*

- **`[1]` 完全无正则化（Unregularized evolution）**：开发集飙至全场最高 **`92.8`**（较 $H_0$ `+3.4`），但 OOD 均值仅 **`40.3`**（几乎没有带出开发集），同时单次试验消耗的策略 Token 从 $H_0$ 的 `1.56M` 暴涨 **2.44×** 至 **`3.80M`**。
- **`[2]` 去掉任意一侧均抬高开发集、拉低 OOD**：
  - 去掉筛选侧正则（`w/o acceptance regularizers`）：开发集升至 `91.5`，但 OOD 均值跌去 `2.6` 分（`43.6 → 41.0`），Token 开销飙升约一半（`2.42M → 3.59M`），证明无约束筛选把绝大多数录用名额花在了追逐噪声与堆砌上下文上。
  - 去掉提案侧正则（`w/o proposal regularizers`）：开发集仅升 `0.2` 分（`90.7`），Token 微升至 `2.69M`，但 OOD 均值仍损失 `1.7` 分（`43.6 → 41.9`），说明即便筛选门禁全开，引导提案器“改小、记负证据、停滞转探索”依然对泛化至关重要。
- **`[3]` 完整 RRSI**：开发集最低（`90.5`），但 ID 留出（`89.2`）与 OOD 均值（**`43.6`**）双最高，单次 Token 降至 **`2.42M`**（较无正则化演化节省 **`36.3%`**）。

![Table 3: Policy robustness in the coding domain](images/table3-policy-robustness.png)

*Table 3（原文 p.9）：跨模型家族策略鲁棒性。分别冻结 `Claude Opus 4.8` 与 `Gemini 3.5 Flash` 在 Terminal-Bench 2.1 独立演化并原样迁移至 SWE-bench Verified。*

- **不绑定单一模型家族（Table 3）**：在 `Gemini 3.5 Flash` 上 RRSI 将 Terminal-Bench 2.1 从 `64.6` 大幅拉升至 **`78.7`**（**`+14.1`**），同时向未见的 SWE-bench Verified 迁移 **`+2.2`** 分（`76.8 → 79.0`）；在起点更高的 `Claude Opus 4.8` 上规律一致（`+6.0` Evolve / `+1.8` OOD）。

![Table 4: Cross-model transfer on Terminal-Bench 2.1](images/table4-cross-model-transfer.png)

*Table 4（原文 p.10）：跨强弱底座迁移。把 `Gemini 3.5 Flash` 演化出的最终 Coding Harness 原样套在从未参与搜索的弱模型 `Gemini 3.1 Flash Lite` 上评测。*

- **向未见弱底座的跨模型正迁移（Table 4）**：直接复用 `Gemini 3.5 Flash` 搜索出的 Harness，让基线得分仅 `11.2`（不足搜索模型五分之一）的 `Gemini 3.1 Flash Lite` 提升至 **`14.6`**（`+3.4` 分，相对增益 **`+30.4%`**），说明演化出的机制不局限于搜索时的能力层级。

![Figure 4: Cost of the final harness and trajectory length](images/fig4-cost-and-steps.png)

*Figure 4（原文 p.10）：代理工作区演化集上各最终 Harness 的 (a) 单次试验策略 Token 成本 vs OOD 均值帕累托图与 (b) 单次轨迹步数对比。*

- **全演化方法中最轻量的帕累托前沿（Figure 4）**：(a) 中全部四个先驱基线均落入 RRSI 的右下阴影支配区（花更多 Token 却拿更低 OOD 分），其中最极端的 `AHE` 花费 `3.82M` tokens（比 RRSI 多 **`58%`**），OOD 均值反低 `4.4` 分；(b) 中 RRSI 平均步数为 **`26.3`** 步，低于先驱基线的 `27.3–34.6` 步。作者同时坦承：没有任何演化后 Harness 比初始 $H_0$（`1.56M` tokens / `21.2` 步）更便宜，说明演化确实用了一部分测试时算力换能力，而正则化决定了“多花多少算力才划算”。

---

### 3.4 统计可靠性与定性演化案例（App. E.2 & App. F）

论文将不确定性明确拆分为**评测不确定性（有限任务抽样）**与**搜索不确定性（演化轨迹随机性）**并分别验证（App. E.2, p.24–25）：

![Table 6: Paired task-level bootstrap](images/table6-bootstrap-ci.png)

*Table 6（原文 Appendix E.2, p.24）：RRSI 相对 $H_0$ 的任务级配对 Bootstrap 95% 置信区间（10,000 次百分位重采样，按任务而非按 trial 重采样以保留同题多次试验的相关性）。全部 9 个切分的 95% CI 下界均严格大于 0（最低下界为 Harvey LAB Evolve `+0.8` 与 ID held-out `+0.9`）。*

![Table 7: Two independent repetitions of every evolution run](images/table7-independent-runs.png)

*Table 7（原文 Appendix E.2, p.25）：全部三域独立重跑第二遍完整演化（相同 $H_0$、策略、轮数与预算，重采提案随机性）。两次运行均在全部 9 个切分稳定高于 $H_0$ 且零退步；代理工作区 OOD 均值分别为 `43.6` 与 `43.7`，除 Terminal-Bench 2.1 Evolve 差 `1.8` 分外，其余 8 个切分两轮差异均 $\le 0.6$ 分。*

![Table 8: Representative harness-evolution decisions](images/table8-case-decisions.png)

*Table 8（原文 Appendix F, p.26）：RRSI 演化轨迹中的四类代表性接收/拒绝决策案例。*

- **多门禁如何协同工作（Table 8）**：
  - `Coding, R0-A`（**接受**，Evolve `+3.93`）：增加有界完成前验证审计与长作业非阻塞轮询指引——早期宽预算下，超噪声带的通用行为机制可正当通过；
  - `Coding, R0-B`（**成本规则拒绝**，`+1.69` 分但 `+26.1%` 成本）：尽管功能描述与 R0-A 相似且分数为正，但涨幅落在噪声带（`1.7%`）内且 Token 飙涨，被带内成本门果断拦截；
  - `Coding, R8-B`（**地板规则拒绝**，`−2.81` 分但 `−13.6%` 成本）：把原始任务指令钉进完成门禁虽省了 13.6% Token，但跌破 $S^\star - \delta$ 地板，证明省钱不能以击穿质量底线为代价；
  - `Engineering, R2`（**接受**，`122/244 → 128/244` passes，仅 `+1.6%` tokens）：针对反复出现的 `"workdir must be an existing directory"` 工具报错加入有界恢复提示，小而通用的控制流修复低成本获批。

![Table 9: Final harness comparison of Meta-Harness, TTHE, and RRSI](images/table9-final-harness-comparison.png)

*Table 9（原文 Appendix F, p.27）：在同一 Harvey LAB 开发集上演化出的最终 Harness 内容拆解对比——揭示“为什么不硬编码题名照样会严重过拟合”。*

- **先驱方法到底学了什么 vs RRSI 学了什么（Table 9）**：
  - `Meta-Harness`（`93.0 → 40.6`）：往常驻系统消息塞进一段 **730 词强制工作法**，按 `citation / controlling rule or playbook provision / severity / consequence / recommended fix` 构造覆盖矩阵，开篇直接复述“交付物将按严格逐条 rubric 评分且只读文件”。它没写任何题名，但本质是在**拟合评分器**。
  - `TTHE`（`91.1 → 38.0`）：堆积了 **10 个命名协议块共约 8,500 词**，全部设为**抗上下文摘要压缩的常驻系统消息**；其中两块（约 1,000 词）仅适用于法律红线修订/修订痕迹（redline/tracked-changes）文书。离开法律文档基准后，这些指令永不触发却在每轮对话里白烧上下文，导致 OOD 反低于 $H_0$ `1.7` 分。
  - `RRSI`（`90.5 → 43.6`）：20 轮 32 个已评测候选中**仅接受 4 处修改**，全部挂载在基础 Harness 原有的单次完成前反弹检查（pre-finalize bounce）上：1 处覆盖与深度复检 + 3 个基于标准库的文件回读探针（检查刚写出的文件里是否遗留未展开的算术简写、或源文件中的数值在所有输出文件里缺席）。这些探针**不含任何评分细则词或法律领域词**，因此迁移到 JobBench、GDPval 和 APEX-Agents 后依然有效触发。

---

## 4. 作者局限与读者批判

### 4.1 作者写明的局限（Sec 6 & Appendix A, p.11 & p.17）
1. **仅限冻结底座的 Harness 级进化**：未涉及演化过程中同步更新模型权重的设定。
2. **仍依赖有限演化集与若干正则超参**：效果受反馈信号质量与搜索预算制约。
3. **跨架构与超长程验证有待拓宽**：虽覆盖三域八基准，但向截然不同的 Agent 架构、工具生态及更长轮次自进化过程的泛化仍需更多验证。

### 4.2 读者批判与启发（阅读分析，非原文主张）

1. **四大先驱基线的逐方法对比与成本剖析仅完整报告在代理工作区一域**：Table 1、Table 2、Figure 4 与 Table 9 全都围绕 Harvey LAB 代理工作区展开；在 Coding（Terminal-Bench 2.1 / SWE-bench Verified）和 Engineering design（EngDesign / Frontier-Eng）两域，正文与附录均未给出 Meta-Harness / AHE / TTHE / HarnessX 各自的逐方法分数、Token 成本与最终 diff 对照，仅在 Figure 1(b, d) 汇报了四者平均值 `prior`。此外，Table 6 的 Bootstrap 置信区间检验的都是 **RRSI vs $H_0$**，并未报告 **RRSI vs 最强先驱基线（Meta-Harness）** 的统计显著性区间。
2. **细粒度机制归因不足，且 Critic 的实际拦截贡献偏隐晦**：Table 2 只做了「去掉全部提案正则（A+B+C）」和「去掉全部筛选正则（D+E+F+G）」两项粗粒度分组消融，未提供 A–G 七项的逐一 leave-one-out 消融。尤其耐人寻味的是 Appendix F（p.25）披露 Coding 域 38 个被审查候选中 Critic **仅直接拒绝了 1 个**（R10-B，因声明组件与实际 diff 不符），且作者自己在 Table 9 也承认 Meta-Harness 与 TTHE 的过拟合（拟合评分器/体裁而非题名）本身就不含具体题名、能绕过关键词审查——这说明挡住过拟合与规则膨胀的主力很可能是**噪声地板 E + 成本自证 F + 结构剪枝 G** 的协同作用，而非 Critic 单独奏效，值得在工程落地时验证 Critic 相对于后三者的边际收益。
3. **仍以 `+55%` 推理 Token 与极高离线搜索算力为代价**：尽管 RRSI 相比无正则化省下 `36.3%` 的策略 Token（`3.80M → 2.42M`），但相较初始基线 $H_0$（`1.56M` tokens / `21.2` 步）仍增加了 **55.1%** 的测试期 Token 与 **24.1%** 的轨迹步数（Table 2, Figure 4）。同时论文完全未统计**离线演化搜索阶段的总 Token 与 API 账单**——按代理工作区 20 轮、32 个已评测候选、每次在 120 题上跑 $k=2$ 轮、每轮 ~2.4M tokens 粗估，单次完整演化即消耗逾百亿级 `Claude Opus 4.8` Token（外加 `Gemini-3.5-Flash` 约 14,000 条 rubric × 32 候选的裁判开销），对中小团队复现门槛不低。
4. **几处参数文档缺漏与细微笔误**：
   - Appendix D.3（p.22）明言 Eq. (17) 的带内权重 $w_s, w_c, w_n$ *"are reported in Table 5"*，但 p.23 的 Table 5 实际遗漏了这三行数值；
   - 伪代码 Algorithm 2 中的领域守卫 `DomainGuard(H_t, H')` 在论文正文与附录中未写明具体规则（需查官方 GitHub README 才知工程域检查有效率下降与无提交率上升）；
   - 每轮候选数 $m=2$ 仅在 App. E.1 顺带提及，未汇报三域各自被 Critic 拦截或失败的完整通过率分布（仅在 Table 9 旁提代理工作区 20 轮评估 32 个候选、App. F 旁提 Coding 审查 38 个候选）；
   - Sec 4.3（p.9）误将成本自证规则称作 `$L_1$-style budget`（按全文定义应为 Ridge/$L_2$-style）。
5. **Bootstrap 置信区间系统性右偏，且跨模型迁移测试面较窄**：细看 Table 6（p.24）全部 9 个切分的 95% CI，几乎所有点估计 $\Delta$ 都显著偏靠区间左半侧（如 Frontier-Eng `Δ=+4.3, [+1.1, +12.1]`，左半宽 `3.2`、右半宽 `7.8`；SWE-bench `Δ=+1.8, [+1.1, +4.0]`，左 `0.7`、右 `2.2`），说明任务级增益分布呈明显右偏（存在少数大幅翻盘任务拉高均值）。另外 Table 4 的跨模型迁移仅验证了同厂模型降级（`Gemini 3.5 Flash → Gemini 3.1 Flash Lite`）且只在 Evolve 集 Terminal-Bench 2.1 上评测（未在 OOD SWE-bench 或跨厂商模型如 Gemini → Claude/开源小模型上验证）。
6. **$\beta_0, \beta_1$ 的“开局轮次标定”在冷启动新领域存在轻微耦合**：App. E.1 解释 $\beta_1$ 的合理性时提到其正好放行开局轮次表现最好的 7-pass 候选并拒绝 1-pass 候选；对于全新领域若开局数轮没有出现大幅提分的强候选，如何在不窥探留出集的前提下可靠设定成本斜率 $\beta_1$ 仍需一定经验试探。

---

## 5. 与相关工作及 Agent 主线的关系

| 论文 | 关系 |
|---|---|
| [Meta-Harness](../%5BArxiv%202603.28052%5D%20Meta-Harness%20%28Stanford%29%20%E2%AD%90/) | 本文头号实证对照基线；Meta-Harness 在开发集得分最高（`93.0`），但因累积 730 词评分器覆盖矩阵在 OOD 几乎停滞（`+0.9`），直观凸显 RRSI 正则化的必要性 |
| [BaseRSI](../%5BArxiv%202611.24578%5D%20BaseRSI%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-NUS%29%20%E2%9C%85/) | 后续工作，将 RRSI 列为核心基线并把 Harness 规则进一步内化进权重；二者共享“严格跨基准验收防过拟合”的思想，但 RRSI 面向闭源 API 冻结权重与多工具长链路 Agent |
| [RHI](../%5BArxiv%202607.15524%5D%20RHI%20%28Sakana%20AI-Berkeley%29%20%E2%AD%90/) | 同期递归 Harness 自改进工作（原文引用为 Lee et al., 2026a），侧重外循环自改 Harness，未系统建立双侧正则化与成本自证门禁 |
| [Rethinking-Harness-Evolution](../%5BArxiv%202607.12227%5D%20Rethinking-Harness-Evolution%20%28UW-AI2%29/) | 专门反思 Harness 演化评测与泛化陷阱的诊断工作，与 RRSI 的问题出发点（evolve-to-transfer gap）高度呼应 |
| [HSAD](../%5BArxiv%202610.13000%20TR%5D%20HSAD%20%E2%9C%85/) | 同样保持主执行器权重冻结；HSAD 离线将后见失败蒸馏进外置小顾问模型做逐输入建议，RRSI 则直接演化精简、无领域词汇的静态可执行 Harness 代码与控制流 |
| [AutoHarness](../%5BArxiv%202603.03329%5D%20AutoHarness%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/)、[Self-Harness](../%5BArxiv%202606.09498%5D%20Self-Harness%20%28%E4%B8%8A%E6%B5%B7AI%20Lab%29/)、[DGM](../%5BArxiv%202505.22954%5D%20DGM%20%28Sakana%20AI%29%20%E2%AD%90/)、[Hyperagents](../%5BArxiv%202603.19461%5D%20Hyperagents%20%28Meta%29%20%E2%AD%90/) | 同一自进化代码/Harness 谱系的前期代表（原文 Related Work 均引用），主要以演化集经验分数驱动搜索，缺乏对自适应过拟合与上下文膨胀的系统约束 |

---

## BibTeX

来自 arXiv 官方导出（2026-12-03 核对）：

```bibtex
@misc{xia2026rrsiregularizedrecursiveselfimprovement,
      title={RRSI: Regularized Recursive Self-Improvement of Agent Harnesses},
      author={Peng Xia and Rujun Han and Zifeng Wang and Yanfei Chen and Yufan Zhuang and Yoonho Lee and Chengsong Huang and Han Yu and Zhongying CuiZhu and Yifei Ming and Huaxiu Yao and Burak Gokturk and Tomas Pfister and Chen-Yu Lee},
      year={2026},
      eprint={2609.24972},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2609.24972},
}
```
