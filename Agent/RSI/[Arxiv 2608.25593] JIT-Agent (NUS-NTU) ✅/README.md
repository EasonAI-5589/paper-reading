# JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution

| 元信息 | |
|---|---|
| **标题** | JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution |
| **作者** | Guibin Zhang, Leo Lu, Fangzhou Xie（三人为 Core Contributors；v1 标 Guibin Zhang 为 Project Lead），Kang Zhu, Junhao Wang, Zhifei Xie, Zhaochen Yu, Zihang Liu, Zhongxiang Sun, Qiankun Li, Yue Liao, Heng Chang, Xiaobin Hu, Qibing Ren；通讯 Wangchunshu Zhou, Chuanrui Hu, Yafeng Deng, Shuicheng Yan |
| **机构** | NUS、EverMind AI、NTU（v1 署名 LV-NUS Lab，v2 署名 JIT-Agent Team） |
| **发表** | arXiv 预印本（v1 2026-08-26，32 页；v2 2026-09-03，24 页；cs.CL；未见会议发表信息） |
| **arXiv / 主页** | [arXiv:2608.25593](https://arxiv.org/abs/2608.25593) · [Project Site](https://bingreeky.github.io/JIT-site)（v1 首页给出，v2 删去） |
| **代码 / 权重 / 数据** | [bingreeky/JIT](https://github.com/bingreeky/JIT)（MIT，仅推理与评测，无训练代码）、[HF Org](https://huggingface.co/JIT-Agent) / [JIT-Agent/jit-27b](https://huggingface.co/JIT-Agent/jit-27b)（Apache-2.0）、[jit-meta-harness](https://huggingface.co/datasets/JIT-Agent/jit-meta-harness)（公开训练数据子集，2,852 条） |
| **类型** | 方法论文（训练专用于按题即时生成 Agent Harness 的元模型） |
| **Zotero** | 待补录（2026-12-02 两次阅读时本机 Zotero 桌面端未启动，`Connection refused`） |

> **当前深度**：完整通读 + 全图表视觉核验（2026-12-02 重读 v2 正文与附录全文，视觉核验正文全部 Figure/Table 及附录 C.1–C.9 全部 9 张案例图；对照 v1、官方代码 `bingreeky/JIT`、模型卡和公开训练数据做交叉核验；未在本地运行代码）。

## 一句话总结

提出 **Model-as-a-Harness** 范式：基于 Qwen3.6-27B 训练一个专门写代码框架（Harness）的元模型 **JIT-Agent-27B**，在推理时看到新任务后按固定四模块协议当场合成一套可执行 Harness，交给任意冻结的执行模型运行。在 9 个基准上，GLM-5.2 均值从 74.1 升至 **81.8**（+7.7），DeepSeek-V4-Flash 从 66.7 升至 **75.5**（+8.8）（Table 2，p.8）。但证据存在明显短板：**全文缺少任何消融实验**；涨幅最大的两个规划基准在公开训练数据中存在与测试集逐题一一对应的改写题；流式在线演化（Eq. 8）依赖测试时每题的真值评测反馈；且正文 Figure 1 存在图文错配瑕疵。

## 核心贡献

1. **范式与定义（Sec 1）**：将 **Harness Intelligence** 定义为可训练、可迁移、独立于底座缩放的能力维度，包含三要素：**适应性（adaptivity）**、**可靠性（reliability）**、**可演化性（evolvability）**，推动 Harness 构造从 **AOT（提前搜好一套复用）** 转向 **JIT（见题现写）**。
2. **四模块可执行协议 + HarnessFactory（Sec 3）**：将任意 Harness 形式化为固定接口的四元组 $h = (\mathbf{M}, \mathbf{P}, \mathbf{A}, \mathbf{F})$，并在统一内核下重写 13 套代表性框架形成种子库 $\mathcal{B}_0$，把自由程序生成约束在可静态校验的结构化代码空间内。
3. **三阶段训练流水线（Sec 4.1）**：Stage I 教师合成 SFT + 严格 Pareto 价值加权 DPO（学写）→ Stage II 两轮内有界诊断修复轨迹模仿（学修）→ Stage III **Evo-GDPO** 在线强化学习，将任务分、延迟、成本三路优势在候选组内**解耦归一化**并加保守前沿留存门控（学超越标杆）。

## 核心声明与实验论证链路（原文视角）

> **核心总声明（Thesis）**：Agent 能力不只由底座权重决定，Harness 同样是第一性决定因素。将 Harness 约束在四模块协议内并训练一个 27B 专职设计师（`JIT-Agent-27B`），在推理时按题现写框架，就能稳定拔高任意冻结执行模型、在效果与成本上媲美或胜过成熟固定 Harness，并在测试流中持续演化。

- **分论点 L1｜按题现写（JIT）能显著拔高不同档位的执行模型，甚至帮便宜快模型越级打赢前沿模型**
  - **为了证明什么**：冻结执行模型权重，只把默认脚手架换成 JIT-Agent 现写的定制 Harness，就能在多样化长程任务上全面涨分。
  - **做的实验（Sec 5.2, Table 2，p.8）**：覆盖 4 大类共 9 个基准，选强开源长程底座 `GLM-5.2` 和高效快模型 `DeepSeek-V4-Flash`，与同名裸模型及 6 个主流前沿模型同表对打（见下文 Table 2）。
  - **论文得出的结论**：18/18 对全涨；`GLM-5.2` 均值 74.1→**81.8**（+7.7，7/9 第一，Travel +20.2）；`DeepSeek-V4-Flash` 均值 66.7→**75.5**（+8.8，Shopping +24.8 第一，全 9 项平均超裸 `DeepSeek-V4-Pro` +8.7，DeepSearchQA +9.1、OdysseyBench +4.3 超 `GPT-5.6`）。
- **分论点 L2｜相比成熟手写固定 Harness，按题现写不仅分数有竞争力，而且更省 token、更便宜**
  - **为了证明什么**：完全锁死执行模型排除底座差异，证明增益来自任务适配的脚手架，而不是靠拉长轨迹多烧 token。
  - **做的实验（Sec 5.3–5.4, Table 3 & Fig. 3，p.8–9）**：锁死 `DeepSeek-V4-Flash` 与 `Qwen3.6-Flash`，在 DeepSearchQA、xBench-DS、AgentIF 上横向对比 5 个成熟固定 Harness（Claude Code / Codex / OpenCode / Hermes / NanoBot），同报分数、单题 token 和 API 成本，并绘帕累托前沿（见下文 Table 3 与 Fig. 3）。
  - **论文得出的结论**：6 格拿下 4 个分数第一，且 **6 格 token 与 API 成本全部最低**（较最便宜固定框架省 14.9%–54.1%，均省 36.0%），整体把帕累托前沿推向左上。
- **分论点 L3｜Harness Intelligence 可跨模型家族和尺寸即插即用迁移**
  - **为了证明什么**：同一个 27B 设计师不是过拟合某个单一底座，而是能普遍放大不同家族、不同尺寸执行模型的能力。
  - **做的实验（Sec 5.5, Fig. 4，p.9）**：用同一个冻结的 `JIT-Agent-27B` 配对 3 家族 × 2 档位共 6 个执行模型，在 4 个基准（DSQA 100 题、其余 50 题）上逐一与固定 `ReAct` 成对比较（见下文 Fig. 4）。
  - **论文得出的结论**：24/24 对全胜 ReAct，均涨 **+7.6**（DeepSeek V4 +10.2、Qwen3.6 +4.0、Mimo-V2.5 +8.6），其中 DeepSearchQA 均涨 +15.2。
- **分论点 L4｜部署后冻住参数，只靠持续更新 Harness 库就能实现测试时在线演化（Evolvability）**
  - **为了证明什么**：模型不仅能单次按题生成，还能在连续任务流中积累高分高效的脚手架经验，越做越准且不拉高交互开销。
  - **做的实验（Appendix B.1, Fig. 6，p.17–18）**：在 Shopping、Travel、OfficeBench 三条任务流上对比 Static JIT（逐题独立）vs Streaming JIT（按留存规则持续写回 $\mathcal{B}_{n+1}$ 供后续检索），追踪累计准确率、单题成本与工具调用数（见下文 Fig. 6）。
  - **论文得出的结论**：三条流末端累计准确率全部高于 Static（约 +4–5 分），同时 API 成本与工具调用数保持在同量级。
- **分论点 L5｜生成的是随任务结构而变的异构控制流，而非换皮 Prompt（Adaptivity）**
  - **为了证明什么**：四模块协议产出的不是提示词变体，而是因任务瓶颈而异的状态表示、工具门控、验证与调度原语。
  - **做的实验（Sec 5.6 Fig. 5 & Appendix C Fig. C.1–C.9，p.10, 18–23）**：定性可视化 10 套生成 Harness Atlas（DAG、5 步私密子 Agent、上下文折叠、证据桶门控锁 `final_answer`、单写者阶段寄存器、证据矩阵、步级打分稀疏上下文、解释器强类型状态、非 LLM 逐文件校验、工具白名单+失败原地重试；见下文第 5 节）。
  - **论文得出的结论**：不同任务结构诱导出了截然不同的可执行控制流与可靠性机制。

*(注：本节严格忠实于原文主张与实验对应关系；关于无消融、数据同源对应、成本与基线口径等读者批判统一放在文末第 7 节。)*

## 对我们的用处

- **按题定制 Harness 的受控接口**：用 `memory / planning / action / tool_policy` 四个 Python 模块 + `prompt.yaml` 配合固定执行内核，比放任 Agent 自由修改整仓更容易做静态校验、对照归因和沙箱隔离。
- **可复用的多目标留存与奖励门控**：Evo-GDPO 的三路解耦归一化 + 门控规则值得直接借鉴——仅当任务分不低于现有标杆（$r_i \ge \bar{r}$）时才激活延迟与成本正向奖励（Eq. 6），且仅当「分数不降且三者至少一项严格变好」才允许入库。
- **高启发性的 4 类运行时控制原语**（来自 Atlas 01–10）：门控工具暴露（Turnstile：证据桶未满不解锁 `final_answer`）、单写者阶段寄存器（Gearbox）、解释器计算写入强类型持久状态（Abacus）、非 LLM 确定性逐文件校验与失败步原地重试（Player Piano / Mulligan）。
- **实验设计的反面清单**：若做 Harness 生成器论文，必须补齐「未训练底座直写」「直接复用最强种子」「单候选 $N=1$」「去掉 Stage II/III」等消融，并将生成 Harness 本身的 token/延迟算入总成本，同时严查训练任务与测试环境（如商品库/路线）的同源对应。

---

## 1. 问题与范式：为什么从 AOT 转向 JIT？

主流自动 Harness 优化（如 AutoHarness、Meta-Harness、AHE、RHI）都隐含 **Ahead-of-Time (AOT)** 假设：离线或在线打磨出一套持久框架，指望它泛化到未来所有任务。但不同任务的最优执行脚手架差异极大——广度检索需要并行探索，终端操作适合精简串行循环，深度研究需要证据矩阵，产物构建需要依赖 DAG。JIT-Agent 将搜索摊销进一个专用元模型：看清具体题目后再即时合成该题专属的 Harness，执行模型本身参数冻结。

![Figure 1 编号红框标注](images/annotated/fig1-overview-boxes.png)

*Figure 1（原文 p.2，红框标注版；[原图](images/fig1-overview.png)）：JIT-Agent 的核心设想是不同任务结构诱导不同执行协议。*

- **`[1]` 左侧任务输入**：以 Deep Research（多线索交叉验证）与 Product Generation（收集 → 过滤 → 排序 → 构建 → 发送）展示不同任务的依赖结构。
- **`[2]` 中间协议与合成核心**：JIT-Agent 遵循可执行协议 $\Pi$，实例化 $h = (\mathbf{M}, \mathbf{P}, \mathbf{A}, \mathbf{F})$ 四个模块，包裹外部现成的 Off-the-shelf agentic LLM 执行。
- **`[3]` 右侧异构输出**：深度研究生成 `candidate × clue × doc` 证据表与缺口定向重规划；产物生成得到限宽 $\le 2$、限深 $\le 3$ 的 DAG 执行器与 Artifact Store。
- **`[4]` & `[5]` 图文错配实证（阅读发现）**：左下角标题和题目写的是 `Auto Research: Explain why browser agents fail on long-horizon tasks...`，但底下四个标签却是 `DB host / DB name / log level / API endpoint`，右下角对应的整套 Harness 也是 `discover → current file → edit → verify` 与 `Progress board: file 01 / file 02`——实际直接搬自附录 C.8 的配置文件批量迁移案例 **Player Piano**（见下节图 C.8），改图时只改了任务标题与正文描述。

![Table 4](images/table4-paradigms.png)

*Table 4（原文 Appendix A，p.17）：结构范式对比。最接近的对手是 Harness-R1（同样训练 Harness 模型、学修复、支持在线演化，仅差「是否按题即时合成」），但全文未与表内任何对手做实证跑分对比。*

---

## 2. 协议与种子库：Harness 如何被拆成四块？

论文把生成空间按合法性收窄为嵌套层级：原始文本生成空间 $\mathcal{G} \supseteq$ 语法合法 $\mathcal{H}_{\text{syn}} \supseteq$ 符合协议 $\mathcal{H}_\Pi \supseteq$ 可执行 $\mathcal{H}^{\text{exec}}_\Pi$（Sec 3.1，p.3–4）。给定任务 $\tau$、冻结执行器 $\pi_\psi$ 和能力注册表 $\mathcal{C}_\tau$（含 bash/API/MCP 工具及高层 Skills），运行一个 Harness $h = (\mathbf{M}, \mathbf{P}, \mathbf{A}, \mathbf{F})$ 产生轨迹 $\xi = (s_1, e_1, o_1, \dots, s_T, e_T, o_T)$（Eq. 1–2）。每一步按固定运行时依赖顺序 $\mathbf{M} \to \mathbf{P} \to \mathbf{F} \to \mathbf{A}$ 推进（Eq. 3，p.4）：

1. **记忆 $\mathbf{M}$**：$v_t = \mathbf{M}(\xi_{<t}, s_t) \in \mathcal{V}$ —— 将不可变完整历史与可变控制状态投影为当前步工作视图。
2. **规划 $\mathbf{P}$**：$d_t = \mathbf{P}(\tau, s_t, v_t) \in \mathcal{D}_{\text{dir}}$ —— 产出局部指令（无显式规划器时返回空指令 $d_\varnothing$ 以保持类型一致）。
3. **能力编排 $\mathbf{F}$**：$\mathcal{C}_t = \mathbf{F}(\mathcal{C}_\tau, s_t, v_t, d_t) \subseteq \mathcal{C}_\tau$ —— 按当前状态与局部指令动态过滤/暴露本步可用工具与技能子集。
4. **动作 $\mathbf{A}$**：$(s_{t+1}, e_t) = \mathbf{A}(s_t, \tau, v_t, d_t, \mathcal{C}_t) \in \mathcal{S} \times (\mathcal{U} \sqcup \mathcal{Y})$ —— 更新控制状态，发出工具调用 $e_t \in \mathcal{U}$ 或终止输出 $e_t \in \mathcal{Y}$；共享内核 $\text{Exec}(e_t; \mathcal{C}_t)$ 返回观测 $o_t$ 并追加进 $\xi_{\le t}$。

![Table 1](images/table1-seed-bank.png)

*Table 1（原文 p.5）：HarnessFactory 种子库 $\mathcal{B}_0$（$K_0 = 13$ 套手写代表性框架）。关键观察：最后一列能力编排 $\mathbf{F}$ 中 11/13 套都是 `Full registry`，仅 DeepAgent 用 `Tool search`、AOrchestra 用 `Agent Delegation`——「按阶段动态门控工具」几乎不在种子库里，而是在后续生成的 Harness 中涌现（如 Turnstile、Gearbox、Mulligan）。公开代码里仅包含 11 套（少了 ReAct 与 AOrchestra）。*

---

## 3. 训练流水线与推理架构

生成器底座为 **Qwen3.6-27B**，输入上下文为 $c_\tau = (\tau, \Pi, \mathcal{C}_\tau, \mathcal{E}_\tau)$（任务、协议、工具表、从库中检索的参考 Harness），由协议与执行校验器 $\text{Valid}_\Pi(h; \tau, \pi_\psi, \mathcal{C}_\tau) \in \{0, 1\}$ 输出通过标记或结构化诊断。

![Figure 2 编号红框标注](images/annotated/fig2-training-pipeline-boxes.png)

*Figure 2（原文 p.5，红框标注版；[原图](images/fig2-training-pipeline.png)）：三阶段「写 → 修 → 演化」训练流程。*

- **`[1]` Stage I — 学会按题定制（SFT + 价值加权 DPO，Eq. 4）**：
  - 用冻结的更强教师 $q_\phi$ 看到同任务类型抽样的 3 套种子 $\mathcal{E}_\tau \subset \mathcal{B}_0^{(d(\tau))}$ 后合成 Harness，仅保留通过静态与执行校验的样本做 SFT。
  - 再在同一执行模型与相同随机种子下比较候选，按严格 Pareto 改善规则构造偏好对：仅当 $r^+ > r^-$ 且 $\ell^+ \le \ell^- \land \kappa^+ \le \kappa^-$ 且至少一个效率轴严格更优时才计入 $h^+ \succ_\tau h^-$，并按综合收益差 $\Delta_{\text{val}} = \alpha_r(r^+ - r^-) + \alpha_\ell[\ell^- - \ell^+]_+ + \alpha_\kappa[\kappa^- - \kappa^+]_+$ 加权做锚定于 SFT checkpoint 的 DPO。
- **`[2]` Stage II — 学会有界修复（Repair Imitation，Eq. 5）**：
  - 收集编译错、接口不匹配、工具调用失败或运行时异常的失败 Harness $\tilde{h}^{(0)}$ 及结构化诊断 $g^{(0)}$，让教师输出局部补丁 $\Delta^{(k+1)}$ 并确定性应用 $\tilde{h}^{(k+1)} = \text{Apply}(\tilde{h}^{(k)}, \Delta^{(k+1)})$。
  - **只保留 $K^\star \le 2$ 轮内修通的轨迹**做教师强制模仿，聚焦可局部恢复的常见故障，而非推倒重写。
- **`[3]` Stage III — 在线超越标杆（Evo-GDPO 采样与对照）**：
  - 在线轮次 $n$ 从当前库 $\mathcal{B}_n$ 检索高质量先验 $\mathcal{E}_{\tau,n}$，采样 $G > 1$ 个候选，与库中当前标杆（取最高分，平手依次比低延迟、低成本，记为 $(\bar{r}, \bar{\ell}, \bar{\kappa})$）在**同执行模型、同预算、同种子**下评估；修不通的候选给最低分，但其修复耗时与费用照样计入效率指标。
- **`[4]` 三路解耦优势与保守库更新（Eq. 6–7）**：
  - 三路奖励定义为：
    - $R_i^{\text{rew}} = r_i + \lambda_{\text{evo}}[r_i - \bar{r}]_+$（超过现任标杆给额外演化奖）
    - $R_i^{\text{lat}} = \mathbb{I}[r_i \ge \bar{r}][\bar{\ell} - \bar{\ell}_i]_+$、$R_i^{\text{cost}} = \mathbb{I}[r_i \ge \bar{r}][\bar{\kappa} - \bar{\kappa}_i]_+$（**只有分数不掉才奖励省时省钱**）
  - 为防止三个量纲互相淹没，先在组内分别 z-score 标准化得到 $A_i^{\text{rew}}, A_i^{\text{lat}}, A_i^{\text{cost}}$，再按 $w_{\text{rew}} > w_{\text{lat}} + w_{\text{cost}}$ 加权求和得到 $A_i^\Sigma$，做批归一化后输入 clipped PPO（带对 Stage-II checkpoint 的 token 级 KL 惩罚）。
  - **库更新规则**：仅当候选分数 $\ge$ 当前前沿且在分数、延迟、成本中至少一项严格占优时，才写入 $\mathcal{B}_{n+1}$。

**两种推理模式（Sec 4.2，p.7）**：
- **Static inference**：并行生成 $N$ 套候选、选出 1 套、只执行这 1 套（附带两轮内校验修复）。论文未写如何选那 1 套；核对官方代码 `jit/selector.py` 可知，默认 `N = 3`，先静态过滤出写全 5 个模块块（`n_sub == 5`）的候选，再按 `auto` 策略优先用自托管端点的 `prompt_logprobs` 计算 **completion tokens 的对数概率之和**取 argmax（闭源接口回退为 LLM-as-a-Judge 选 JSON；若无有效分则兜底取 rollout 0）。
- **Streaming inference（Eq. 8）**：按任务流逐题从 $\mathcal{B}_n$ 检索先验、生成并执行 1 套 $h^\dagger_n$，得到环境评测 $m_n = \text{Eval}(\xi_n) = (r_n, \bar{\ell}_n, \bar{\kappa}_n)$ 后，按 Stage-III 留存规则决定是否更新 $\mathcal{B}_{n+1}$ 供后续题目检索；生成器参数 $\theta$ 冻结不动。

---

## 4. 实验结果与核心数字

评测覆盖 4 类共 **9 个基准**（全部归一化至 0–100，越高越好，Sec 5.1，p.7）：
- **Deep Research**：BrowseComp-Plus（Acc）、DeepSearchQA（Answer F1）、xBench-DS（Acc）
- **Daily Work**：AgentIF-Oneday（归一化加权 rubric 分）、PinchBench（均分）
- **Planning**：DeepPlanning-Shopping（购物车匹配率）、DeepPlanning-Travel（复合约束分）
- **Workspace**：OfficeBench（成功率）、OdysseyBench（成功率）

![Table 2](images/table2-main-results.png)

*Table 2（原文 p.8）：9 个基准主表。JIT 两行与同名裸模型配对，18 对全部提升；GLM-5.2 均值 74.1 → 81.8（+7.7），占 7 列第 1；DeepSeek-V4-Flash 均值 66.7 → 75.5（+8.8），占 Shopping 第 1（83.9），且在全部 9 列平均反超裸 DeepSeek-V4-Pro +8.7。*

- 涨幅极度不均：最大在规划类（V4-Flash Shopping **+24.8**，GLM-5.2 Travel **+20.2**），最小在工作区类（V4-Flash Office **+2.4**、Odyssey **+2.0**）。
- 摘要强调 V4-Flash 在 DeepSearchQA 超过 GPT-5.6（+9.1，85.1 vs 76.0），但同列裸 GLM-5.2（89.2）、Gemini 3.5 Flash（88.0）、Kimi K2.7 Code（87.8）其实都高于 85.1。

![Table 3](images/table3-harness-comparison.png)

*Table 3（原文 p.8）：固定执行模型对比 5 个成熟固定 Harness（Claude Code、Codex、OpenCode、Hermes、NanoBot）。6 个格子里 JIT-Agent 拿下 4 个分数第 1，且 6 个格子的 token 与 API 成本全部最低（较最便宜固定 Harness 省 14.9%–54.1%，均省 36.0%）。两处分数未登顶：V4-Flash AgentIF 输给 Claude Code（63.8 vs 66.9），Qwen3.6-Flash DeepSearchQA 输给 NanoBot（70.3 vs 74.2）。*

![Figure 3](images/fig3-cost-performance.png)

*Figure 3（原文 p.9）：DeepSearchQA 与 AgentIF 的成本–性能帕累托前沿（实心为 DeepSeek-V4-Flash，空心为 Qwen3.6-Flash）。DeepSearchQA 前沿由 JIT + V4-Flash（85.1 / $0.066）独占；AgentIF 前沿由两个 JIT 点与 Claude Code + V4-Flash 共同构成。*

![Figure 4 编号红框标注](images/annotated/fig4-model-pairs-boxes.png)

*Figure 4（原文 p.9，红框标注版；[原图](images/fig4-model-pairs.png)）：跨 3 个模型家族 × 2 个尺寸（共 6 个执行模型）× 4 个基准（DSQA 100 题、其余 50 题），24 对全部高于 ReAct，平均 +7.6（DeepSeek V4 +10.2、Qwen3.6 +4.0、Mimo-V2.5 +8.6）。注意纵轴不从 0 开始，且存在三处口径异常：*

- **`[1]` 同模型基线与 Table 2 差 10 分**：JIT + V4-Flash 在 DeepSearchQA 同样是 85.1，但 Table 2 裸模型是 76.2（+8.9），这里 ReAct 只有 66.1（+19.0）。
- **`[2]` V4-Pro Shopping 反向倒挂**：Table 2 裸 V4-Pro 是 71.1，这里 ReAct 是 81.6（高出 10.5 分）。若按这里的基线看，V4-Pro（81.6）与 JIT + V4-Flash（83.9）只差 2.3 分，而非 Table 2 呈现的 12.8 分。
- **`[3]` 50 题子集成功率精度矛盾**：图注声称 OfficeBench 为 50 题子集且指标为成功率（单次评测理应为 2.0 的整数倍），图中却出现 61.0、63.4、73.0、75.0，且 V4-Flash 的 61.0 / 63.4 与 Table 2 全量结果逐位相同。

![Figure 6](images/fig6-streaming.png)

*Figure 6（原文 Appendix B，p.18）：Static JIT（虚线）vs Streaming JIT（实线）在 3 个任务流上的累计准确率、单题成本与工具调用数。从 PDF 矢量曲线读取末端累计准确率（Static / Streaming）：Shopping 78.9 / 84.3（+5.4）、Travel 58.0 / 61.9（+3.9）、OfficeBench 60.5 / 64.8（+4.3）。论文既未给出末端具体数值，也未说明所用执行模型；注意中排与下排的成本/工具调用波动曲线在静态与流式间高度重合。*

---

## 5. 生成的 Harness Atlas（全 10 个案例拆解）

正文 Section 5.6（Fig. 5）与附录 C（Fig. C.1–C.9）共展示 10 套生成 Harness（Atlas 01–10）。逐图核验后，它们可归为 **4 类可迁移的运行时控制原语**：

### A. 依赖图与有界递归分治（01 Palimpsest / 02 Trapdoor / 03 Origami）

![Figure 5](images/fig5-palimpsest.png)

*Figure 5（Atlas 01，原文 p.10）Palimpsest：把「找联系人 → 排除 Tom → 排序 → 建 Excel → 发邮件」编译成依赖 DAG，`GraphPlanAction` 限制并行度 $\le 2$、深度 $\le 3$，`GraphPlanMemory` 用 Artifact Store 缓存各节点产出供下游复用。*

### B. 门控与单写者阶段状态机（04 Turnstile / 05 Gearbox）

![Figure C.3](images/figC3-turnstile.png)

*Figure C.3（Atlas 04，原文 p.19）Turnstile：旅行规划（重庆 → 郑州，11 月 12–18 日，3 人 2 间，即测试集第 117 题）。`TravelPlanning` 先输出 JSON 清单，`DataStoreMemory` 为车次/酒店/景点/餐饮/路线建独立证据桶，`DynamicToolPolicy` 在 `is_complete()` 为真之前**直接锁死并隐藏 `final_answer` 工具**——记忆在这里不是压缩器，而是可执行覆盖率契约。*

![Figure C.4](images/figC4-gearbox.png)

*Figure C.4（Atlas 05，原文 p.20）Gearbox：先查 45 分钟车程内中餐馆再做单页交互 HTML 指南。`PhaseAction` 是共享 `search → collect → build` 阶段寄存器的**唯一写入者**，收集到足够结构化记录后切换阶段；`PhaseToolPolicy` 与 `PhaseAwareMemory` 只读该寄存器，同步切换可用工具集与按阶段定制的压缩 schema（达 85% 预算时按 schema 压缩并丢弃原始网页）。*

### C. 证据显著性筛选与可信计算状态（06 Pegboard / 07 Appraiser / 08 Abacus）

### D. 确定性逐文件校验与事务式步级修复（09 Player Piano / 10 Mulligan）

![Figure C.8](images/figC8-player-piano.png)

*Figure C.8（Atlas 09，原文 p.23）Player Piano：批量生产配置迁移（修改 DB host、DB name、log level、API endpoint——即 Figure 1 左下/右下被错贴的原始案例）。`StructuredPlanning` 产出类型化 JSON 步骤，由 Python 派发器按 `step["type"]` 分发；每改完一个文件由**非 LLM 确定性校验器**判定放行或原地重试（$\le 2$ 次），`ProgressiveTaskMemory` 将逐文件进度板渲染进系统提示并保留原件与改动记录。*

全 10 套 Atlas 速查表：

| 编号 & 名称 | 所属范式 | 任务类型 | 核心运行时机制 |
|---|---|---|---|
| 01 **Palimpsest**（Fig. 5） | 图与递归 | 联系人筛选建表发邮件 | 依赖 DAG + `ThreadPool <= 2, depth <= 3` + Artifact Store |
| 02 **Trapdoor**（Fig. C.1） | 图与递归 | 多跳学术人物溯源 | 合成 `delegate` 工具被拦截为 5 步私密子 Agent + `FactGraphMemory` 键值事实提取 |
| 03 **Origami**（Fig. C.2） | 图与递归 | 强约束跨季服装搭配 | ROMA 子任务隔离（并行 $\le 2$、深度 $\le 3$）+ `fold_thought` 仅折叠活跃工作上下文（每子任务 $\le 3$ 次） |
| 04 **Turnstile**（Fig. C.3） | 门控与状态机 | 多约束长途旅行规划 | 分桶证据清单 + `is_complete()` 未过前禁止暴露 `final_answer` |
| 05 **Gearbox**（Fig. C.4） | 门控与状态机 | 搜餐厅并做单页 HTML | 单写者 `search→collect→build` 寄存器联动切换工具表与记忆 schema |
| 06 **Pegboard**（Fig. C.5） | 证据与计算 | 6 线索演员身份识别 | `candidate × clue × doc_id` 证据矩阵，空格与矛盾驱动重规划及溯源核验 |
| 07 **Appraiser**（Fig. C.6） | 证据与计算 | 《本草纲目》草药鉴别 | 每步辅助 LLM 给观测打 1–5 分；完整轨迹落盘，上下文仅渲染首、尾 + Top-K |
| 08 **Abacus**（Fig. C.7） | 证据与计算 | 区域与国家数值排名 | Shell/Python 算完输出 `RESULT_JSON` 经 `json_repair` 写进强类型状态并每步注入，避免口算 |
| 09 **Player Piano**（Fig. C.8） | 校验与回滚 | 批量生产配置迁移 | Python 类型化步骤派发 + 非 LLM 确定性单文件校验（失败重试 $\le 2$）+ 逐文件进度板 |
| 10 **Mulligan**（Fig. C.9） | 校验与回滚 | DOCX 提学号并重命名 | 按计划白名单隐藏无关工具；失败步原地重试 $\le 2$ 次，仅成功执行才提交进 `FullHistoryMemory` |

注意：10 个案例均由作者精选；全文没有统计全量评测中生成 Harness 的结构多样性分布、修复触发率、平均修复轮数或最终不可执行比例。

---

## 6. 代码、权重与公开数据交叉核验

| 核对项 | 论文表述 | 实际核验结果 |
|---|---|---|
| 公开权重 `JIT-Agent/jit-27b` | 三阶段训练的 JIT-Agent-27B | 模型卡注明「在 Stage-I 模型上用最终研究版 checkpoint 蒸馏得到」，并非论文最终 Evo-GDPO checkpoint 本身 |
| 参考先验注入方式 | 从库中检索少量高质量先验 $\mathcal{E}_\tau$ | 代码默认把 11 套种子的文字描述全部塞进 prompt（约 13k token），无检索；另一模式为随机抽 3 套源码 |
| Streaming 演化实现 | Eq. (8) 与 Fig. 6 展示在线库更新 | 官方代码仓未包含库更新与检索逻辑 |
| 种子库与基准覆盖 | 13 套种子、9 个基准 | 代码仅含 11 套种子（缺 ReAct、AOrchestra）与 7 个基准（缺 BrowseComp-Plus、PinchBench） |
| 候选选择策略 | 论文未说明 N 选 1 规则 | `jit/selector.py`：先筛选 `n_sub == 5` 完整块，再 `auto` 优先按 `prompt_logprobs` 对数概率之和 argmax，不可用时退回 LLM judge |
| 训练任务来源 | 「已有基准和环境」+ 合成任务（p.5 引 WebWalker、TaskCraft、ClawGym 等） | 公开训练子集 `jit-meta-harness` 含 DeepPlanning-Travel 117 题、Shopping 117 题、AgentIF 94 题格式数据 |

**训练题与测试题一一对应（交叉核验发现，原文未披露）**：
- **DeepPlanning-Travel**：公开训练子集中 117 题编号为 `travel_zh_0…119`（测试集 120 题仅缺 33、61、91）。同编号对照：出发地与目的地 **117/117** 相同，连出发日期也相同的达 **116/117**（错位随机配对三项全同率仅 1.5%）；人数、预算与约束做了改写。
- **DeepPlanning-Shopping**：117 题编号 `levelX_caseY` 覆盖 120 个测试编号中的 117 个。测试集每个 case 有独立商品库，训练题中 41 处带引号商品名全部可在同编号测试商品库中找到（跨 case 匹配率仅 22%）。
- **边界说明**：未查到逐字相同的原题（Travel 中英文、Shopping、AgentIF、DeepSearchQA、OfficeBench 经 60 字符片段比对均为 0），Travel 训练题也未出现测试集标准酒店名或车次，故不构成直接答案泄漏；但生成器在训练阶段见过同路线、同商品库、同工具集的改写题，削弱了这两个涨幅最大基准上「零样本按题泛化」的说服力。AgentIF 94 题与测试题不相似；xBench 加密、OdysseyBench 结构不同，未核查。

---

## 7. 局限与读者批判

- **作者表述的局限与版本变化**：v2 全文没有 Limitations 或 Future Work 节。v1 Section 7 的 `Future Work`（p.18）曾坦承生产系统不必像本文这样每次从零重写整个脚手架，可以保留稳定核心、仅按需生成或替换局部模块，且长期趋势是把 Harness 合成/修复能力内化进基座模型；v2 删去了整段并删除了首页项目网站链接。
- **读者批判（独立分析，非原文主张）**：
  1. **零消融导致核心主张缺乏归因**：缺少「未训练 Qwen3.6-27B 直写」「强闭源模型直写」「直接用 13 套种子里最佳单套」「去掉 Stage II / III」「$N=1$」等对照（而官方代码已内置切换任意 meta-model 与固定种子跑分入口）。仅凭 Table 2 无法区分增益来自「三阶段训练出来的 Harness Intelligence」还是「四模块模板 + 按题写脚本本身」。
  2. **Streaming JIT 依赖测试时真值评测反馈**：Eq. (8) 在线更新 $\mathcal{B}_{n+1}$ 需在每道测试题后取得 $m_n = \text{Eval}(\xi_n)$（含任务 reward $r_n$）。论文未说明无标部署时如何替代真值判分器；且 Table 2 未写明采用 Static 还是 Streaming——对照 Fig. 6 末端读数（Streaming 84.3 / 61.9 / 64.8 vs Static 78.9 / 58.0 / 60.5），Table 2 的 V4-Flash 分数（83.9 / 61.3 / 63.4）明显更接近 Streaming（而 Static 在 OfficeBench 的 60.5 甚至略低于裸模型 61.0）。若 Table 2 实际启用了 Streaming，则相对静态基线多了测试流反馈红利。
  3. **规划基准存在训练–测试同源改写对应**：Table 2 涨幅最大的两列（Shopping +24.8、Travel +20.2）恰好与公开训练子集存在 117/120 同编号同商品库/同路线对应。
  4. **成本与 token 统计很可能遗漏生成器开销**：每套生成 Harness 中位约 3.1 万字符（约 7.7k token），默认 $N=3$ 套且每套输入仅参考材料就约 13k token。官方代码仅统计执行阶段 token；论文未说明 Table 3 是否计入 27B 生成器与修复开销。且 Table 3 中固定 Harness 单价几乎恒定（V4-Flash 约 $0.141/M token），而 JIT 行高达 $0.165–$0.204/M token，计费口径存疑。
  5. **基线与实验口径多处不一致且无误差棒**：Table 2 裸模型框架未说明，与 Fig. 4 的 ReAct 在同模型上相差达 10 分（DSQA 76.2 vs 66.1；V4-Pro Shopping 71.1 vs 81.6）；Fig. 4 OfficeBench 50 题子集出现非偶数成功率；全篇所有主表均无多次运行方差；Table 4 列出的所有 AOT/在线优化对手（Meta-Harness、RHI、Harness-R1 等）均未参与实证对比。
  6. **候选选择偏好短代码 & 跨模型迁移边界不清**：`selector.py` 用未做长度归一化的 summed log-probability 排序，天然偏向更短的 Harness；此外，训练阶段执行模型池 $\mathcal{M}$ 未披露，无法确认 Fig. 4 中的测试执行模型是否已在训练期见过。
  7. **正文 Figure 1 图文错配**：左下角 `Auto Research` 任务文案与底下 4 个数据库/日志配置 tag 及右下角文件迁移流程图明显错位（实为 C.8 Player Piano）。

---

## 8. 与相关工作及 Agent 主线的关系

| 论文 | 关系 |
|---|---|
| [HyperHarness](../%5BArxiv%202611.29062%5D%20HyperHarness%20%28Microsoft%29/) | 最近似范式：同样训练共享生成器单遍输出定制 Harness，但按用户交互历史定制而非按单题即时生成 |
| [Meta-Harness](../%5BArxiv%202603.28052%5D%20Meta-Harness%20%28Stanford%29%20%E2%AD%90/)、[AutoHarness](../%5BArxiv%202603.03329%5D%20AutoHarness%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/)、[RHI](../%5BArxiv%202607.15524%5D%20RHI%20%28Sakana%20AI-Berkeley%29%20%E2%AD%90/) | 本文归为 AOT 范式，仅在 Table 4 做结构对照，未做同条件跑分 |
| [Rethinking Harness Evolution](../%5BArxiv%202607.12227%5D%20Rethinking-Harness-Evolution%20%28UW-AI2%29/) | 补齐本文缺失的等预算简单基线与严格留出集检验的方法论参照 |
| [BaseRSI](../%5BArxiv%202611.24578%5D%20BaseRSI%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-NUS%29%20%E2%9C%85/)、[MASS](../%5BArxiv%202610.12176%5D%20MASS%20%28Berkeley-Sakana%20AI%29%20%E2%AD%90/) | 将 Harness 增益内化进执行模型权重；本文冻结执行模型，转而训练外部 Harness 生成器 |
| [MemEvolve](../../Memory/%5BArxiv%202512.18746%5D%20MemEvolve%20%28OPPO-NUS%29%20%E2%9C%85%E2%AD%90/)、[G-Memory](../../Memory/%5BNeurIPS%202025%20Spotlight%5D%20G-Memory%20%28NUS-%E5%90%8C%E6%B5%8E-NTU%29%20%E2%9C%85/)、[MemGen](../../Memory/%5BICLR%202026%5D%20MemGen%20%28NUS%29%20%E2%9C%85/) | 同一一作（Guibin Zhang）系列演进：从单模块记忆演化（MemEvolve）扩展到四模块整套 Harness 即时生成 |

## BibTeX

来自 arXiv 官方导出（2026-12-02 核对）：

```bibtex
@misc{zhang2026jitagentscalingharnessintelligence,
      title={JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution},
      author={Guibin Zhang and Leo Lu and Fangzhou Xie and Kang Zhu and Junhao Wang and Zhifei Xie and Zhaochen Yu and Zihang Liu and Zhongxiang Sun and Qiankun Li and Yue Liao and Heng Chang and Xiaobin Hu and Qibing Ren and Wangchunshu Zhou and Chuanrui Hu and Yafeng Deng and Shuicheng Yan},
      year={2026},
      eprint={2608.25593},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2608.25593},
}
```
