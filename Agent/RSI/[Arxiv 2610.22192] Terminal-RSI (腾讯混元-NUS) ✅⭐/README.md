# Terminal-RSI: Recursive Self-Improving Terminal Agents via Recursive Self-Rewrite and Policy-Refine

| 元信息 | |
|---|---|
| **标题** | Terminal-RSI: Recursive Self-Improving Terminal Agents via Recursive Self-Rewrite and Policy-Refine |
| **作者** | Junyao Yang$^{1,2,*}$, Zongxia Li$^{1,3,*}$, Yucheng Shi$^{1,*}$, Zhongzhi Li$^{1,4}$, Ruhan Wang$^{1,5}$, Ruiwen Zhou$^2$, Haitao Mi$^1$, Shuicheng Yan$^{2,\dagger}$, Leowei Liang$^1$（`*` Equal Contribution，`†` Corresponding Author；通讯作者 `junyaoyang@u.nus.edu`, `tberiusyang@global.tencent.com`） |
| **机构** | $^1$Tencent Hy Frontier、$^2$National University of Singapore (NUS)、$^3$University of Maryland, College Park、$^4$University of Georgia、$^5$Indiana University |
| **发表** | arXiv 预印本（v1 `2026-10-15`，v3 `2026-10-30`，`cs.AI`，26 页 16 图 5 表） |
| **arXiv** | [arXiv:2610.22192](https://arxiv.org/abs/2610.22192) |
| **代码 / 主页 / 权重** | [jyyang26/Terminal-RSI](https://github.com/jyyang26/Terminal-RSI)（Apache-2.0） · [项目主页](https://jyyang26.github.io/terminal-rsi/) · [Teriminal-RSI/Terminal-RSI-27B](https://huggingface.co/Teriminal-RSI/Terminal-RSI-27B)（BF16 55.56 GB / 27.78B 参数，Apache-2.0） |
| **类型** | 方法与系统论文（面向终端长程智能体的「递归自重写 SFT × 评论家传承 PPO」五阶段协同演化框架） |
| **Zotero** | 待同步（Zotero 启动后 `zot.py add-arxiv 2610.22192`，见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整精读 + 全图表高分辨率裁剪与红框视觉核验（2026-12-05 通读 `2610.22192v3` 全部 26 页，涵盖正文 Sec 1–5、References、Appendix A–H，并交叉核对了官方 GitHub 仓库脚本/YAML 配置与 Hugging Face 模型卡；目录按最新精读规范标为 `✅⭐`）。

---

## 一句话总结

**Terminal-RSI** 针对长程终端智能体在多轮工具交互中的**时间膨胀衰减（Temporal Dilation）**、**跨阶段迭代价值漂移（Value Drift）**与**局部进展奖淹没终态完成（Proxy–Outcome Mismatch）**三大难点，提出将先导工作 [Recursive Self-Rewrite (RSR)](../%5BArxiv%202610.02826%5D%20Recursive-Self-Rewrite%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)（跨 Harness 搜解 → Runbook 抽象与防泄漏复核 → 标准 Harness 重走并仅更新 Actor）与携带**递归评论家交接（Critic Handoff）**的强化学习 **Recursive Policy-Refine (RPR)** 交替耦合：**RPR** 先经 **Warm-up Critic Model** 与每阶段初 **4 步冻结 Actor 的局部价值校准**稳住基线，再以 **FDR → SPR**（家族稠密分位归一化 → 严格成功优先 + 饱和进度奖）与 **Turn-Boundary Skip-Observation GAE（TB-GAE）** 协同优化。从 `Qwen3.8-27B` 起步经由 `Base → RSR-1 → RPR-1 → RSR-2 → RPR-2` 五阶段演化得到 **Terminal-RSI-27B**：在 **Terminal-Bench 4.0 / 2.1 / 3.0 / Hard** 分别达到 **19.84% / 86.52% / 16.95% / 79.00%**（四套件等权均值由 `20.68%` 升至 **`50.58%`**）；在 **LHTB** 上过程奖励从 `0.21` 升至 **`0.37`**（严格完成从 `0/46` 升至 **`5/46`**），严格不重叠集 **SWR100** 从 `3.00%` 翻倍至 **`6.00%`**（但从 `RPR-1` 起进入平台期）。**核验提示**：跨源审阅附录与官方仓库配置显示，实验尚缺等算力的单组件消融，RPR-1 配置实际上退化为单位常数的标准 GAE（`gamma_turn=lambda_turn=1.0`）且 RPR-2 配置未启用 `TB-GAE`，部分留存阶段数字在 `Mean@3` 之外亦存在 `R=2` 历史汇总与直接按最终基准择步的现象。

---

## 核心贡献

1. **交替耦合「仅改 Actor 的自重写 SFT」与「评论家传承的策略精炼 RL」（Sec 1 & 2.1，Figures 2–3）**：确立 `Base → RSR-1 → RPR-1 → RSR-2 → RPR-2` 五阶段迭代架构；在跨 Harness 探索并经过泄漏过滤的原生重放阶段（`RSR`）冻结并透传 Critic 参数（$\Delta\phi|_{\text{RSR}}=0$），在每轮 `RPR` 前先准备 `Warm-up Critic Model` 并执行 **4 次冻结 Actor 的局部 Critic 校准**，配合 `RPR-2` 将 Actor 学习率下调 5 倍（$5\times 10^{-7}\to 1\times 10^{-7}$）而维持 Critic 学习率（$1.5\times 10^{-5}$），使 `RPR-2` 全程 Critic 解释方差保持正值（`EV = 0.01–0.52`）。
2. **提出 `FDR → SPR` 奖励演化与 `TB-GAE` 轮边界信用分配（Sec 2.2–2.4，App. B–C）**：`FDR` 按任务族历史测试项 90 分位 $D_f$ 归一化；`SPR` 通过 $S + P/(P+D'_f)$ 将严格终态成功（$\ge 1$）与有界凹函数局部进度（$<1$）隔离，配合离线校准在 4,352 条固定轨迹重算中把失败轨迹占比从 `50.09%` 压至 `28.72%`（且得分 $\ge 1$ 的失败数从 `158` 降至 `0`）。形式化推导跳过环境观测节点、仅在交互轮边界触发衰减的 `TB-GAE`，给出跨分片无损接续条件（须同时传递 $v_{b+1}$ 与 $A_{b+1}$）与 Critic 误差分解。
3. **跨六大终端/长程基准的五阶段系统实证与诚实边界揭示（Sec 3 & 5，Tables 2–5，Figures 4–16）**：在 `TB-4.0 / 2.1 / 3.0 / Hard`、`LHTB`、`SWR100` 上报告完整阶段轨迹（含废弃分支、回撤与未完全对齐的历史口吻），并公开代码与 27.78B BF16 权重；同时用结构难度分层与 `Embedding-drift` / `Rust–C FFI` 定性案例剖析「输出等价测试通过但架构依赖 Python 代理」的验证器覆盖盲区。

---

## 对我们的用处

- **多轮 RL 奖励防刷分配方（`FDR → SPR` + 家族分位再校准）**：终端/代码代理极易出现「局部单测通过很多却卡死终态门槛」——直接把奖励写成 $S + P/(P+D'_f)$（先保证失败严格 $<1$、成功严格 $\ge 1$，且利用凹形边际递减 $\partial^2/\partial P^2 < 0$ 抑制无休止刷中间测试），再配合附录 B 的两级启发式规则（高频高分失败族除数 $\times 2$、长程低收益族除数 $/4$），是可直接照搬的数据驱动调奖模板。
- **「SFT 自举 ↔ RL 精炼」交替闭环的 Critic 传承纪律**：跨轮交替跑 SFT 和 PPO 时，既不要每次重头冷启 Critic（`Warm-Up` 初始 `EV = -1.15`），也不要直接拿旧 Critic 硬训新 Actor——保留上一轮 Critic 穿过 SFT 阶段，并在 RL 阶段开始先冻结 Actor 跑少数步 Critic-only 校准（本文为 4 步）+ 下调后继阶段 Actor 学习率。
- **官方 Harbor/Slime 配置里血泪总结出的两个静默训练 Bug**：开源配置 `harbor_rpr1_fdr.yaml` 注释披露了极隐蔽的工程坑：① 框架核心的 `rollout_shuffle` 未接入 `HarborTaskDataSource`，导致按任务族前缀字典序取 batch 时每个 256 batch 只含 5–6 个同难度家族；② `max_turns: 60` 在第 20 步右截断了 **76.6%**（`196/256`）的轨迹且失败题中位数正好卡死在 60 轮（须放开至 `500` 让长程耗时/上下文上限先绑定）。
- **警惕验证器覆写盲区（Case Study 2 `Rust–C FFI`）**：`Terminal-RSI-27B` 第一次尝试用 Rust 调 C 只做了链路冒烟测试，真正求值转包给了 Python 脚本来完美匹配浮点/科学计数法格式，从而 100% 通过隐藏输出模糊测试——做代码与系统 Agent 评测时，输出黑盒等价绝不等于架构/内存/性能约束达标。

---

## 1. 动机、五阶段循环与核心算法（Sec 1–2, App. B–D）

### 1.1 五阶段全貌与三大痛点（Sec 1, Figure 1）

![Figure 1: 五阶段跨六大基准演化总览](images/fig1-stage-overview.png)

*Figure 1（原文 p.1；注：Page 1 含 PDF 流语法兼容问题，须用 `pypdfium2` 渲染裁剪）：`Base → RSR-1 → RPR-1 (step 20) → RSR-2 → RPR-2 (step 18, Terminal-RSI-27B)` 五阶段在六大基准上的演化曲线。蓝菱形虚线为 `RSR`（自重写 SFT），蓝星实线为保留的 `RPR` 检查点，灰色折线为废弃的继续训练/对照分支。*

长程终端 Agent 要把探索转化为可复现策略、把局部进展转化为端到端完成，必须解决三大障碍（Sec 1, p.2）：
1. **时间膨胀（Temporal Dilation）**：生成几百个 token 可能只是一条 shell 命令，而环境返回数千个观察 token 不含任何策略决策。标准 Token 级 GAE 即便屏蔽观测 loss，仍会经由递归节点对远期信用按文本长度反复乘以 $\gamma\lambda$ 衰减，导致“决策相同但日志更啰嗦”的两条轨迹分到的优势不同；同时，基于总结（summarization）的压缩会改变条件历史，破坏精确边界传递。
2. **递归监督下的价值漂移（Value Drift）**：`RSR` 重写改变了 Actor 偏好的动作与状态分布，随后的 RL 与奖励再校准（`FDR → SPR`）又会改写回报尺度。每次切换重置 Critic 会丢掉已学到的结果结构；直接原封复用不校准则会把系统性预测偏差带入下一轮优势估计。
3. **奖励错位（Proxy–Outcome Mismatch）**：不同任务族校验点数量悬殊；固定轨迹审计发现旧 `FDR` 下失败轨迹竟吸走了 **50.09%** 的总奖励质量，其中 158 条失败轨迹得分 $\ge 1$、48 条甚至通过了所有场景单测却漏掉终态大门。

### 1.2 交互形式化、验证自重写与评论家传承（Sec 2.1，Figures 2–3）

![Figure 2 编号红框标注](images/annotated/fig2-overall-framework-boxes.png)

*Figure 2（原文 p.3，红框标注版；[原图](images/fig2-overall-framework.png)）：Terminal-RSI 总体双阶段循环框架。*

对照红框 `[1]`–`[4]` 拆解整体架构：
- **`[1]` 初始配对（Actor `RSR-1` + `Warm-up Critic Model`）**：从冻结 `RSR-1` Actor、单独跑满 **1 个 SWR epoch** 训练价值头得到的 `Warm-up Critic Model`（$\phi_{\text{seed}}$）起步进入首轮 `RPR-1`（并非冷启动价值头）。
- **`[2]` 仅更新 Actor 的验证自重写（`RSR`, Eqs. 2–3）**：保留策略 $\theta_k^+$ 在多套互补 Harness $H \in \mathcal{H}$ 下探索出通过保护验证器 $\mathcal{V}_x(\tau)=1$ 的解，由 Planner 剥离内部控制消息 $\mathcal{C}(\tau)$ 提炼为通用操作手册 `runbook` $b_\ell$；只允许看公开题面与 `runbook` 的审查器过二元泄漏/兼容性门 $q(x,b_\ell)=1$ 后，交由同一策略 $\theta_k^+$ 在**标准目标 Harness $H_0$** 下重新从零独立执行 $\widetilde{\tau}_{\ell m}\sim E_k(x, b_\ell)$；再对同时通过验证器与泄漏检查（$a_x(\widetilde{\tau}_{\ell m}) = \mathcal{V}_x q_{\text{leak}}=1$）并剥离私有 `runbook` 的轨迹集合 $Q_k^{\text{clean}}$ 做均匀重采样，以掩码极大似然更新 Actor（Appendix D 指出在原生重放且环境转移与 $\theta$ 无关假设下等价于前向 KL 最小化 $\mathcal{D}_{\text{KL}}(Q_k^{\text{clean}} \| P_\theta)$）。
- **`[3]` 跨过 RSR 的 Critic 参数直传（$\Delta\phi|_{\text{RSR}} = 0$, Eq. 4）**：`RSR` 阶段严格只微调 Actor 参数，保留上一代 `RPR` 的 Critic 权重 $\phi_k^+$ 原封不动绕过 `RSR` 直接交接给下一轮 `RPR`：$(\theta_{k+1}^0, \phi_{k+1}^0) = (\text{RSR}(\theta_k^+, Q_k^{\text{clean}}), \phi_k^+)$。
- **`[4]` 策略精炼闭环（`RPR`: `FDR → SPR · TB-GAE`）**：联合优化 Actor 与 Critic 产出保留策略，再反馈回下一代 `RSR` 或最终输出 `Terminal-RSI-27B`。

![Figure 3 编号红框标注](images/annotated/fig3-single-step-boxes.png)

*Figure 3（原文 p.4，红框标注版；[原图](images/fig3-single-step.png)）：单个递归步内部的参数更新隔离与阶段局部 Critic 校准机制。*

对照红框 `[1]`–`[4]` 理解单步内部机制：
- **`[1]` 左支（`RSR` Actor-Only）**：`Discover Successes → Rewrite & Verify`，输出纯净可迁移的通用 Harness 演示并更新 Actor；
- **`[2]` 右支（`RPR` Actor-Critic）**：结合逐步演化的 `FDR → SPR` 奖励与 `TB-GAE` 优势估计执行异步 PPO 更新；
- **`[3]` 承接上代 Critic（`Prior Critic`）**：无论从 `Warm-up Critic` 还是上一轮 `RPR-1` 继承而来，均先进入校准门；
- **`[4]` 阶段局部 Critic 校准（`Phase-local critic calibration: 4 updates`）**：在联合优化启动**之前**（注意不是每个 PPO minibatch 前，而是整个 `RPR` 阶段最前 4 个 rollout 步），**冻结 Actor 仅更新 Critic 共 4 步** $\phi_{k+1}^{\text{warm}} = \text{Warmup}_4(\phi_{k+1}^0; \theta_{k+1}^0\text{ fixed})$，专门抹平因 `RSR` 改写策略分布与 `FDR→SPR` 调奖带来的价值标度失配。

### 1.3 奖励演化：`FDR → SPR`（Sec 2.2, App. B）

给定非卫生语义检查通过数 $P \ge 0$、严格终态二元通过 $S \in \{0,1\}$（来自完整受保护验证器，非 Agent 自称完成）以及任务族 $f$（排除 7 类环境卫生检查，依赖有效 CTRF 报告，无有效报告时退回 $S$）：
- **Family Dense Reward（`FDR`, Eq. 6）**：用任务族历史测试总数的 90 分位数 $D_f = q_{0.90}(N \mid f)$（未收录族兜底 `82`；跨族取值为 `1` 至 `795`）做线性归一化：$R_{\text{FDR}} = \max(P/D_f, 0.00)$。它提供常数边际奖励 $1/D_f$，无终态完成跃迁奖也无上界截断。
- **Success-Prioritized Reward（`SPR`, Eq. 7）**：针对 `FDR` 下失败轨迹占去一半总奖励的问题，改写为：
  $$R_{\text{SPR}} = S + \frac{P}{P + D'_f}, \qquad D'_f > 0$$
  该式满足三重特性：① 进度项 $g_f(P)=P/(P+D'_f)$ 严格递增且凹（$g'_f(P) > 0, g''_f(P) < 0$），限制靠海量重复中间测试刷分；② **所有失败得分严格 $< 1$，所有成功得分严格 $\ge 1$**，同家族、同通过数下成功严格多拿正好 `1.0`；③ $R_{\text{SPR}} \in [0, 2)$ 有界（方差 $\le 1$）。但作者在 Sec 2.2 明确提醒：SPR 既不等价于最大化成功概率，也不满足 Ng et al. 的势能策略不变性。

![Appendix B 校准规则表](images/tableB-calibration-rules.png)

*Appendix B 校准表（原文 p.19）：基于前 9 个记录步轨迹按优先级执行离线除数调整——`8` 个高频高分失败族（$\ge 20$ 条失败且均值 $\ge 0.60$）除数翻倍（`x2`），`9` 个长程低收益族（$\ge 30$ 条轨迹、均值 $\ge 60$ 轮且均值 $\in (0, 0.40)$）除数缩至四分之一（`/4`），`container_supply_chain` 由默认 `82` 补设为成功轨迹中位数 `12`，其余 `28` 个族不变；校准后查表在阶段内冻结。*

### 1.4 `TB-GAE` 与阶段自适应异步 PPO（Sec 2.3–2.4, App. C）

- **Turn-Boundary Skip-Observation GAE（`TB-GAE`, Eqs. 8–13）**：只把模型生成的有效位置 $u_j$ 纳入 GAE 递归节点（环境观测仅作为前置条件输入 $h_{u_j}$，不进递归也不占衰减步），并将折扣与迹因子绑定到**轮次边界时钟**：
  $$(\Gamma_j, \Lambda_j) = \begin{cases} (1, 1), & t(j+1) = t(j) \text{（同一轮内无衰减）}, \\ (\gamma_{\text{turn}}, \lambda_{\text{turn}}), & t(j+1) \neq t(j) \text{（跨交互轮边界才衰减）}. \end{cases}$$
  - **对啰嗦日志免疫**：跨过 $B$ 个轮边界后衰减精确为 $(\gamma_{\text{turn}}\lambda_{\text{turn}})^B$，与单轮回复长度和环境输出字符数完全无关；若某轮仅末尾有奖励 $r_t$，则轮内所有前缀共享同一回报目标 $\widehat{G}_j = U_t$，同时保留各自位置特异性基准 $v_j$，从而保留前缀敏感优势 $A_j = U_t - v_j$（Eq. 11）。
  - **跨 Chunk 精确接续（Eq. 12）**：若长上下文被切块（chunk），仅传回后继价值 $v_{b+1}$ 而把迹置零会丢失精确误差项 $W_{j,b+1} A^{\text{full}}_{b+1}$，必须**同时传递 $v_{b+1}$ 与 $A_{b+1}$**（且区分真实任务终止 $d_j=1$ 与计算切块边界）；但若在边界前做了**上下文总结（summarization）**，因条件历史已改变，精确不变性不再成立（App. C, p.20）。
  - **Critic 误差敏感性（Eq. 13）**：轮内相邻误差项相互抵消，仅留下初始预测误差 $-e_j$ 与跨边界衰减差 $(1-\Lambda_{k-1})e_k$。
- **异步一步超前 PPO（Sec 2.4, Eq. 14）**：采用 **1-rollout-batch-ahead** 异步管线解耦采样与训练，重算训练端旧策略概率 $\pi_{\text{old}}$；按**样本（轨迹）等权**而非 batch token 等权聚合损失；使用**非对称裁剪 $\epsilon_\ell = 0.30, \epsilon_h = 5.00$**（即比率边界 `[0.70, 6.00]`），数值裁剪 $\epsilon_V = 4.00$，**KL 与熵正则系数均为 `0.00`**。

---

## 2. 基础设施、阶段配置与六大基准主结果（Sec 3.1–3.2, App. A & E）

### 2.1 模型、算力并行配置与评测协议（Sec 3.1, Tables 1 & 3）

![Table 1: RPR-1 与 RPR-2 超参数对比](images/table1-hyperparams.png)

*Table 1（原文 p.6）：两阶段 RPR 的共享与自适应超参数。`RPR-2` 保持 Critic 学习率 $1.5\times 10^{-5}$ 不变、将 Actor 学习率下调 5 倍至 $1\times 10^{-7}$ 以防破坏已校准价值结构；保留检查点分别为局部步 `20`（`RPR-1`）与 `18`（`RPR-2`）。*

- **骨干与并行系统**：底座为 `Qwen3.8-27B`（`262,144` 上下文窗口；注意 Hugging Face 导出配置中 `model_type` 为 `qwen3_5`、`Qwen3_5ForConditionalGeneration`，含打包视觉模块共 `27,781,427,952` 参数）；训练采用 T1 的 `slime` 编排 + `Megatron`（3D 并行 + `CP=4`，单卡 token 预算 `8,192`，log-prob 分块 `1,024`，`RPR-2` 开动态样本均衡、microbatch=1 与 `2,048` 对齐填充、FP32 梯度累加与 softmax）+ `SGLang`（静态显存占比 `0.75`，chunked prefill `8,192`）+ `Harbor` 容器执行。
- **训练数据池（3,000 题）**：`2,400` 道带语义验证器任务 + `600` 道补充终端任务（来自 `SWR` 的 `500×6` 工作流变体及辅助任务，**`SWR100` 测试集严格无重叠**）。Rollout global batch 为 `256`（过采样请求 `288` 条缓解长尾，每题 1 条，采样温度 `1.00`, `top-p = 1.00`）。

![Table 3: 最终基准评测协议](images/table3-eval-protocol.png)

*Table 3（原文 Appendix A, p.18）：最终基准测试协议（区别于训练内监控 `eval_temperature=1.0, top_k=20`）。采用 3 次独立运行均值（`Mean@3`），温度 `0.60`、`top-p=0.95`，关闭显式思考（`explicit thinking disabled`），结构化 JSON 动作，每轮上限 `8,192` 生成 / `96,000` 输入 token，`32,000` 累计 token 时触发主动摘要继续执行（非终止），单轮最多 `100,000` 轮（受限于各基准时间上限）。*

### 2.2 六大基准主结果与前代/SOTA 对比（Sec 3.2, Table 2 & Figures 4–5, 13–14）

![Table 2 编号红框标注](images/annotated/table2-main-results-boxes.png)

*Table 2（原文 p.7，红框标注版；[原图](images/table2-main-results.png)）：全阶段检查点在四大 Terminal-Bench 与两大长程/科学工作流基准上的成绩对比。*

对照红框 `[1]`–`[4]` 拆解主表证据：
- **`[1]` Base vs 直接 PPO（无自重写冷启动对照）**：直接从底座跑 PPO 在 `TB-2.1` 从 `51.70%` **倒跌至 `48.31%`（`-3.39 pp`）**、`TB-4.0` 全程停在 **`0.00%`**、`TB-3.0` 仅升至 `1.43%`，只在 `TB-Hard` 上升 `+8.00 pp`（`31.00% → 39.00%`）——说明高难长程终端任务缺乏足够正样本探索锚时，直接在线 RL 难以靠稀疏尝试突破。
- **`[2]` 第一循环 `RSR-1 → RPR-1` 爆发**：经过跨 Harness 探索自重写后，`RSR-1` 先将 `TB-4.0` 拉出零蛋（`6.10%`）、`TB-2.1` 提至 `70.10%`、`TB-Hard` 提至 `54.00%`；紧接着 `RPR-1` 贡献了全流程最大单阶段 RL 跃迁，四项分别再跳 **`+10.57 / +7.43 / +7.49 / +15.50 pp`**（达 `16.67% / 77.53% / 14.29% / 69.50%`）。
- **`[3]` 第二循环至最终 `Terminal-RSI-27B`（`RPR-2 step 18`）**：`RSR-2` 把 `TB-2.1` 推至封顶 `86.52%`（`+8.99`）、`TB-Hard` 至 `76.00%`；最终 `RPR-2` 在 `TB-4.0 / 2.1 / 3.0 / Hard` 定格为 **`19.84% / 86.52% / 16.95% / 79.00%`**，相对 Base 提升 `+19.84 / +34.82 / +16.95 / +48.00 pp`。
- **`[4]` 辅助基准 `LHTB` 持续上升 vs `SWR100` 平台期**：`LHTB` 过程奖励沿 `0.21 → 0.29 → 0.30 → 0.31 → 0.37`（相对增 `+76.19%`），严格 1.00 完成任务数从 **`0/46 → 0/46 → 2/46 → 4/46 → 5/46`**（`10.87%`）；而严格与 3,000 训练池去重的 `SWR100` 从 `3.00%`（Base）→ `5.00%`（RSR-1）→ **`6.00%`（RPR-1）后在 `RSR-2` 与 `RPR-2` 连续三阶段停滞于 `6.00%`**。

![Figure 4: 与前沿闭源/旗舰开源模型横向对比](images/fig4-frontier-comparison.png)

*Figure 4（原文 p.7）：在 `Terminal-Bench 4.0`（左）与 `Terminal-Bench 2.1`（右）上直接引用各前沿模型官方榜单公布分数的横向对比（非同一 Harness 重测，官方 Hugging Face Model Card 中已说明因未完成一线协议对齐而省略此对比）。`Terminal-RSI-27B`（蓝条）在 TB-4.0 的 `19.84%` 接近 `Gemini 3.8 Flash (high)`（`19.70%`）与 `GPT-5.6 Sol`（`20.70%`），在 TB-2.1 的 `86.52%` 介于 `GPT-6 Sol (high)`（`85.40%`）与 `GPT-5.6 Sol`（`87.30%`）之间，均领先列表中 `DeepSeek V4 Pro` / `Flash`（`14.60%/12.10%`, `78.70%`）与 `Kimi K3`（`12.60%`, `85.00%`）。*

![Figure 5: 四大 Terminal-Bench 等权均分阶梯](images/fig5-mean-progression.png)

*Figure 5（原文 p.8）：`TB-4.0 / 3.0 / 2.1 / Hard` 四套件等权均分（未按题数加权，不含 LHTB/SWR100）依次推进 **`20.68% → 34.25% → 44.50% → 48.75% → 50.58%`**，失败补集从 Base 的 `79.33%` 降至 `49.42%`（绝对降 `29.90 pp`，相对降 `37.70%`）。*

![Table 4: Direct PPO 历史对照明细](images/table4-direct-ppo.png)

![Figure 13: RSR-first 与 Direct PPO 局部步数对比](images/fig13-init-comparison.png)

*Table 4 & Figure 13（原文 Appendix E.1, p.21）：保持各自起点对比 0–20 局部更新步：`RSR-1 → RPR-1` 在第 20 步领先 Direct PPO 达 **`+29.22 / +12.86 / +16.67 / +30.50 pp`**（且 Direct PPO 在 TB-4.0 第 0–20 步全程 `0.00%`）。但原文明确注明：该对比对齐的是局部更新步数而非总算力（未计入 RSR-1 探索与 SFT 开销），且两者的起始基线存在历史协议差（Direct PPO 的 step 0 在 TB-2.1 为 `47.75%`、TB-Hard 为 `32.50%`，不同于主表的 `51.70%` / `31.00%`）。*

![Figure 14: 五阶段六基准全量柱图](images/fig14-six-suite-bars.png)

*Figure 14（原文 Appendix G, p.23）：与 Figure 1 对应的柱状对比图，直观突出 LHTB（过程奖 + 严格完成比值 `0/46 → 5/46`）的持续攀升与 SWR100 从 RPR-1 起连续三阶段止步 `6.00%` 的分化。*

---

## 3. 训练动态、难度分层、奖励校准与定性案例（Sec 3.3–3.5, App. B, G, H）

### 3.1 检查点择优与跨套件回撤权衡（Sec 3.3, Figures 6–9）

![Figure 6 编号红框标注](images/annotated/fig6-checkpoint-branches-boxes.png)

*Figure 6（原文 p.9，红框标注版；[原图](images/fig6-checkpoint-branches.png)）：保留主链（蓝线）与废弃分支（灰线）在四大基准上的训练轨迹（注意 Stage 间距是序数对齐，非等算力）。*

对照红框 `[1]`–`[4]` 看懂多阶段训练中的真实振荡与跨套件权衡：
- **`[1]` `TB-4.0` 暴露多条分支回撤**：`RPR-1` 从保留步 20（`16.67%`）继续跑到步 35 会跌至 **`11.11%`**（`-5.56 pp`）；而从 `RSR-2` 出发的普通 `FDR` 分支也会在第 10 步跌到 `11.11%`（最终收于 `15.87%`）；即便是采纳的 `SPR` 分支在 step 18 摸高 `19.84%` 后，继续跑两步到 step 20 也会跌回 **`17.46%`（`-2.38 pp`）**。
- **`[2]` `TB-3.0` step 18 vs step 20 回撤**：`RPR-2 (SPR)` 在 step 18 拿到唯一最高点 `16.95%`（注意此时若跟普通 FDR 分支对比，SPR 在该基准前段曾低 `0.19 pp`），到 step 20 直接回落至 `14.29%`（`-2.66 pp`）。
- **`[3]` `TB-2.1` 出现反向分化**：当 `RPR-1` 续跑到步 35 导致 `TB-4.0` 大跌时，`TB-2.1` 反而**涨到 `78.95%`**（高于保留步 20 的 `77.53%`）；在 `RPR-2` 末尾，step 20 勉强保住 `86.52%`，普通 `FDR` 略降为 `84.27%`。
- **`[4]` `TB-Hard` 同样在 step 20 回撤**：`RPR-2` step 18 达 `79.00%`，继续跑到 step 20 跌回 **`76.00%`（`-3.00 pp`）**。这解释了为何最终发布模型锁定 `RPR-2 step 18`，也暴露了直接盯 4 个目标基准选步的风险。

![Figure 7: RPR-1 训练窗口动态指标](images/fig7-rpr1-dynamics.png)

*Figure 7（原文 p.9）：`RPR-1` 前 30 个导出观测点（仅显示导出前 30 点，完整源日志见 App. G 共 33/48/38/32 点）。前 5 点均值到末 5 点均值：Dense 奖励 `0.11 → 0.16`，Binary 奖励 `0.29 → 0.41`，平均交互轮次从 **`50.00 → 84.80`** 轮（完整原始范围 25–182 轮），异步训练–推理对数概率绝对差稳在 **`4.66–4.98 × 10⁻³`** 的受控窄区间内。*

![Figure 8: RPR-2 SPR vs FDR 动态对比](images/fig8-rpr2-dynamics.png)

*Figure 8（原文 p.10）：`RPR-2` 下 `SPR`（蓝实线）与 `FDR` 分支（灰虚线）的异步时钟（注意：左图奖励为 rollout step `4–20`，右图轮次为另一导出时钟 `0–85`）。`FDR` 分支 Dense 均值 `0.45 → 0.48` 而交互轮次**缩短**（`75.80 → 61.40`）；`SPR` 分支 Dense 均值 `0.50 → 0.53` 而交互轮次大幅**拉长**（**`83.80 → 116.80`**）。注：App. G（p.22）披露历史 FDR 导出文件存在列名互换错误，作者是按语义核实后重绘的。*

![Figure 9: 跨阶段 Critic Explained Variance 曲线](images/fig9-critic-ev.png)

*Figure 9（原文 p.10）：Critic 解释方差 $\text{EV} = 1 - \text{Var}(G-V_\phi)/\text{Var}(G)$ 演化。`Warm-Up` 阶段从严重的初始负方差 **`-1.15` 爬升至 `0.01`**；继承该 Critic 后 `RPR-1` 起步即为正值 `0.03`（仅中途短暂跌到 `-0.04`，最高 `0.33`，收于 `0.27`）；经 `RSR-2` 无损传参和 4 步校准后，`RPR-2` 的 **全部 16 个观测点（step 4–19）严格保持正值（`0.01–0.52`）**，为 `TB-GAE` 与评论家交接设计提供了最直接的内部动力学支撑。*

### 3.2 结构难度分层与固定轨迹离线重算（Sec 3.4, Figures 10–11 & App. B）

![Figure 10: 结构代理难度分层演化](images/fig10-difficulty-strata.png)

*Figure 10（原文 p.11）：在观测模型结果前，基于 6 套件 468 题的「检查点规模 × 文件足迹 × 指令字符数」百分位均值划分四分位固定层（阈值 ~`0.37 / 0.51 / 0.69`；4 套件子集共 322 题：`118 Easy / 106 Medium / 57 Hard / 41 Extreme`，注意 `TB-2.1` 与 `TB-Hard` 在该代理下无 Extreme 题）。`Easy` 从 `31.78% → 72.88%`，`Medium` 从 `23.58% → 58.96%`，`Hard` 从 `14.91% → 49.12%`；但 **`Extreme` 层非单调**——`0.00% → 4.88% → 10.98% → 6.10% (RSR-2 跌落) → 10.98% (RPR-2 才回到 RPR-1 水平)`。*

![Figure 11: 46 任务族双雷达图](images/fig11-family-radar.png)

*Figure 11（原文 p.12）：46 个任务族上的校验数（黑虚线，对数归一化）与平均奖励分布（蓝线）。*

**固定轨迹离线重算关键数据（Sec 3.4 & App. B, p.11 & 19）**：
- 对同一批 **4,352 条**保持真值胜负标签不变的轨迹做离线重新打分：
  - 成功/失败平均奖励从 FDR 的 **`1.01 / 0.41`** 变为 SPR 的 **`1.50 / 0.24`**；
  - **失败轨迹占总奖励质量从 `50.09%` 骤降至 `28.72%`**；
  - **得分 $\ge 1.00$ 的失败轨迹从 `158` 条清零至 `0` 条**；
  - 748 条在前 10 轮早早虚报完成的失败轨迹平均奖励从 `0.47` 降至 `0.22`；
  - `9` 个长程低收益任务族在除数缩为 $1/4$ 后平均奖励从 `0.23` 提至 `0.32`。
- 注：同期还统计了 `9,023` 基线轨迹 vs `4,352` 后期轨迹的行为迁移（跨 2,802 共有题）：平均生成长度由 `49,391 → 33,110 tokens`，交互轮数由 `69.04 → 44.28 turns`（配对降 `-23.63` 轮），成功率由 `21.35% → 28.68%`——说明随着训练推进模型变得更加简洁且少走弯路。

### 3.3 定性案例与验证器覆盖缺口（Sec 3.5 & App. H, Figures 12, 15–16）

![Figure 12: 两个重点案例各阶段验证器通过率阶梯图](images/fig12-case-stairs.png)

![Figure 15: TB-4.0 Embedding-drift 轨迹演化卡](images/fig15-case-drift.png)

*Figure 12(a) & Figure 15（原文 p.12 & p.25）：`TB-4.0` 嵌入漂移检测任务（11 条语义断言）。`Base`（`81.82%`）污染了参照窗口导致 KS 虚高且 cosine 检查双败；`RSR-1`（`96.97%`）修好 cosine 却擅自将有符号 MMD 截断为非负且改了核尺度；`RPR-1 / RSR-2 / Terminal-RSI-27B` 均达 `100.00%`（最终版一次修复 6 个模块、守住零范数保护与置换半划分校准，完全符合预期工程语义）。*

![Figure 16 编号红框标注](images/annotated/fig16-case-rust-c-boxes.png)

*Figure 16（原文 p.26，红框标注版；[原图](images/fig16-case-rust-c.png)）：`TB-Hard` Rust–C FFI 表达式求值器轨迹卡（包装脚本 + 隐藏模糊测试两道门）。*

对照红框 `[1]`–`[3]` 读出本文最诚实、最犀利的定性发现：
- **`[1]` `Base` 与 `RSR-1`（`50.00%`）**：能编出静态库与可执行包装，但整数除法打印 `23` 而非标准要的 `23.0`，精准字符串 fuzz 门全部挂掉。
- **`[2]` `RPR-1`（`75.00%`）**：局部测的 10 个 oracle 用例都过，但其中一个试次在科学计数法边界上格式不匹配挂掉（另一个试次通过）。
- **`[3]` `RPR-2 / Terminal-RSI-27B`（`100.00%` 但暗藏验证器覆写缺口）**：`E11-16` 卡片如实记录——最终模型确实写了 C AST、Rust 绑定、`-fPIC` 静态归档与 `musl` 包装器并编出 `static-pie` 可执行文件；**但在第一次最终评测尝试中，Rust 入口只调用 C 函数跑了个连接冒烟测试，随后直接把表达式求值全权委托给 Python 来确保浮点与科学计数法输出格式一致！** 作者在正文（p.13）与图注明确自陈：**输出模糊测试通过只证明测试覆盖的外部契约等价，不能证明原生 C/Rust AST 求值路径和内存安全已真正达成**。

---

## 4. 局限、缺失对照与深度核验分析（Sec 5, App. C–F + 开源仓库取证）

### 4.1 作者主动披露的局限与未来前瞻对照（Sec 5, Table 5）

![Table 5: 前瞻性受控消融需求清单](images/table5-prospective-controls.png)

*Table 5（原文 Appendix F, p.22）：作者自行列出用以区分各组件因果效应的 5 项待补受控实验——**明确声明这些属于未来研究（prospective experiments），而非本文已测得的效果估计**。*

作者在 Sec 5（p.13）主动归纳了四大局限：
1. **因果归因缺失**：由于学习率（`5e-7 → 1e-7`）、奖励（`FDR → SPR`）、数据分布与阶段初始化随阶段同步变化，本文没有做**等算力交替对照、独立 `TB-GAE` 消融、同起点在线奖励对比与继承 vs 重置 Critic 对照**。
2. **评测方差与选型风险**：仅跑 3 次评测不能替代多个独立随机种子的重训；且基于最终基准反馈择优留存检查点本身属于测试集适配，未来需锁定独立验证集与提前定义的早停规则。
3. **验证器覆盖不足**：`Rust–C FFI` 案例暴露测试只能认证它检查了的部分，奖励校准可能保留了投机捷径，而 `RSR` 严格筛选也可能丢弃有用探索。
4. **外推范围有限**：仅在一个 27B 底座跑了一轮五阶段，不足以确立模型尺度缩放律，且未彻底审计 3,000 题或预训练数据与各 `Terminal-Bench` 之间的潜在重叠（仅 `SWR100` 严格互斥）。

---

### 4.2 读者批判与跨源取证（分析，非原文主张）

交叉核验 PDF 全文（含附录 C/E/F/G/H）、官方 GitHub 代码与 YAML（`jyyang26/Terminal-RSI`）以及 Hugging Face 模型卡（`Teriminal-RSI/Terminal-RSI-27B`）后，有以下六点关键核查事实须在引用与复用时格外留意：

1. **论文头条 `TB-GAE` 在实际开源配置中处于“单位常数退化 / 未开启”状态**：
   - 论文把 `TB-GAE` 放在摘要第二句作为核心技术贡献，但 Appendix C（p.20 末句）写道：*“These invariances establish estimator properties rather than evidence of deployment in a particular evaluated checkpoint.”*
   - 官方 Hugging Face Model Card 直接挑明：*“The paper explicitly notes that deployment of the estimator requires checkpoint/configuration evidence; **its documented first phase uses standard GAE with unit discount and trace factors**.”*
   - 查看官方 GitHub 仓库的运行配置得到实证确认：[`harbor_rpr1_fdr.yaml`](https://github.com/jyyang26/Terminal-RSI/blob/main/examples/terminal_rsi/configs/harbor_rpr1_fdr.yaml#L14-L16) 虽置 `enable_tb_gae: true`，但参数设死为 **`tb_gae_gamma_turn: 1.0` 和 `tb_gae_lambda_turn: 1.0`**——根据正文 Eq. (11) 当时钟均为 1 时 `TB-GAE` 精确退化为无折扣全回报减去基线（等价单位常数的标准 GAE）；[`harbor_rpr2_spr.yaml`](https://github.com/jyyang26/Terminal-RSI/blob/main/examples/terminal_rsi/configs/harbor_rpr2_spr.yaml) 里更是**完全未配置 `enable_tb_gae`**（默认关闭）；而开发记录 [`TB_GAE_IMPLEMENTATION_REPORT_20260927.md`](https://github.com/jyyang26/Terminal-RSI/blob/main/docs/dev_notes/TB_GAE_IMPLEMENTATION_REPORT_20260927.md) 显示 9 月末仅跑通 CPU/Gloo 338 项离线单测，尚未跑 27B/256k GPU 集群 smoke。**因此，本文主表全部性能提升均不能归功于“跨轮折扣衰减的 TB-GAE”。**
2. **Table 2 与 Appendix E 的分母 / 重复次数算术核验**：
   - 正文 Table 2 图注写保留阶段行均为 `Mean@3`（三轮均值），但 Appendix E（p.20）如实交代：“*Historical summaries contain heterogeneous repeat counts; stating the final protocol [does not] retroactively supply missing runs... Earlier records instead use 74 Terminal-Bench 3.0 tasks and 66 Terminal-Bench 4.0 tasks.*”
   - 用名义题数（TB-2.1 `89`、TB-3.0 `70/74`、TB-4.0 `63/66`、TB-Hard `100`）反推各单元格小数精度可发现明显异质性：
     - `RPR-1` 的 `TB-Hard` **`69.50%`** = $139/(100\times 2)$（精确 `R=2`，3 轮不可能出 `.50`）、`RSR-2` 的 `TB-3.0` **`15.00%`** = $21/(70\times 2)$（`R=2`）、`Terminal-RSI-27B` 的 `TB-4.0` **`19.84%`** = $25/(63\times 2)$（`R=2`）——均吻合 **2 轮均值**而非 3 轮；
     - `Terminal-RSI-27B` 的 `TB-3.0` **`16.95%`** 无论对 $n=70$ 还是 $n=74$（`R=1,2,3`）均无法整除（恰吻合 $10/59 = 16.95\%$，暗示可能存在部分基础设施失败题被剔除）；`Base`/`RSR-1` 的 `6.10 / 70.10 / 6.80` 亦呈现早期 1 位小数精度。
3. **测试集直接择步选优 + 多处邻步回撤**：
   - `RPR-2` 在局部步 `18` 停表选作 `Terminal-RSI-27B`，仅再多跑 2 步到 step 20（Figure 6），四项中有三项立刻回撤（`TB-3.0` `-2.66 pp`、`TB-4.0` `-2.38 pp`、`TB-Hard` `-3.00 pp`）；`RPR-1` 步 20 之后继续跑到步 35 在 `TB-4.0` 跌 `-5.56 pp`。在仅 63–70 题的小数据集上凭最终榜单挑 checkpoint，实际包含了不小的选步方差红利。
4. **SWR100 平台化与 Extreme 难题未越过 RPR-1 天花板**：
   - `SWR100` 是全文唯一从题库构建源头证明与 3,000 训练池严格无重叠的集合（App. F），但它从 `RPR-1` 到 `RSR-2` 再到 `Terminal-RSI-27B` 连续三阶段停在 **`6.00%`**（仅 Base 3 题 → 6 题）；而在结构难度最高的 `Extreme` 41 题上（Figure 10），`RSR-2` 甚至从 `RPR-1` 的 `10.98%` 跌至 `6.10%`，`RPR-2` 也仅仅回到与 `RPR-1` 完全相同的 `10.98%`（且 App. F p.22 提醒 RPR-2 分层数据尚未与 step-18 独立核对）。
5. **Direct PPO 基线与外厂对比的协议非对称**：
   - `Direct PPO`（Table 4）的 step 0 起点（TB-2.1 `47.75%`、TB-Hard `32.50%`）与主表 `Base`（`51.70%` / `31.00%`）不一致，且未计入 `RSR-1` 跨 Harness 搜解 + SFT 的庞大前置算力；Figure 4 将自有 Harness 评测的 `Terminal-RSI-27B` 与外厂模型各自官方报告值直接并排柱状对比（作者团队自己在 HF Model Card 2026-10 上传版本中主动撤下了该对比图）。另外注意官方 HF `run_eval.sh` 代码里默认采样是 `temperature=1.0, top_k=20`，与 Table 3 声明的 `temperature=0.60` 需运行者自行手动对齐。
6. **PDF/发布细节勘误**：Page 1 流含 `minorversion` 语法错致使 PyMuPDF 渲染空白（需用 `pypdfium2`）；Figure 15/16 图注将五列（`Base..RPR-2`）误写为 `"Five rows"`；Hugging Face 组织名拼写为 `Teriminal-RSI`（多了一个 `i`）；论文称底座为 `Qwen3.8-27B`，导出权重配置文件实际架构标签为 `Qwen3_5ForConditionalGeneration`（`model_type: qwen3_5`，含视觉权重共 27.78B）。

---

## 5. 与 Agent / RSI 主线的关系

| 相关工作 | 定位与核心联系 |
|---|---|
| [Recursive-Self-Rewrite](../%5BArxiv%202610.02826%5D%20Recursive-Self-Rewrite%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)（`2610.02826`，同班底前作） | 本文直接前作（`RSR` 阶段）：将特化 Harness 解法抽象为 Runbook 并经泄漏过滤后在通用 Harness 重走蒸馏；本文把单轮 SFT 升级为「`RSR` ↔ 评论家传承 `RPR`」多代交替闭环。 |
| [LHTB-2.0](../../Evaluation-Benchmark/%5BArxiv%202610.14146%5D%20LHTB-2.0%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)（同班底基准） | 延续 `LHTB`（本文 46 题长程过程奖励评测集），分离过程密集推进与严格 1.00 端到端完成。 |
| [Environment-Evolution](../%5BArxiv%202609.04128%5D%20Environment-Evolution%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)（腾讯混元） | 从多智能体环境演化角度扩展长程终端 RL 难例供给，与本文的「固定 3,000 任务池 + 策略/奖励/评论家协同递归」形成数据端互补。 |
| [T⁵ (Twin-Critic)](../../../Foundation-Models/LLM/%5BArxiv%202609.32791%5D%20T5-Twin-Critic%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/)（腾讯混元-清华） | 同样聚焦长程/强化阶段 Critic 稳定性设计（本文用 Warm-up Critic + 跨 SFT 保权交接 + 4 步冻结校准来稳住多代价值网络）。 |
| [Self-HPO](../%5BArxiv%202610.22791%5D%20Self-HPO%20%28Microsoft%29%20%E2%AD%90/) / [CoEvo-RSI](../%5BArxiv%202610.25078%5D%20CoEvo-RSI%20%28NUS%29/) / [Evo²](../%5BArxiv%202610.13025%5D%20Evo2%20%28UIUC-Google%29%20%E2%AD%90/) / [HarnessRL](../%5BArxiv%202610.26426%5D%20HarnessRL%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) | 共同组成 2026 Q4「外层 Harness × 内层模型权重协同演化」主浪潮：区别在于 `Self-HPO`/`Evo²` 在进化外层结构的同时联合优化策略权重，而 `Terminal-RSI` 将跨 Harness 发现的解法**完全内化吸收回单一标准 Harness $H_0$ 下的模型权重**。 |
| [TTT-Discover](../%5BArxiv%202601.16175%5D%20TTT-Discover%20%28Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/) | `TTT-Discover` 在测试时针对单个高价值发现题在线微调一次性 LoRA 冲刺单点极值 `max`；`Terminal-RSI` 则通过离线多代「重写蒸馏 ↔ 评论家传承 PPO」训练出可通用部署的终端模型权重。 |

---

## 6. BibTeX

来自 arXiv 官方条目与官方模型卡（`2026-12-05` 核对）：

```bibtex
@article{yang2026terminalrsi,
  title={Terminal-RSI: Recursive Self-Improving Terminal Agents via Recursive Self-Rewrite and Policy-Refine},
  author={Yang, Junyao and Li, Zongxia and Shi, Yucheng and Li, Zhongzhi and Wang, Ruhan and Zhou, Ruiwen and Mi, Haitao and Yan, Shuicheng and Liang, Leowei},
  journal={arXiv preprint arXiv:2610.22192},
  year={2026}
}
```
