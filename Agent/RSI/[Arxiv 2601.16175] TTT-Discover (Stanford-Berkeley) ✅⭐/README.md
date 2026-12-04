# TTT-Discover: Learning to Discover at Test Time

| 元信息 | |
|---|---|
| **标题** | Learning to Discover at Test Time |
| **作者** | Mert Yuksekgonul*（1）, Daniel Koceja*（1）, Xinhao Li*（4）, Federico Bianchi*（5）, Jed McCaleb（3）, Xiaolong Wang（4）, Jan Kautz（2）, Yejin Choi（2）, James Zou†（1,5）, Carlos Guestrin†（1）, Yu Sun*（1,2）（`*` Core contributors；`†` Joint advising；通讯作者 `merty@stanford.edu`, `yusun@cs.stanford.edu`） |
| **机构** | （1）Stanford University、（2）NVIDIA、（3）Astera Institute、（4）UC San Diego、（5）Together AI |
| **发表** | arXiv 预印本（v1 `2026-01-22`，v2 `2026-02-05`，`cs.LG`，72 页；未见期刊或会议发表信息） |
| **arXiv** | [arXiv:2601.16175](https://arxiv.org/abs/2601.16175) |
| **代码 / 主页** | [test-time-training/discover](https://github.com/test-time-training/discover) · [项目主页](https://test-time-training.github.io/discover) |
| **类型** | 方法与多领域实证论文（面向单个科学发现问题的测试时强化学习：`J_β` 熵加权效用目标 + 自适应 `β(s)` + `PUCT` 最高值优先状态复用 + `LoRA` 在线更新） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整精读 + 全图表高分辨率裁剪与红框视觉核验（2026-12-03 通读 `2601.16175v2` 全部 72 页，涵盖正文 Sec 1–6、References，以及 Appendix A 算法细节、Appendix B–E 各领域评测配置与发现代码、Appendix F 全部原始 Prompt；目录保持卡片形态，未拆 `sections/`）。

---

## 一句话总结

**TTT-Discover** 将科学发现重新框定为**“针对单个测试问题、只追求最高分 `max` 而非均值 `mean` 或跨题泛化”的测试时强化学习（Test-Time RL）**：它在测试阶段用 `LoRA (rank=32)` 直接在目标问题的可验证连续奖励环境中在线更新开源推理模型（主实验为 `gpt-oss-120b`，数学对比亦用 `Qwen3-8B`），并以**按每状态 KL 预算 $\gamma = \ln 2$ 自适应定温的熵效用目标 $J_\beta(\theta)$**（指数倾斜放大高回报样本梯度）配合 **以子代最大值 $Q(s)$ 为优先级的 `PUCT` 状态复用缓冲**（延长单步动作的有效搜索地平线并跨谱系反传访问次数防塌缩），在单题约 `50` 步 × `512` rollouts（Tinker 估算约 `$500`/题）的预算下，全面刷新或追平了**Erdős 最小重叠上界（`0.380876`）**、**第一自相关不等式上界（`1.50287` / `1.50286`）**、**GPUMode TriMul 四款 GPU 核延迟（A100 `2198.2 µs` 超最强人类 `>2×`、H100 `1161.2 µs`）**、**AtCoder `ahc039`（`567,062`）与 `ahc058`（`848,414,228`）**以及 **OpenProblems 单细胞去噪（PBMC `0.71`、Tabula `0.73`）**；但第二自相关不等式（`0.9591 < 0.9610`）与 AMD MI300X MLA-Decode（`1669.1 µs` 未显著超越人类第一 `1653.8 µs`）未刷新纪录，且附录 Prompt 显示部分任务预先注入了前人 SOTA 思路与领域强启发式。

---

## 核心贡献

1. **确立“单题最大值发现（Single-Problem `max`-Discovery）”的 Test-Time RL 范式（Sec 1–3.1，Algorithm 1）**：明确区分传统 RL（目标为可重复部署策略的期望回报）与科学发现（无独立部署阶段、策略权重仅是产出单个破纪录状态 $s_{i^*}$ 的一次性载体），指出直接套用标准 `mean`-reward RL + 无复用起跑（Naive RL）会同时受困于平均梯度钝化、单次生成地平线过短与过早收敛。
2. **提出自适应熵效用目标 $J_\beta(\theta)$ 与 `max`-`PUCT` 复用规则（Sec 3.2，Appendix A）**：通过倾斜分布 $q_{\beta(s)}(\cdot \mid s)$ 的相对熵预算 $\mathrm{KL}(q_{\beta(s)} \| \pi_\theta) = \ln 2$ 逐起始状态二分求解自适应温度 $\beta(s)$，避免固定 $\beta$ 在早期震荡与后期优势消失；同时改造 AlphaZero PUCT，将节点价值 $Q(s)$ 改为**子代最大可达奖励 $m(s)$**、先验 $P(s)$ 改为按奖励排名的线性分布，并将访问次数 $n(s)$ 回传至全祖先链、同 batch 屏蔽整条谱系以强制保持候选多样性。
3. **仅靠开源权重跨四大科学/工程领域实测并经一线专家与官方榜单背书（Sec 4–4.5，Tables 1–10）**：完全使用开源模型 `gpt-oss-120b`（及 `Qwen3-8B`）复现全套公开代码，在数学、GPU 内核、AtCoder 启发式算法与单细胞 RNA-seq 去噪共 **10 余项具体问题上全部汇报真实结果（含未破纪录项）**，并给出数学、GPUMode 与单细胞领域独立专家的逐字评审以及 H100 TriMul 的系统消融实验。

---

## 对我们的用处

- **“只求单题一次突破”的优化场景必须把目标从 `mean` 换成带 KL 控温的 `entropic / max` 加权**：做内核调优、组合数学构造或特定难题代码搜索时，标准 PPO/GRPO/均值优势会把大量梯度浪费在“把 30% 差解拉到 60%”上，而真正破 SOTA 的往往是 1% 的高风险探索。Appendix A.1 给出的**按每个起始状态求解 $\mathrm{KL}(q_\beta \| u) = \ln 2$** 的无尺度偏移不变公式，可直接移植进任何连续奖励 GRPO/RL 循环中，免去跨任务调 $\beta$ 的痛点。
- **状态复用 + 谱系屏蔽（Lineage Blocking）是解决长程代码搜索“上下文有限但需要多代演进”的低成本替代方案**：相比 [AlphaEvolve](../%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) 与 [ShinkaEvolve](../%5BICLR%202026%5D%20ShinkaEvolve%20%28Sakana%20AI%29%20%E2%9C%85%E2%AD%90/) 依赖复杂启发式变异、交叉和多岛迁移，TTT-Discover 只保留最近似树搜索的 Top-1000 状态缓冲 + `PUCT(max)` + 同 batch 屏蔽同一祖先/后代谱系，就让单步生成等效获得了多步演进地平线，极适合作为轻量自进化基线。
- **审视自进化/Test-Time RL 论文时必查“Prompt 先验注入”与“硬件/评估器代理偏差”**：本文附录 F（p.51–72）完整公开了所有 Prompt，是极佳的对照教材——在比对任何演化或 TTT 系统时，必须核对 Prompt 中是否已写入前人算法提示、目标分数或验证器已知瓶颈，以及奖励测量环境与最终打分环境是否一致（如 H200 训、MI300X 测导致依赖 `torch.compile`）。

---

## 1. 动机、问题定义与 Test-Time RL 核心机制（Sec 1–3 & App. A）

### 1.1 总览与分布演化直觉（Figure 1）

![Figure 1 编号红框标注](images/annotated/fig1-overview-boxes.png)

*Figure 1（原文 p.1，红框标注版；[原图](images/fig1-overview.png)）：TTT-Discover 在四大领域的代表成绩与 GPUMode TriMul（H100）测试时策略分布演化。*

对照红框 `[1]`–`[4]` 拆解总览图的核心含义：
- **`[1]` 四大领域顶栏成绩对比**：仅用开源 `gpt-oss-120b`，TTT-Discover 在数学 Erdős 最小重叠（`0.380876` 优于 AlphaEvolve `0.380924` 与最佳人类 `0.380927`）、GPUMode TriMul（A100 `2198 µs` vs 人类最优 `4531 µs`、H100 `1161 µs` vs `1371 µs`）、AtCoder `ahc039`（`567,062` 优于 ShinkaEvolve `558,026` 与人类第一 `566,997`）及单细胞去噪（PBMC 综合分 `0.71` vs 人类基线 `0.64`）上均超越既有最佳结果。
- **`[2]` 初始策略与等预算 `Best-of-25600` 的分布塌缩**：步数 `0` 的冻结策略 $\pi_{\theta_0}$ 与同总采样预算 `25,600` 次的 `Best-of-N` 分布高度重合，几乎全部概率质量都堆在低回报高延迟区，最高只采样到 `5352 µs`。
- **`[3]` 随 Test-Time RL 推进，策略概率质量右移并发生结构性技能跃迁**：经过 9 步更新（$\pi_{\theta_9}$）模型学会混合精度计算，到第 24 步（$\pi_{\theta_{24}}$）开始把核心算子融合进同一 Triton kernel，分布整体持续向高回报区迁移。
- **`[4]` 第 49 步尾部实现更深算子融合，一举突破人类榜首**：最终 $\pi_{\theta_{49}}$ 生成的尾部高分样本将 H100 延迟压至 **`1161 µs`**，跨过人类第一 `1371 µs` 的门槛。

### 1.2 Discovery 问题形式化与三大类测试时方法对比（Sec 2–3.1，Table 1 & Algorithm 1）

![Table 1 编号红框标注](images/annotated/table1-problems-boxes.png)

*Table 1（原文 p.3，红框标注版；[原图](images/table1-problems.png)）：本文涵盖的六类科学与工程问题及其诱导的单步 MDP 环境定义（无效解奖励为 `0`）。*

对照红框 `[1]`–`[4]` 理解环境建模与搜索范式演化：
- **`[1]` & `[4]` 状态空间覆盖数学构造与直接源码两大类**：数学类（Erdős、AC1、AC2）的状态 $s$ 是离散阶梯函数数值证书；工程/生物类（GPU 内核、AtCoder C++ 算法、单细胞去噪脚本）的状态 $s$ 直接就是可执行源代码。所有任务的动作 $a$ 均为“思考 token + 代码”。
- **`[2]` 状态转移分两类**：数学任务需先解析代码并在沙盒执行生成数值证书，$s' = \text{Python}(\text{Parse}(a))$；代码工程任务直接解析出代码即构成新状态，$s' = \text{Parse}(a)$。尽管形式上是单步 MDP，但**状态复用（`reuse`）等效把历史轨迹接续成多步优化地平线**。
- **`[3]` 连续可验证奖励 $R(s)$**：所有任务均依赖确定性外部验证器提供连续奖励（上界题取 `1/Upper bound`，运行时间取 `1/Runtime`，下界/竞赛分取原值，去噪取 `1/MSE` 并带硬约束检查），未通过合法性检查或超时直接记 `0`。

![Algorithm 1: TTT-Discover pseudocode](images/alg1-ttt-discover.png)

*Algorithm 1（原文 p.5）：TTT-Discover 通用框架。与固定参数的演化搜索（如 AlphaEvolve，仅靠 `reuse(H_i)` 改写 prompt 上下文 `c_i` 而不更新 $\theta$）以及“标准均值 RL（`Naive RL`: $\text{train}$ 用 $\nabla_\theta \mathbb{E}[R]$ 且 $\text{reuse}=\delta_{\langle\text{empty}\rangle}$）”不同，TTT-Discover 同时在每一步通过 `reuse(H_i)` 选起点并借助 `train` 在线更新 $\theta_i \to \theta_{i+1}$。*

#### 为什么 TTT-Discover 既不同于标准 RL，也不同于长上下文 Fast-Weight TTT？

1. **vs 标准强化学习（Standard Mean-Reward RL / Naive RL）**：标准 RL 训练出的策略要在未知分布上反复部署，因此最大化**期望回报 $\mathbb{E}[R]$** 并要求策略在各种状态保持稳健；而科学发现**没有独立部署阶段**——即便策略在 99% 的尝试里输出平庸甚至 0 分，只要有 1 次产出突破 $r_{\text{sota}}$ 的解 $s_{i^*}$ 即告成功。Naive RL 用期望目标优化会把概率挤压到“稳妥但平庸”的局部极值，且每次从 `<empty>` 起跑严重截断可探索的程序复杂度（Sec 3.1, p.5）。
2. **vs Next-Token Prediction Fast-Weight TTT（如 `LaCT` / `TTT-E2E` / `In-Place TTT`）**：以 [TTT-Done-Right (LaCT)](../../Memory/%5BArxiv%202505.23884%5D%20TTT-Done-Right%20%28MIT%29%20%E2%9C%85%E2%AD%90/)、[E2E-TTT-LongContext (TTT-E2E)](../../Memory/%5BArxiv%202512.23675%5D%20E2E-TTT-LongContext%20%28NVIDIA-Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/) 和 [In-Place TTT](../../Memory/%5BICLR%202026%5D%20In-Place%20TTT%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) 为代表的序列建模 TTT，在推理时以**自监督（重构 / Next-Token Prediction）损失**更新内嵌 fast weights（或最后若干层 MLP），通常还需要在预训练/后训练阶段通过双层优化（meta-learning）学出可快速适应的初始权重；而 **TTT-Discover 完全不修改模型结构也不做元训练**，直接对现成开源推理模型（如 `gpt-oss-120b`）挂载 `LoRA (rank=32)`，以**外部验证器的连续 RL 奖励**作为在线学习信号，将问题专属经验同时沉淀进 LoRA 权重和外部 PUCT 状态档案中。

### 1.3 两大核心组件：自适应熵效用目标 $J_\beta(\theta)$ 与 `max`-`PUCT`（Sec 3.2 & App. A）

#### （1）自适应熵加权效用目标（Entropic Objective with Adaptive $\beta(s)$）

为迫使策略偏向高回报尾部行为，定义依赖状态温度 $\beta(s)$ 的对数指数效用目标（Sec 3.2, p.5–6）：

$$J_\beta(\theta) = \mathbb{E}_{s \sim \text{reuse}(\mathcal{H})}\!\left[\log \mathbb{E}_{a \sim \pi_\theta(\cdot \mid s)} \!\left[e^{\beta(s) R(s,a)}\right]\right]$$

其策略梯度等价于用指数倾斜分布 $q_{\beta(s)}(a \mid s) = \frac{\pi_\theta(a \mid s)e^{\beta(s)R(s,a)}}{\mathbb{E}_{\pi_\theta}[e^{\beta(s)R(s,a)}]}$ 的密度比 $w_{\beta(s)}(a)$ 对轨迹加权，并叠加以初始策略 $\pi_{\theta_0}$ 为锚点的 KL 惩罚构造优势函数（Eq. on p.6）：

$$\nabla_\theta J_\beta(\theta) = \mathbb{E}_{s \sim \text{reuse}(\mathcal{H}),\, a \sim \pi_\theta(\cdot \mid s)}\!\left[w_{\beta(s)}(a)\nabla_\theta \log \pi_\theta(a \mid s)\right], \qquad A(a; s) = w_{\beta(s)}(a) - 1 - \lambda \log \frac{\pi_\theta(a \mid s)}{\pi_{\theta_0}(a \mid s)}$$

其中减 `1` 来自 $\mathbb{E}_{\pi_\theta}[w_{\beta(s)}] = 1$ 的自然基线。由于常数 $\beta$（如同期工作 [29] 建议 $\beta=2$）在训练早期容易因极端离群奖励炸掉梯度、后期又因小幅增益拉不开权重而令优势消失（App. A.1, p.26），作者借鉴 Relative Entropy Policy Search（REPS [51]）提出**按起始状态 $s$ 约束 KL 预算的自适应 $\beta(s)$**：
- 给定同一起始状态 $s$ 采出的 $N$ 条轨迹奖励 $\{r_n\}_{n=1}^N$，令经验分布为均匀分布 $u(n)=1/N$，诱导权重为 $q_\beta(n) = e^{\beta r_n} / \sum_{m=1}^N e^{\beta r_m}$；
- 用二分搜索求解 $\beta \ge 0$，使 $\mathrm{KL}(q_\beta \| u) = \sum_{n=1}^N q_\beta(n)\log\big(N q_\beta(n)\big) = \gamma$（全实验固定 $\gamma = \ln 2$）；
- 求出 $\hat{\beta}(s)$ 后，计算留一法（LOO）稳定化优势：以 $r_{\max} = \max_n r_n$ 做数值减法，$\hat{Z}_{-n} = \frac{1}{N-1}\sum_{m\neq n} \exp(\hat{\beta}(s)(r_m - r_{\max}))$（注：原文 p.26 公式下标印刷为 $m,n$，由系数 $\frac{1}{N-1}$ 与符号 $\hat{Z}_{-n}$ 可确认为 $m\neq n$ 的留一法归一化项），最终 $A_n = \frac{\exp(\hat{\beta}(s)(r_n - r_{\max}))}{\hat{Z}_{-n} + \varepsilon} - 1$。
- **关键性质**（App. A.1）：（i）对奖励的正仿射变换 $r' = wr + b\,(w>0)$ 完全不变；（ii）后期高价值状态附近各轨迹提升普遍微小，约束自动允许**更大 $\beta(s)$** 放大微弱差值，而早期偶发大跃迁时自动限制 $\beta(s)$ 防止少数离群样本主导更新。

#### （2）`max`-`PUCT` 状态复用缓冲区（App. A.2, p.27）

档案 $\mathcal{H}_t$ 对每个候选起始状态 $s$ 打分并选出待扩展状态：

$$\mathrm{score}(s) = Q(s) + c \cdot \mathrm{scale} \cdot P(s) \cdot \frac{\sqrt{1 + T}}{1 + n(s)}$$

其中 $c = 1.0$、$\mathrm{scale} = R_{\max} - R_{\min}$ 为档案全局奖励极差、$T$ 为累计已扩展父节点数、先验 $P(s) = \frac{|\mathcal{H}_t| - \mathrm{rank}(s)}{\sum_{s' \in \mathcal{H}_t}(|\mathcal{H}_t| - \mathrm{rank}(s'))}$ 按降序奖励排名分配线性权重。**与 AlphaZero 经典 PUCT 相比有四项关键改造**（App. A.2, p.27）：
1. **$Q(s)$ 跟踪子代最大奖励而非均值**：未展开过时 $Q(s)=R(s)$；展开过则 $Q(s)=m(s)=\max_{s'\in\text{Child}(s)} R(s')$（仅更新直接父节点），体现“只看某条线能摸多高、不看平均多稳”的乐观发现偏好；
2. **$P(s)$ 用档案奖励排名先验替代学习到的动作策略先验**；
3. **访问计数沿全祖先链回传**：扩展父节点 $p$ 时，对 $p$ 及所有祖先 $a \in \{p\}\cup\mathrm{Anc}(p)$ 统一执行 $n(a)\leftarrow n(a)+1$，从而自动降低已被充分深挖的整条分支的探索加分；
4. **同 batch 屏蔽完整谱系（Lineage Blocking）**：不同于 AlphaZero 的临时虚拟损失（virtual loss），同一训练步构造 8 组起点时，一旦选定某个状态就将它的全部祖先与后代从当轮候选中屏蔽，强迫多起点多样性。每轮扩展仅把 Top-2 子代插入档案，全局按 $R$ 截断保留 Top-1000 状态（始终保留初始种子状态）。

### 1.4 统一工程实现与算力预算（Sec 3.3, Table 9）

![Table 9: Fixed hyperparameters](images/table9-hyperparams.png)

*Table 9（原文 Appendix A，p.25）：跨所有应用固定不变的超参数配置（除极少数长度/学习率微调外全任务复用）。*

核心工程细节（Sec 3.3, p.6 & App. A, D, E）：
- **基座与基础设施**：主实验采用 `gpt-oss-120b`（`reasoning_effort = high`）运行于 Thinking Machines Lab 的 `Tinker` API；挂载 `LoRA (rank = 32)`，用 Adam（$\text{lr}=4\times 10^{-5}$，仅 `ahc058` 微调为 $2\times 10^{-5}$）共跑 **`50` 个训练步**，每步采样 **`512` 条 rollouts（8 个起始状态 × 每组 64 条）**，总采样固定 **`25,600` 次**。
- **纯 On-policy 与 Mismatch 修正**：每步在整批 512 条轨迹上只做 **1 次梯度更新**（无多轮 off-policy step），但针对 RL 推理引擎（sampler）与训练器（learner）的数值/日志概率失配应用重要性采样比修正（[82]）。KL 系数 $\lambda$ 在算法竞赛中取 `0.01`，其余绝大多数任务取 `0.1`。
- **Token 上限与 Teacher Forcing**：`gpt-oss-120b` 在 Tinker 上最大上下文 `32,768` tokens；为给最终代码留足输出空间，将 `prompt + thinking` 截断在 `26,000` tokens（`ahc039` 因种子代码长降至 `22,000`，`ahc058` 降至 `25,000`，Denoising 设 `max_tokens = 20,000`），触顶时强行拼接 `"... okay, I am out of thinking tokens. I need to send my final message now."` 迫使模型交卷。
- **成本估算**：按均值 `3,000` prompt tokens + `16,000` 采样 tokens 计，单题完整 50 步在 Tinker 上的费用约 **`$500`**。

---

## 2. 四大科学/工程应用全量结果拆解（Sec 4.1–4.4）

> **统一基线口径（Sec 4, p.6–7）**：作者在每项任务上均对比了（1）人类最佳/榜单前五、（2）已有最佳 AI 方法（AlphaEvolve [50]、AlphaEvolve V2 [14]、ShinkaEvolve [37]、ThetaEvolve [78]、ALE-Agent [27]）、（3）**同模型同采样预算的 `Best-of-25600`**、以及（4）在相同模型和 `32K` 上下文窗口下运行的开源演化基线 **`OpenEvolve` [61]**（注意作者坦诚 `OpenEvolve` 因 prompt 不断膨胀在 `32K` 限制下出现大量生成截断，但为忠实于原实现未改动其 prompt）。

### 2.1 数学开放构造问题（Sec 4.1，Tables 2–3，Figures 2–3，App. B）

所有数学问题均**从随机采样合法构造起步（非从前人 SOTA 种子微调）**，单次程序评估限时 `10 分钟 / 1100 秒`（2 CPU + 1 GB 内存）。

![Table 2 编号红框标注](images/annotated/table2-math-boxes.png)

*Table 2（原文 p.8，红框标注版；[原图](images/table2-math.png)）：组合数论与分析不等式三项经典数学构造基准结果。*

对照红框 `[1]`–`[4]` 拆解核心数据：
- **`[1]` 前人强基线（AlphaEvolve 系列，Gemini-2.0 Pro+Flash 混编）**：`AlphaEvolve` 将 Erdős 最小重叠从人类最佳 `0.380927` 推进到 `0.380924`，`AlphaEvolve V2` 将第一自相关不等式（AC1）推至 `1.50317`、将第二自相关不等式（AC2）推至 `0.9610`（50,000 段阶梯函数）。
- **`[2]` 同期 8B Test-Time RL 基线（ThetaEvolve [78]）**：基于更强的推理蒸馏版 `R1-Qwen3-8B` 且用 `65 步 × 512` 预算，从零起步仅拿到 AC1 `1.50681`、AC2 `0.9468`；要靠直接初始化自 AlphaEvolve V2 的 SOTA 解（`1.50317`）才能把 AC1 微调到 `1.50314`。
- **`[3]` 同模型同预算冻结搜索（`gpt-oss-120b`, 25,600 采样）**：`OpenEvolve` 全面落后（Erdős `0.380965`, AC1 `1.50719`, AC2 `0.9449`）；有意思的是，纯粹 i.i.d. 采样的 `Best-of-25600` 在 Erdős 上竟也跑出 `0.380906`（优于 AlphaEvolve 的 `0.380924`），侧面说明 `gpt-oss-120b` 在某些组合优化脚本上本身极强，但在 AC1 上依然停留在 `1.51004`（差于人类最佳 `1.50973`）。
- **`[4]` TTT-Discover 表现（`Qwen3-8B` 与 `gpt-oss-120b`）**：
  - 同量级公平对比：`TTT-Discover` 用原版较弱的 `Qwen/Qwen3-8B` 和更少的 `50` 步预算，从零起步拿到 AC1 **`1.50525`**（不仅击败 `ThetaEvolve` 从零起步的 `1.50681`，也击败了基于 Gemini-2.0 的 `AlphaEvolve` `1.50530`）与 AC2 **`0.9472`**（击败 `ThetaEvolve` `0.9468`）。
  - 主模型 `gpt-oss-120b`：将 **Erdős 最小重叠上界压低至 `0.380876`**（相对 AlphaEvolve 的降幅是 AlphaEvolve 相对人类降幅的 **`16×`**），将 **AC1 上界刷新至 `1.50287`**（正文 p.9 与 Fig 3 图例展示截断/舍入值 `1.50286`）；但在 **AC2 上拿到 `0.9591`（p.9 写作 `0.959`），未能打破 AlphaEvolve V2 的 `0.9610` 纪录**。

![Figure 2: Erdős step functions](images/fig2-erdos-step.png)

*Figure 2（原文 p.8）：Erdős 最小重叠问题所得密度阶梯函数对比。人类最佳（Haugland 2016）为 51 段对称构造（$c \le 0.380927$），AlphaEvolve 为 95 段对称构造（$c \le 0.380924$），而 TTT-Discover 发现的优化代码（FFT 加速梯度下降 + 随机爬山 + 模拟退火，投影保持 $f\in[0,1], \int f=1$）收敛出一个 **600 段非对称构造**（$c \le 0.380876$），打破了前人默认对称性的隐含假设。*

![Figure 3: AC1 step functions and autoconvolutions](images/fig3-ac1-step.png)

*Figure 3（原文 p.10）：第一自相关不等式（AC1）最优阶梯函数及其自卷积对比。TTT-Discover 完全从随机初始化出发，前段靠 softmax 参数化 + Adam 将上界从 ~`1.510` 降至 `1.504`，后期自发演进出**“只把接近紧约束（top-$K$ 最大卷积位置）送入线性规划 / 梯度计算”**的启发式，最终产出 **30,000 段构造**（$C_1 \le 1.50286$，表 2 记 `1.50287`），大幅细化并超越了 AlphaEvolve 与 ThetaEvolve 的 1,319 段构造。*

![Table 3: Circle packing](images/table3-circle-packing.png)

*Table 3（原文 p.10）：单位正方形内圆堆叠（Circle Packing，$n=26, 32$）。用 `Qwen3-8B` 即追平了 `AlphaEvolve V2` 与 `ThetaEvolve` 的已知最优解（`2.635983` 和 `2.939572`），且发现的算法（Appendix B.1 列出完整代码）仅用简单的交错/六边形网格几何初始化配合 `SLSQP` 精修，明显比 `ShinkaEvolve` 的模拟退火初始化 + 5 个闭源大模型集成方案更简洁。*

- **数学领域专家评审（Sec 4.1.4，p.10–11）**：罗马第一大学 Prof. Davide Torlo 确认，Erdős 与 AC1 均为经典的离散 minmax 优化构造问题，分段常数函数给出的上界可直接通过离散网格点求值与范数校验严格验证无误。

---

### 2.2 GPU 内核工程（Sec 4.2，Tables 4–5 & 10，App. C）

在 GPUMode 两项历史竞赛中，分别在真实 GPU 云平台（Modal）评测 Triton 内核，奖励为测试形状几何平均延迟的倒数（正确性校验不通过或超时记 `0`）。

![Table 4 编号红框标注](images/annotated/table4-trimul-boxes.png)

*Table 4（原文 p.12，红框标注版；[原图](images/table4-trimul.png)）：GPUMode TriMul 竞赛在四款 GPU 上的核执行延迟（$\mu s$，越低越好）。*

对照红框 `[1]`–`[4]` 拆解 TriMul 关键发现：
- **`[1]` & `[2]` 人类榜首 vs 同预算冻结采样**：A100/H100/B200/MI300X 人类第一分别为 `4531.5 / 1371.1 / 1038.9 / 2515.8 µs`；同预算 `Best-of-25600` 在所有硬件上甚至全部慢于人类第五名（`9219.7 / 5390.3 / 3254.9 / 4902.0 µs`），证明仅靠随机采样 `gpt-oss-120b` 远不足以突破手工极致优化。
- **`[3]` 仅以 H100 计时为训练奖励，在官方榜单（A100/H100）及 B200 全线大幅破纪录**：训练期间**只用 H100 测速**，提交 GPUMode 官方榜单实测取得 **H100 `1161.2 µs`（快于人类第一 `15.3%`）**、**A100 `2198.2 µs`（快于人类第一 `4531.5 µs` 超过 `2×`！）**；在未参与训练的 B200 上经 GPUMode 团队核验的本地复现环境 10 次测试均值为 **`914.2 [907.3, 921.1] µs`**（优于人类第一 `1038.9`）。
- **`[4]` 零样本泛化至 AMD MI300X**：同一策略产生的核在 AMD MI300X 上达 **`1555.7 [1550.8, 1560.6] µs`**，快于 MI300X 人类第一 `2515.8 µs` 达 `38%`。Appendix C.2 给出的最优 H100 核完整代码（p.33–39）揭示其核心原理：**识别出内存 I/O 为主要瓶颈后，将输入 LayerNorm（FP16 输出/FP32 归约）、输入投影+门控+mask、以及输出 LayerNorm+门控+最终线性投影（人类第一未把输出投影融合进去）分别融合成 3 个 Triton kernel，而将 $O(N^3)$ 批量矩阵乘转为 FP16 交由 cuBLAS/rocBLAS 调用 TensorCore/MatrixCore**。

- **GPUMode 主办方专家评审（Sec 4.2.1，p.13）**：GPUMode 主办方 Matej Sirovatka、Alex Zhang、Mark Saroufim 给出逐字背书，肯定该方案准确抓住了 memory-bound 瓶颈并通过比人类更彻底的复杂算子融合大幅胜出；同时也敏锐指出**将激活存为 `fp16` 虽完全符合赛事容差规则，但在完整训练/推理全工作负载中可能引入数值稳定性隐患**。

![Table 5: AMD MI300X MLA Decode](images/table5-mla-decode.png)

*Table 5（原文 p.12）：DeepSeek MLA Decode 在 AMD MI300X 三个独立实例上的 10 次测试均值与 95% 置信区间（注：因云平台缺乏大规模 MI300X，**训练奖励在 NVIDIA H200 上测得**，仅选核时用单块 MI300X）。*

![Table 10: TTT MLA-Decode Triton-filtered](images/table10-mla-triton.png)

*Table 10（原文 Appendix C.3，p.39）：在 MLA-Decode 中显式过滤掉纯 `torch.compile()` 解、仅保留使用 Triton 内核的结果。*

- **坦诚报告的局限/未破纪录项（Table 5 & Table 10）**：跨硬件代理训练后，TTT-Discover 虽把 `Best-of-25600` 的 `~2286 µs` 压低至 `1669.1 / 1706.1 / 1671.3 µs`（接近人类第 1–2 名 `1653.8 / 1688.6 / 1668.7 µs`），但**在三个 MI300X 实例上均未以统计显著性战胜人类第一**，且发现最优解主要依赖调参式调用 `torch.compile()`；若强行筛选出纯 Triton kernel（Table 10），延迟退回 `1740.6 / 1754.4 / 1707.1 µs`（约第 3–4 名水平），且 AMD Developer Cloud 不同物理实例间本身存在明显性能方差。

---

### 2.3 算法工程：AtCoder 启发式竞赛（Sec 4.3，Table 6，App. D）

![Table 6: AtCoder Heuristic Competitions](images/table6-atcoder.png)

*Table 6（原文 p.14）：两场 AtCoder 启发式竞赛（`ahc039` 几何围网、`ahc058` 苹果增量生产调度）官方隐藏测试集最终提交分（C++23 GCC 15.2.0，2s / 1024MB 限制；训练阶段仅使用 150 组本地公开随机种子 `0–149`）。*

- **`ahc039`（从 ALE-Agent 第 5 名程序出发，对齐 ShinkaEvolve 起点）**：TTT-Discover 用开源 `gpt-oss-120b` 拿下 **`567,062`**，微弱反超人类第一（`566,997`），而使用 Gemini-2.5 Pro / gpt-5 / Claude Sonnet 4 等闭源集成模型的 `ShinkaEvolve` 停在 `558,026`（第 2 名水平），`Best-of-25600` 仅 `554,171`。
- **`ahc058`（从零开始，对齐 ALE-Agent 起点）**：TTT-Discover 拿下 **`848,414,228`**，同样略超此前由 Sakana AI 凭借 `Gemini-3 Pro Preview high + gpt-5.2-high` 首次拿下人类榜首的 `ALE-Agent`（`848,373,282`）与人类第一（`847,674,723`），并远超 `Best-of-25600`（`772,429,752`）。

---

### 2.4 单细胞 RNA-seq 去噪（Sec 4.4，Table 7，App. E）

![Table 7: Single cell denoising](images/table7-denoising.png)

*Table 7（原文 p.15）：OpenProblems 单细胞去噪基准。训练期**仅在 `Pancreas` 数据集上运行**（硬约束 `poisson_norm >= 0.97`，奖励仅用 MSE 倒数，限时 `400s`/3GB），随后直接在未见的 **`PBMC`** 与 **`Tabula Muris Senis Lung`** 上测试。*

- **定量结果**：从经典算法 `MAGIC` 代码起步，`TTT-Discover` 在未见测试集上把 `PBMC` 综合分从 `MAGIC (A, R)` 的 `0.64` 提升至 **`0.71`**（MSE `0.19 → 0.15`，Poisson 维持 `0.05`），把 `Tabula` 从 `0.64` 提升至 **`0.73`**（MSE `0.18 → 0.14`，Poisson 维持 `0.03`），均小幅领先同模型的 `OpenEvolve`（`0.70 / 0.71`，注：Appendix E 披露 `OpenEvolve` 跑到第 `17,000` 样本后数据库被超时程序塞满，故取截断前最优）并大幅领先 `Best-of-25600`（`0.62 / 0.65`）。
- **算法解剖与专家提醒（Sec 4.4.1 & App. E）**：Appendix E 给出的 721 行完整代码（p.40–50）显示，发现的算法在 MAGIC 扩散骨架上叠加了多方差稳定变换（`anscombe`/`ft`/`sqrt`）的按基因 dropout 权重自适应集成、低秩 `TruncatedSVD` 精修、残差扩散平滑、小值置零阈值（`zero_threshold=0.20`）与 log 空间二次抛光（`final_smooth_weight=0.40`）。正文专设免责声明（p.15），且 MIT Prof. Eric Sun 评审明确警告：**在基准统计指标（MSE / Poisson）上的刷分提升并不自动等价于下游生物学新发现能力的增强，仍需针对具体生物学任务做进一步验证**。

---

## 3. 核心机制消融实验（Sec 4.5，Table 8 & Figure 4）

![Table 8 编号红框标注](images/annotated/table8-ablations-boxes.png)

*Table 8（原文 p.16，红框标注版；[原图](images/table8-ablations.png)）：GPUMode TriMul（H100，使用论文统一本地计时器而非官方榜，故完整版为 `1203.10 µs`）上的 `train` 与 `reuse` 双轴消融。*

![Figure 4: Reward distributions for ablations](images/fig4-reward-dist.png)

*Figure 4（原文 p.17）：等采样预算（50 步 × 512 rollouts，注：图注原文把 `25600` 误印成 `256000`）下各消融变体随步数推进的最大/均值/当步最大奖励曲线。*

对照 Table 8 红框 `[1]`–`[4]` 与 Figure 4 拆解各组件的真实贡献：
- **`[1]` 完整 `TTT-Discover`（`adaptive entropic + PUCT`）**：`1203.10 µs`，全组唯一跑赢人类第一（`1371.1 µs`），且在 Figure 4 中第 40 步后持续突破前人 SOTA 虚线并在第 50 步维持上升趋势。
- **`[2]` 消融 `train`（固定 `PUCT` 复用）**：
  - 换成固定温度 `constant β = 2`：退化到 `1483.83 µs`（Figure 4 蓝黄线对比显示其前 20 步几乎跟完整版一样快，但**第 25 步后完全停滞**，印证了“后期改进变小导致固定 $\beta$ 优势消失”的机制解释）；
  - 换成普通均值 RL（`expected reward`, 无 entropic）：大幅恶化至 `1985.67 µs`；
  - 彻底关掉权重更新（`No TTT`, 仅 `PUCT` 复用）：`2060.70 µs`，均值与最大值曲线早早横盘——证明**光靠状态复用而不训练权重，在复杂融合优化上会触及天花板**。
- **`[3]` 消融 `reuse`（固定 `adaptive entropic` 训练）**：
  - 换成 $\epsilon$-greedy（$\epsilon=0.1$）：TriMul 上拿到 `1328.89 µs`（仍优于人类第一，靠第 15–20 步偶发找到一个好核后猛冲），但作者指出在需更强探索的数学等任务上贪心复用极易卡死；
  - 去掉状态复用（`no reuse`, 每次从空起点起跑）：直接崩到 **`5274.03 µs`**，证明**即使打开了 Test-Time RL，若每步只能单轮从头生成，50 步内根本无法演化出多层融合的高复杂代码**。
- **`[4]` `Naive Test-time RL`（均值 RL + 无复用）与 `Best-of-N`**：两者几乎原地踏步（`5328.73 µs` vs `5352.36 µs`），直观证明**必须“自适应熵目标 + PUCT 多步状态复用”两者同时存在，Test-Time RL 才能在发现任务上产生质变**。

---

## 4. 局限、风险与阅读分析

### 4.1 作者写明的局限与边界（Sec 4–6, App. C & E）

1. **强依赖密集可验证的连续奖励（Sec 6, p.19）**：当前方法只能用于有连续平滑奖励与可靠自动验证器的领域，稀疏/二值奖励或不可自动验证的问题留作未来工作。
2. **部分任务未超越人类或前人 SOTA**：第二自相关不等式（`0.9591` vs AlphaEvolve V2 `0.9610`）、Circle Packing（仅追平 `2.635983` / `2.939572`）、以及 AMD MI300X MLA-Decode（`1669.1 µs` 未显著战胜人类第一 `1653.8 µs`，且纯 Triton 版退化到 `1740.6 µs`）均被作者完整汇报。
3. **跨硬件代理评测与环境方差（Sec 4.2 & Table 5）**：MI300X 训练期无大规模可用算力，只能用 H200 作为代理奖励导致模型偏好调参式 `torch.compile()` 而非细粒度 Triton 优化；AMD Developer Cloud 三台同型号机器本身存在明显实测波动。
4. **领域外推与数值稳定性风险（Sec 4.2.1 & 4.4.1）**：GPUMode 专家提醒 `fp16` 激活存储可能影响完整工作负载的数值稳定性；单细胞专家与免责声明指出 OpenProblems 代理指标（MSE + Poisson）不代表真正生物学发现。

### 4.2 读的时候要留意的地方（阅读分析，不是原文说法）

1. **Appendix F 原始 Prompt 揭示的“强领域先验注入”**（证据：p.51–72）：
   对比正文“不需要人工介入优化过程”的陈述与 Appendix F 贴出的真实 Prompt，可以发现多项任务在 Prompt 里预先给出了极强的专家提示或前人解法线索：
   - **AC1（p.51）与 AC2（p.53）**：Prompt 直接以 LaTeX 块写明了前人 SOTA（即 AlphaEvolve V2 / Matolcsi-Vinuesa）的核心算法流程（如 AC1 直接写“solving a linear program ... active set of binding inequalities where $(f*g_0)(x)\le M$ is tight”，并给定参考目标 `1.5030`；AC2 直接写“coarse-to-fine ... projected gradient ascent ... explore-refine-upscale”并给目标 `0.97`）。这虽然以“可用作灵感、不强制使用”的形式对全部方法公平开放，但也意味着**发现算法的核心数学思想并非完全从真空中自发摸索得出，TTT-Discover 真正自主完成的是把这套线性规划/局部优化思路工程化成只锁 top-$K$ 紧约束的高效 30,000 段启发式求解器**。
   - **Denoising（p.71–72）**：Prompt 从 OpenProblems 补充材料提炼了四条近乎直指得分密码的提示——“reversed normalization order 可将 Poisson 从 `0.55` 拉到 `~0.98`”“square root 稳定 Poisson 方差”“Poisson 损失对小非零值敏感，把 `<1` 的值压向 0”，并且验证器把 `poisson_norm >= 0.97` 写死为硬门槛、只奖励 MSE。于是不难理解发现出来的 721 行代码精准集成了 `anscombe/ft/sqrt` 组合、`zero_threshold=0.20` 与 `mode="mse"` 的多重 log 空间平滑来贴边卡过 `0.98` Poisson 线——**这在很大程度上验证了“给定人类浓缩的优化菜单后，Test-Time RL 能做极高强度的复合工程调优”，但也提醒我们警惕针对代理指标的过拟合**。
2. **算力/成本与 `OpenEvolve` / `Best-of-N` 的真实非对称性**：
   - 虽然采样条数统一对齐到 `25,600` 次（`50 × 512`），但 `TTT-Discover` 在采样之外还额外付出了 **50 步 `gpt-oss-120b` LoRA rank-32 的在线梯度训练成本**（及维护执行 150 个 C++ 测试集或 1100s CPU 沙盒的巨量沙盒算力——单题按平均每条 16K 生成 tokens 估算仅 Tinker API 就约 `$500` 美元，尚未计入 Modal GPU/CPU 沙盒开销）；而 `Best-of-25600` 无训练开销，且作者明确说明 `OpenEvolve` 未能适配 `32K` 窗口限制而导致大量 rollout 截断，因此 Table 2 与 Table 7 中 `OpenEvolve` 的劣势混杂了“上下文截断 Bug”因素。
   - **未汇报多种子方差**：全篇主表与消融实验（包括 Table 8）看起来均为单次 50 步训练运行（仅 B200/MI300X 对**同一选出核**测 10 次计时求 CI，并非多次独立 Test-Time RL 运行求方差）。考虑到 Figure 4 中 $\epsilon$-greedy 靠早期的“lucky kernel”就能冲到 `1328.89 µs`，高方差探索算法在不同随机种子下的成功率分布仍有待验证。
3. **局部数值与印刷小瑕疵核实**：
   - 正文 p.9 与 Figure 3 图例写 AC1 为 `1.50286`（AlphaEvolve V2 `1.50316`、ThetaEvolve `1.50313`），而 Table 2 对应列写 `1.50287` / `1.50317` / `1.50314`（差 `1e-5`，推测系六位小数截断 vs 四舍五入或图表中所用中间/最终解的小数舍入差异）；
   - Figure 4 图注误写为 `N = 50 x 512 = 256000 rollouts`（实为 `25,600`）；
   - Appendix A.1（p.26）LOO 分母 $\hat{Z}_{-n}$ 的求和下标误印成 `m,n`（语义应为 `m != n`）。

---

## 5. 与 Agent 主线的关系

| 论文 | 与 TTT-Discover 的关系与定位对比 |
|---|---|
| [FunSearch](../%5BNature%202024%5D%20FunSearch%20%28DeepMind%29%20%E2%AD%90/) | 奠定“LLM + 自动验证器 + 岛屿演化在代码空间做科学发现”；TTT-Discover 将其外环的纯搜索替换成“PUCT 复用 + 在线 Test-Time RL 权重更新” |
| [AlphaEvolve](../%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) | 本文最核心的冻结权重演化对手与环境定义来源（Table 2 & 3 直接对标其 Erdős、AC1/AC2 与 Circle Packing 成绩）；TTT-Discover 用单个开源模型在线学权重，在 Erdős 与 AC1 上超越了依赖 Gemini-2.0 混编的 AlphaEvolve V1/V2 |
| [ShinkaEvolve](../%5BICLR%202026%5D%20ShinkaEvolve%20%28Sakana%20AI%29%20%E2%9C%85%E2%AD%90/) | 高样本效率开源演化代理（Bandit 选多模型 + 新颖度拒绝采样），在 Circle Packing（`n=26`）与 AtCoder `ahc039` 作为核心基线被直接对比并超越 |
| [Google-ERA](../%5BNature%202026%5D%20Google-ERA%20%28DeepMind-Harvard-MIT%29%20%E2%9C%85%E2%AD%90/)、[ArchAgent-v2](../%5BArxiv%202608.09874%5D%20ArchAgent-v2%20%28DeepMind-Berkeley%29%20%E2%9C%85%E2%AD%90/) | 同属 `Agent/RSI` 谱系中面向复杂发现/演化任务的前沿系统条目（参见对应目录卡片） |
| [Evo²](../%5BArxiv%202610.13025%5D%20Evo2%20%28UIUC-Google%29%20%E2%AD%90/)、[Self-HPO](../%5BArxiv%202610.22791%5D%20Self-HPO%20%28Microsoft%29%20%E2%AD%90/)、[HarnessRL](../%5BArxiv%202610.26426%5D%20HarnessRL%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) | 与本文共同构成“把权重 RL 更新引入自改进/演化闭环”的路线；不同之处在于 `Self-HPO`/`Evo²`/`HarnessRL` 在**多任务训练集**上协同演化外层 Harness 与策略权重以追求泛化，而 **TTT-Discover 针对单一测试题在线训一次性 LoRA 权重只为冲刺单点极值 `max`** |
| [SIM](../%5BArxiv%202611.18856%5D%20SIM%20%28Google%20Cloud-DeepMind%29%20%E2%9C%85%E2%AD%90/) | 互补视角：SIM 保持底层策略完全冻结、在跨任务/跨模型迁移时依靠外层结构化因果账本持续演化 Harness；TTT-Discover 不改外层 Harness，直接靠单题测试时梯度把问题特定模式压缩进策略权重与 PUCT 缓冲区 |
| [TTT-Done-Right (LaCT)](../../Memory/%5BArxiv%202505.23884%5D%20TTT-Done-Right%20%28MIT%29%20%E2%9C%85%E2%AD%90/)、[TTT-E2E](../../Memory/%5BArxiv%202512.23675%5D%20E2E-TTT-LongContext%20%28NVIDIA-Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/)、[In-Place TTT](../../Memory/%5BICLR%202026%5D%20In-Place%20TTT%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) | 同属 **Test-Time Training** 家族（`TTT-E2E` 与本文共享多位核心作者如 Yu Sun、Xinhao Li、Daniel Koceja 等）：前者在序列预测中用**自监督 NTP / KV 绑定损失**更新 fast weights 解决长上下文记忆，本文则在可验证科学问题上用**自适应熵效用 RL 目标**更新 LoRA 权重解决极值发现 |

---

## BibTeX

来自 arXiv 官方导出（`2026-12-03` 核对）：

```bibtex
@misc{yuksekgonul2026learningdiscovertesttime,
      title={Learning to Discover at Test Time}, 
      author={Mert Yuksekgonul and Daniel Koceja and Xinhao Li and Federico Bianchi and Jed McCaleb and Xiaolong Wang and Jan Kautz and Yejin Choi and James Zou and Carlos Guestrin and Yu Sun},
      year={2026},
      eprint={2601.16175},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2601.16175}, 
}
```
