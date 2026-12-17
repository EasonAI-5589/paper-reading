# Supercharging Visual Generation: Observations, Insights, and Recipes for Scaling Diffusion Reinforcement Learning

- **arXiv**: 2612.26994v1 (`cs.LG`, 26 pages)
- **作者 / 机构**: Zhenglin Wan<sup>1,2,\*</sup>, Jiayu Chen<sup>2,\*,†</sup>, Weijia Mao<sup>1,2</sup>, Pengfei Zhou<sup>1</sup>, Wangbo Zhao<sup>3</sup>, Fangyuan Kong<sup>2</sup>, Pengfei Wan<sup>2</sup>, Kun Gai<sup>2</sup>, Yang You<sup>1,†</sup> — <sup>1</sup>**National University of Singapore (NUS)** × <sup>2</sup>**Kling AI (快手)** × <sup>3</sup>**The Hong Kong University of Science and Technology (HKUST)**
- **发表 / 日期**: arXiv 预印本 · 2026-12-16
- **链接**: [arXiv](https://arxiv.org/abs/2612.26994) | [PDF](https://arxiv.org/pdf/2612.26994) | [Official Blog](https://vanzll.github.io/blog/diffusion-rl/) | [TSAIL Talk Slides](https://vanzll.github.io/assets/slides/tsail-diffusion-rl-en.pdf) | [Code (DiffusionART)](https://github.com/vanzll/DiffusionART)
- **Zotero 状态**: 本机暂未同步 Zotero（详见 [../../../zotero/README.md](../../../zotero/README.md)）
- **与主题的关系**: 在 `Foundation-Models/Video-Generation/` 中，本篇从**扩散/流匹配 RL 底层优化机理与大规模训练配方**角度，与聚焦理解栈与语义控制的 [Kling-Omni](../%5BArxiv%202512.16776%20TR%5D%20Kling-Omni%20%28%E5%BF%AB%E6%89%8B%29%20%E2%AD%90/)、少步自回归视频蒸馏 [Causal-rCM](../%5BArxiv%202606.25473%20TR%5D%20Causal-rCM%20%28NVIDIA-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) 及实时交互底座 [Wan-Streamer](../%5BArxiv%202606.25041%5D%20Wan-Streamer%20%28%E9%98%BF%E9%87%8C%29%20%E2%AD%90/) 互补；同时与物理世界模型 [Atlas](../../World-Model/%5BArxiv%202612.12474%20TR%5D%20Atlas%20%28World%20Labs%29%20%E2%9C%85/) / [Cosmos 3](../../World-Model/%5BArxiv%202606.02800%20TR%5D%20Cosmos-3%20%28NVIDIA%29%20%E2%AD%90/) 的蒸馏×后训练时序兼容问题、以及 [Infra/Training-RL-Infra](../../Infra/Training-RL-Infra/README.md) 的大规模异步/高并发 RL 训推底座形成直接衔接。

---

## 一句话总结

这篇技术报告用「**Signed MSE 输出力 $f_i$ → Jacobian 映射单样本响应率 $\kappa_F$ → 跨态聚合保留率 $\gamma$**」打通 Reverse RL、Forward RL 与 Mixed RL 的底层机制，定位出 Reverse RL 低噪偏权与动作信用倒挂、Forward RL 隐藏前向–反向一致性力 $\Delta_{\text{fwd}}$ 与正 MSE 恢复力对抗本质，并据此形式化高噪稀疏配方 **`Flow-GRPO-Fast`**、提出 **`DiffusionART-Flash`**（在 HunyuanVideo-13B 上将更新阶段采样对减至 `2` vs `16`、省 `8×` update 计算，导言 §1 p.2 称训练阶段加速 `25×`）及 **`MiniMax-H3`** 64 卡全参音视频联合 RL 配方。

---

## Abstract & Overview（摘要与导言总览）

### Abstract
- **背景**：RL 后训练已成为突破图像与视频扩散/流匹配模型预训练能力上限的核心手段，但规模化扩展常遇训练低效、超参极度敏感及意外崩溃。
- **问题**：尽管算法迭代很快，业界与学界对「连续时间/空间下 Diffusion RL 为什么 work、为什么 fail、如何稳定 scale」缺乏统一底层理解。
- **做法**：先梳理现有三大范式（反向过程 RL、前向过程 RL、混合前向–反向 RL），从连续时空策略优化与反直觉实验现象出发，建立统一心智模型，据此形式化 `Flow-GRPO-Fast` 并提出 `DiffusionART-Flash`，总结算法设计、超参调节与大规模后训练配方。
- **结果**：
  - `Flow-GRPO-Fast` 仅训练少量高噪步即可借参数共享迁移到未训练步，且将单步 update 计算降至 $m/T$。
  - 揭示 `DiffusionNFT` 中隐藏的自洽力 $\Delta_{\text{fwd}}$ 与正 MSE 恢复力机制，解释 `DiffusionART` 为何可免手调自适应稳定训练。
  - `DiffusionART-Flash` 实现导言（§1, p.2）所述训练阶段 **25×** 加速（Appendix F.1 在 HunyuanVideo-13B 上实测每轮处理样本–时步对从 `16` 减至 `2`，省 **8×** update 阶段计算，见文末批判节），并给出 `MiniMax-H3`（480p 音视频联合生成、64 GPU）完整配方。
- **结论**：为图像、视频及更广泛的扩散策略（diffusion-based policies）提供原则性的 RL 算法设计与规模化指导。

### Introduction（§1）
- **背景**：与 LLM 离散 token 空间不同，视觉生成是高维连续时间/空间策略优化，只知道最终图像/视频的 $R(x_0, c)$ 并不直接告诉模型每一步该怎么改。
- **问题**：现有黑盒路线（不要求奖励模型可微，支持外部 API RM 等黑盒打分）在工程中各踩各的坑——`Flow-GRPO` 在视频上收敛极慢；`DiffusionNFT` 对 goodness 中心 `0.50` 偏置 `0.01` 或关掉 EMA 就会崩溃；超参（如 $\beta$、KL 系数 $\lambda$）无法跨算法直接沿用。
- **已有不足**：缺乏把输出空间回归目标与参数空间梯度竞争打通的分析工具，导致把 MSE target 误当成拟合终点、调超参只看 Loss 标量、忽视恢复力（Restoration）。
- **本文思路**：将所有算法拆解为三步流水线（输出力 $f_i \xrightarrow{J_i^\top}$ 单样本梯度 $g_i \xrightarrow{\text{avg}}$ 聚合梯度 $\bar g$），围绕 **18 条核心 Insight** 展开实证与推导。

![Blog 配套心智模型总览](./images/blog-force-overview.png)

**Figure 0（来源：官方配套 Blog `vanzll.github.io/blog/diffusion-rl/`，非原文 PDF 图）**：连续空间策略优化的「输出力 $f_i$ → Jacobian 映射 $g_i = J_i^\top f_i$ → 跨态聚合 $\bar g = \frac{1}{N}\sum_i g_i$」三层管线与整体缩放 vs 相对加权对比。下左整体缩放仅把合力 $s$ 变成 $2s$（方向不变）；下右只放大 $g_1$ 为 $3g_1$ 会旋转合力方向，决定实际优化走向。

- **18 条核心洞见（原文 p.2「Overview of takeaways」完整归组）**：
  - **I. 连续空间策略优化心智模型（§3; §6.2）**：
    1. Signed MSE 是连续空间策略的通用训练 API：target 提供的是**力**而非要拟合到达的终点。
    2. **单样本梯度响应率（Per-state gradient response $\kappa$）** 最能区分不同算法产生的力。
    3. 力与梯度均为矢量，可自由相加与正交/语义分解，利于剖解算法行为。
    4. 相对尺度决定力之间的竞争与合力方向，从而左右算法行为（全局缩放会被 AdamW/Muon 近似抹平）。
    5. 调节竞争项（如 KL 正则）应对比**聚合梯度**而非 Loss 数值。
  - **II. Reverse RL：动作信用与时步选择（§4.1.1; §4.2）**：
    6. 去噪 MDP 具有方向性结构先验：越到晚期低噪步，Prompt-group baseline 的状态估计误差 $\operatorname{Var}_i[V_k(s_{i,k})]$ 越大，信用分配越失真。
    7. 得益于跨时步参数共享，只训练少数步也能让所有未训练步受益。
    8. `Flow-GRPO-Fast` 利用噪声先验在动作信用更强的高噪区训练，提升奖励梯度占比并经参数共享泛化全轨。
    9. 但 `Flow-GRPO-Fast` 对训练窗口极其敏感，尤其在视频任务中不手动调窗往往 reward 不涨。
  - **III. Forward RL：端点回归、双分支与恢复力（§5.1; §5.2; §5.3.2）**：
    10. Forward RL 本质是将 Flow-Matching 预训练 Loss 与重要性采样结合，拟合 reward-tilted 端点分布 $p_+$。
    11. 该目标不可避免地引入一个**前向–反向一致性力（self-reflow request）**，单靠它就能在无奖励偏好时把模型训崩。
    12. `DiffusionNFT` 的正负双分支与 `0.5` 中心化只能在跨样本期望上部分抵消该力，因单状态归一化因子 $q(s)=\mathbb{E}_{Q_{\text{old}}}[r\mid s]$ 难以规模化估计，无法逐状态彻底消去。
    13. 直线重新加噪会造成训练与推理 $x_t$ 分布失配（training–inference state mismatch）。
    14. 在合理的正 MSE 形式下，连续空间中 **Off-policy 与 On-policy RL 最本质的区别是恢复力（Restoration）**——将模型拉回旧策略的力。
    15. 恢复力同时对抗危险梯度和奖励提升梯度：能稳住训练，也会拖慢学习速度。
  - **IV. Mixed Forward–Reverse RL（§5.3; §5.3.2）**：
    16. `DiffusionART` 在聚合前通过组内 reward–endpoint 协方差消除了自洽力，代价是引入条件分布与边际分布间的协方差偏差（conditional–marginal / global–local bias）。
    17. 同一批 rollout 拆成两组做两次更新可产生**双重自适应恢复力**（对漂移自适应 + 对响应率自适应），无需手调 EMA 即可压住偏差与梯度尖峰。
    18. 模型越偏离直线前向加噪一致性，Forward RL（如 NFT）就越容易毁掉已有能力——**少步蒸馏模型**是最典型的踩坑场景。

---

## 1. 两大背景范式与相关工作（§2）

本文以「奖励信号如何转化为模型更新」为主轴（统一约定噪声时间 $t$ 从 `1` 纯噪降至 `0` 数据，递增生成时间 $\tau = 1 - t$，生成方向速度 $v_\theta(x_t, t, c)$），将现有工作分为三类：
- **Reverse-process RL（反向去噪轨迹策略梯度）**：
  - **做什么**：将确定性 ODE 转为带 score 修正的反向 SDE（Eq. 1–2）以获得显式高斯动作概率密度 $\pi_\theta(a\mid s_{i,k})$，把整条轨迹的终点奖励或组相对优势赋给每一步做 PPO/GRPO 更新（Eq. 3）。
  - **代表工作**：`DDPO` [2]（基础策略梯度）、`Flow-GRPO` [19] / `DanceGRPO` [33]（组相对优势用于图/视频流匹配）、`MixGRPO` [16]（混合 ODE-SDE）、`DenseGRPO` [4]（ODE 补全估计步级增益并自适应探索噪声）、`TempFlow-GRPO` [11]（同 seed 分组与按噪加权）、`TreeGRPO` [5]（前缀共享树形分叉）、`Flow-DPPO` [24]（用单步 KL 掩码替代比率裁剪）、`CPS` [31]。
  - **本文区别**：证明标准 `Flow-GRPO` 隐式权重偏袒低噪步而动作信用集中于高噪步，形式化 `Flow-GRPO-Fast` 并通过 LoRA 门控揭示参数共享跨步迁移机制。
- **Forward-process RL（前向加噪端点回归）**：
  - **做什么**：先从旧策略生成端点 $x_0$ 并打分，再用前向直线加噪构造 $x_t=(1-t)x_0+t\epsilon$ 与预训练速度目标 $u=x_0-\epsilon$，在无需反向 SDE 的情况下把奖励转为加权/镜像回归。
  - **代表工作**：`DiffusionNFT` [34]（镜像正负双分支 Eq. 4–5 + EMA）、`AdvantageFlow` [15]、`FlowAWR` [8]（优势加权纠偏）、`DiffusionRFT` [17]（sparsemax 奖励倾斜）、`RAM` [1]（伴随匹配）。
  - **本文区别**：以 `DiffusionNFT` 为代表剖析出其双分支、`0.5` 中心化与 EMA 背后的「自洽力 vs 恢复力」对抗机理，并提出其与 `DiffusionART` 的选型边界。
- **Mixed Forward–Reverse & 可微 RM 直传（§1 & Appendix A.1）**：
  - **做什么**：`DiffusionART` [30] 取前向思想在输出空间先聚合 prompt 组协方差得到共享 guidance，但在反向轨迹状态上做两次正 MSE 更新；`ReFL` [32] / `DRaFT` [3] / `UniRL` [23] 则直接沿可微奖励模型反传梯度。
  - **本文区别**：揭示 `DiffusionART` 消除自洽力与双重自适应恢复力的原理，在 Appendix A.1 解释为何 `ReFL` 偏爱低噪步而 `Flow-GRPO-Fast` 偏爱高噪步，并提出 `DiffusionART-Flash`。

---

## 2. 统一心智模型：Signed MSE API 与三量两率（§3）

- **Signed MSE 统一接口（§3.1, Eq. 6）**：将任意扩散 RL 损失在状态 $s_i$ 上记为 $\ell_i = \frac{w_i}{D}\|v_\theta(s_i)-v_{\text{tgt},i}\|^2$，固定 $w_i$ 与 $v_{\text{tgt},i}$ 求导得输出空间下降力 $f_i \equiv -\nabla_{v_\theta(s_i)}\ell_i = \frac{2w_i}{D}(v_{\text{tgt},i}-v_\theta(s_i))$（$w_i>0$ 拉向 target，$w_i<0$ 推离 target）。
  - `Flow-GRPO` 在旧策略未裁剪处的单步 PPO 梯度等价于 $\ell_{i,k}^{\text{local}} = A_i w_k \|v_\theta - v_{\text{tgt},i,k}\|^2$（target 由采样动作反算速度，Appendix A Eq. 26–28）。
  - `DiffusionNFT` 两分支合并等价于单一 target 正 MSE：$\ell_{\text{NFT}} = \beta^2 \left\|v_\theta - \left[v_{\text{old}} + \frac{2r-1}{\beta}(u-v_{\text{old}})\right]\right\|^2 + C_{\text{tgt}}$（Appendix C Eq. 30，$C_{\text{tgt}} = (1-(2r-1)^2)\|u-v_{\text{old}}\|^2$）。
- **三量两率与矢量法则（§3.2–§3.3, Eq. 7–9）**：
  - 精确矢量叠加：$\ell_i = \sum_b \ell_{b,i} \implies f_i = \sum_b f_{b,i}$，且 $-\nabla_\theta \ell_i = J_i^\top f_i = \sum_b J_i^\top f_{b,i}$（$J_i = \partial v_\theta(s_i)/\partial\theta$）。
  - **三量**：输出力模长 $F_i=\|f_i\|$、单样本参数梯度模长 $P_i=\|g_i\|=\|J_i^\top f_i\|$、聚合参数梯度模长 $A=\|\bar g\|=\|\frac{1}{N}\sum_i g_i\|$。
  - **两率**：**单样本响应率** $\kappa_i = P_i/F_i$（衡量单位输出力触发多大的参数梯度，$\bar{\kappa} = \frac{1}{|I|}\sum_{i\in I}\kappa_i$）与 **聚合保留率** $\gamma = \|\sum_i g_i\| / \sum_i \|g_i\|$（衡量跨状态方向一致性，不对齐则互相抵消）。
- **相对尺度原则（§3.3）**：AdamW 与 Muon 均近似具有整体梯度缩放不变性（全局同乘常数 $c$ 几乎被一阶/二阶矩比值抵消），因此真正决定优化方向的是各分项梯度间的**相对尺度**。

![Figure 1 Global scaling vs relative weighting](./images/fig01-relative-scale.png)

**Figure 1（原文 p.5）**：双分项参数梯度 $g_1, g_2$ 合成矢量 $s$ 的几何示意图——(a) Common scaling 与 (b) Relative weighting。整体放大 2 倍仍保持 $2s$ 原方向（被 AdamW 吸收），仅把 $g_1$ 放大 3 倍则会使合力明显偏转至 $3g_1+g_2$。

---

## 3. Reverse RL 机理与 Flow-GRPO-Fast（§4 & Appendices A–B）

- **问题发现：低噪权重大 vs 高噪信用强（§4.1, Eq. 10）**：
  - 在标准调度 $\sigma_t=\alpha\sqrt{t/(1-t)}$ 下，$b_t = 1+\sigma_t^2(1-t)/(2t) = 1+\alpha^2/2$ 为常数，隐式 MSE 权重 $w_k = \frac{\delta_k b_{t_k}^2}{2\sigma_{t_k}^2} \propto \frac{\delta_k(1-t_k)}{t_k}$。虽然采样偏移量正比于 $\sigma_{t_k}$，乘积后的典型输出力反而正比于 $1/\sigma_{t_k}$——**低噪晚期步主导了梯度方向**。
  - 首微批探针测得（§4.1 p.6）：相邻时步梯度平均余弦仅 `0.003`；官方配套 Blog 补充同一探针数据指出最后一步与合力的平均余弦高达 `0.948`（Fig 2b 读图约 `0.95`），第一步接近 `0`。
- **去噪 MDP 优势分解（§4.1.1, Eq. 11–12）**：
  - Group-relative feedback 可精确拆为三项（除以组标准差前）：
    $$A_i^{\text{group}} = R_i - b_G(c) = \underbrace{\bigl(Q_k(s_{i,k}, a_{i,k}) - V_k(s_{i,k})\bigr)}_{A_{i,k}^{\text{local}}\text{: action signal}} + \underbrace{\bigl(V_k(s_{i,k}) - b_G(c)\bigr)}_{\text{state-baseline mismatch}} + \underbrace{\bigl(R_i - Q_k(s_{i,k}, a_{i,k})\bigr)}_{\text{Monte Carlo noise}}$$
  - 固定组内到达的 $K$ 个状态 $\mathcal{S}_k$ 求期望，错配均方恰好等于状态价值方差 $\frac{1}{K}\sum_i \bar{e}_{i,k}^2 = \operatorname{Var}_{i\sim \text{Unif}(1:K)}[V_k(s_{i,k})]$。越接近生成终点，轨迹间画质好坏已成定局，组内优势奖惩的其实是「接手的前缀状态好不好」，而非当前动作贡献。

![Figure 2 Low-noise dominance vs high-noise credit](./images/fig02-reverse-mismatch.png)
![Figure 2 红框解读](./images/annotated/fig02-reverse-mismatch-boxes.png)

**Figure 2（原文 p.6）**：四联实验面板（a,b 各去噪位置梯度模长与合力余弦；c GenEval 早晚期分叉标准差对照；d 共享 vs 独立初始噪声 GenEval 曲线）。低噪位主导了反向 RL 聚合梯度，但其动作真实可控空间暴跌而状态错配暴涨，初始噪声亦贡献显著状态方差。
- **`[1]` 低噪步梯度压倒早期步**：从高噪 `0` 到低噪 `8`，梯度范数跨越约 2–3 个量级（Fig 2a 均值线读图约 $7\times 10^{-6} \to 2\times 10^{-3}$），末位 `8` 与总合力平均余弦在官方 Blog 补充统计中达 `0.948`（Fig 2b 读图约 `0.95`），导致早期信号被淹没。
- **`[2]` 早晚期支配权反转**：固定前缀后在步 `1`（Early）或步 `8`（Late）做 SDE 分叉（其余步用确定性 ODE 消除 MC 噪声）：`Within-prefix reward std.`（动作自身杠杆）从 `0.454` 跌至 `0.171`，而 `Between-prefix mean-reward std.`（状态基线错配）从 `0.365` 升至 `0.518`，两者发生反转。
- **`[3]` 组内共享初始噪声降方差（Appendix B）**：同一 prompt 组内共享初始噪声可消除起点状态价值差异；在 logged step 240，GenEval 评测分从独立噪声的 `0.527` 提升至 `0.656`。

- **Flow-GRPO-Fast 与参数共享迁移（§4.2, §4.2.1）**：
  - 软重加权去掉方差分母（$w_k=\nu_k^2$，Appendix A Eq. 29，仍训练全时步）以约一半 logged steps 将 GenEval 推过 `0.90`；`Flow-GRPO-Fast` 则硬选高噪子集 $\mathcal{W}\subseteq\mathcal{H}$ 做 SDE/CPS 探索与反向传播（其余步走 ODE 不反传），不仅将反向更新计算降至约 $m/T$，且学习速度显著快于 Naive `Flow-GRPO`。
  - **为什么训少数步全轨迹都能变好？** LoRA 门控隔离实验给出直接证据：仅训练 step 1 时，推理期只在**未训练过的 steps 2–8** 挂载 LoRA，OCR 增益就高达 `+0.813`（`0.064 → 0.877`），接近全 10 步开启的 `+0.862`，而仅开训练位 step 1 本身只有 `+0.233`（`0.064 → 0.296`）；反之仅训练 step 8 时，迁移到未训步 1–7 为 `+0.322`（升至 `0.386`），全开仅 `+0.479`。
  - **与 ReFL 的表观矛盾消解（Appendix A.1）**：`ReFL` 偏爱低噪步是因为它有**可微 RM 直接求导**，不存在黑盒信用分配问题，只需避免高噪区单步 clean 预测 OOD 失真即可。

![Figure 3 Flow-GRPO-Fast and LoRA gating](./images/fig03-flow-grpo-fast-lora.png)
![Figure 3 红框解读](./images/annotated/fig03-flow-grpo-fast-lora-boxes.png)

**Figure 3（原文 p.8）**：(a,b) 高噪软重加权与 3 步 `Flow-GRPO-Fast` 对比 Naive Flow-GRPO；(c,d) 仅训练 step 1 或 step 8 的 LoRA 推理门控拆解。在高噪强信用位抓取干净梯度，再由共享参数把收益辐射到所有未训练时步，才是 `Flow-GRPO-Fast` 提速的核心机制。
- **`[1]` 高噪聚焦显著加速收敛**：全时步高噪软重加权约 600–750 步即追平 Naive 方案约 1500 步的 GenEval（`> 0.90`）；3 步硬选窗 `Flow-GRPO-Fast` 则在 600 步左右逼近同水准，同时仅对 `m/T` 比例的步数做反向传播。
- **`[2]` 高噪 LoRA 强跨步迁移**：仅训 step 1，在未训步 `2–8` 开 LoRA 贡献 `+0.813` 增益（全开 `+0.862`），远大于只开本位 `1`（`+0.233`）。
- **`[3]` 低噪训练天花板受限**：仅训 step 8 时，不仅跨步迁移弱（`1–7` 仅 `+0.322`），全步开启总增益也明显落后（`+0.479` vs `+0.862`），与 §4.1.1 信用衰减结论吻合。

![Algorithm 1 Flow-GRPO-Fast](./images/alg01-flow-grpo-fast.png)

**Algorithm 1（原文 p.20, Appendix A）**：`Flow-GRPO-Fast` 单轮迭代伪代码（Rollout 与 Training 两阶段分离）。每轮从高噪集合 $\mathcal{H}$ 无放回均匀抽 $m$ 个位置做随机 SDE/CPS 采样并缓存轨迹与旧概率，其余步用纯 ODE 推进；更新仅对缓存的 $G \times m$ 对求 PPO 裁剪损失。

![Figure 9 Critic vs group baseline](./images/fig09-critic-vs-group.png)

**Figure 9（原文 p.21, Appendix B）**：SD3.5-Medium GenEval 上学习状态价值 Critic 基线 vs Prompt-Group 基线的训练/评测曲线对照（$G=24$，10 步 SDE，lr `3e-4`）。Critic 直接压缩状态基线错配，在 logged step 240 将评测分从 `0.527` 提至 `0.664`，代价是引入额外价值网络训练开销影响规模化。

---

## 4. Forward RL 与 Mixed Forward–Reverse RL 机理（§5 & Appendices C–D）

- **端点回归与重要性采样的隐患（§5.1, Eq. 13–17）**：
  - 理想目标分布为 $p_+(x_0\mid c)=\frac{R(x_0, c)}{\bar R_c}p_{\text{old}}(x_0\mid c)$。因无法直接从 $p_+$ 采样，前向 RL 从 $p_{\text{old}}$ 采端点、加噪 $x_t=(1-t)x_0+t\epsilon$、以条件重要性比率 $\frac{R}{q(s)}$ 做流匹配回归，其中 $q(s)=\mathbb{E}_{Q_{\text{old}}}[R\mid s]$。
  - 由此引出 `DiffusionNFT` 的三个谜题：为何要把 $r$ 中心化在 `0.5`？为何加负分支？为何用滞后 EMA old policy？

![Figure 4 DiffusionNFT three puzzles](./images/fig04-nft-three-puzzles.png)

**Figure 4（原文 p.10）**：`DiffusionNFT` 三个关键设计选择的消融崩盘图——(A) Goodness centering、(B) Negative branch、(C) Old-output anchor。中心离开 `0.50`（改为 `0.45`/`0.55`）、只留正或负单分支、或者只用 EMA 采样却拿掉损失里的 $v_{\text{old}}$ 锚点（以及纯 on-policy），都会导致 OCR/GenEval 彻底崩溃。

- **真相揭晓：隐藏的「前向–反向一致性力」与「恢复力」（§5.2, Eq. 18–24）**：
  - **无偏好的自我拟合测试（Self-reflow）**：设所有样本权重 $R=1$，此时 $p_+=p_{\text{old}}$，没有任何奖励偏好，但实际反向场 $v_{\text{old}}(s)$ 不等于前向直线加噪条件均值 $v_f(s)=\mathbb{E}_{Q_{\text{old}}}[u\mid s]$，于是回归产生残留力 $\Delta_{\text{fwd}}(s) = v_f(s)-v_{\text{old}}(s)$。微调批小方差大，仅这股力在 **5 次更新内**就把 Train OCR 从 `0.125` 砸穿到近 `0`（Figure 5A）。
  - **双分支与 0.5 中心的作用（Eq. 19–22）**：正负理想场满足共线恒等式 $q(v_{\text{fwd}}^+-v_f)=(1-q)(v_f-v_{\text{fwd}}^-)=C_{ru}$，但实际更新起点是 $v_{\text{old}}$ 而非 $v_f$。用 $r$ 和 $1-r$ 替代精确条件因子 $r/q(s)$ 与 $(1-r)/(1-q(s))$ 后，两分支期望力之和为：
    $$\frac{\mathbb{E}[f\mid s]}{2\beta} = \underbrace{2C_{ru}}_{\text{reward covariance}} + \underbrace{(2q-1)\Delta_{\text{fwd}}}_{\text{remaining consistency}}$$
    正负分支同向相加了奖励协方差，并把中心设在 `0.5` 以使样本系数 $\sum (2r_i-1)=0$；但因为每个状态的 $q(s)\neq 0.5$ 且难以估计，**无法逐状态彻底消去 $(2r-1)\Delta_{\text{fwd}}$**。中心哪怕偏移 `0.01` 都会叠加额外 $2\delta \Delta_{\text{fwd}}$ 导致崩溃（Table 1）。
  - **EMA 的真正作用：正 MSE 恢复力（Eq. 23–24）**：把 $v_{\text{old}}$ 锚定在损失函数中后，NFT 力精确分解为三项：
    $$f = \underbrace{2\beta(2r-1)(u-v_f)}_{\text{reward guidance}} + \underbrace{2\beta(2r-1)\Delta_{\text{fwd}}}_{\text{signed consistency}} + \underbrace{2\beta^2(v_{\text{old}}-v_\theta)}_{\text{restoration toward old}}$$
    **恢复力永远指向 $v_{\text{old}}$，不随奖励翻转符号**，从而在梯度竞争中压住残余自洽力。Figure 4C 证明起稳态作用的是损失里的 `old anchor` 而非旧数据本身；Appendix D 进一步指出镜像正 MSE 会加强恢复力，而负 MSE（如 `Flow-GRPO`）在模型移动后产生相反的「反恢复/排斥力（anti-restoration / repulsion）」。

![Figure 5 Consistency force and restoration](./images/fig05-consistency-restoration.png)
![Figure 5 红框解读](./images/annotated/fig05-consistency-restoration-boxes.png)

**Figure 5（原文 p.11）**：(A) 恒等奖励自拟合崩溃曲线；(B) 前向–反向速度场失配矢量几何；(C) 冻结锚点上的二次更新恢复力分解。用图像和矢量图直观拆透 Forward RL 崩溃与稳定的三股力。
- **`[1]` 自洽力单独即可致命**：$R=1$ 纯自我回归（无任何奖励偏好）时，Train OCR 在 5 次更新内从 `0.125` 跌到近 `0`。
- **`[2]` 双分支只能部分抵消失配**：因为回归起点在 $v_{\text{rvs}}^{\text{old}}$ 而非 $v_{\text{fwd}}^{\text{old}}$，正拉（蓝色）与负推（粉色）沿着三角形两条腰分别带入一致分量，合成后沿理想引导 $\Delta$ 的方向相加，但垂向 $\Delta_{\text{fwd}}$ 只被部分抵消。
- **`[3]` 滞后锚点自动生出恢复力**：一旦首轮更新把 $v_\theta^{(0)}$ 推到 $v_\theta^{(1)}$，第二轮仍以冻结的 $v_{\text{tgt}}$ 作正 MSE 回归时，下降箭头（橙实线）可分解出平行于引导的成分与直接拉回 $v_\theta^{(0)}$ 的**恢复梯度**（橙虚线）。

![Table 1 Goodness center shift](./images/table01-center-shift.png)

**Table 1（原文 p.12）**：SD3.5-Medium OCR 仅改动 goodness 中心值的 1,018 条 held-out prompt 40 步评测结果。中心为 `0.50` 时到 240 rollout 升至 `.9758`，仅偏 `±0.01`（`0.49` / `0.51`）就跌至 `.0732` 与 `.0000`。

![Figure 10 Positive vs negative MSE restoration](./images/fig10-pos-vs-neg-mse.png)

**Figure 10（原文 p.23, Appendix D）**：Off-policy 第二次更新下镜像正 MSE（左，$\ell_{\text{mirror}}=\|v_\theta-(2v_{\text{old}}-u)\|^2 \implies f_{\text{mirror}} = -2e-2d$）与负 MSE（右，$\ell_{\text{repel}}=-\|v_\theta-u\|^2 \implies f_{\text{repel}} = -2e+2d$）几何对照。两者 on-policy 首次梯度完全同向（$-2e$），但模型偏离后前者产生 $-2d$ 拉回旧策略（恢复力），后者产生 $+2d$ 加速远离（排斥/反恢复力）。

- **DiffusionART 如何破局（§5.3, §5.3.1, §5.3.2）**：
  - **为何 On-policy NFT 会崩溃？** 探针追踪（Figure 6）锁定崩溃发生在聚合之前：rollouts 43–45 崩溃瞬间，输出力 $\overline{F_i}$ 稳定未涨、聚合保留率 $\gamma$ 无跃升，唯有**单样本响应率 $\kappa_F$ 从约 `44` 暴涨至 `1,239`（第 44 轮）和 `2,784`（第 45 轮）**。
  - **ART 双重破解**：① 在输出空间直接算 prompt 组奖励–端点协方差、归一至单位 RMS 成 $G(c)$ 加到缓存速度上，彻底剔除 $\Delta_{\text{fwd}}$；② 把同批样本拆成两半先后更新，产生**双重自适应恢复力**：位移自适应（`-d` 随首步实际移动量缩放），且响应率自适应（$-J_i^\top J_i \Delta\theta$，第一步在参数最敏感方向走得多，第二步按同一敏感路径拉回得也猛；Figure 7 实测 $\kappa_F$ 与恢复/引导比同步抬升，稳跑近 800 rollouts）。

![Figure 6 Where does NFT guidance spike](./images/fig06-nft-spike.png)
![Figure 6 红框解读](./images/annotated/fig06-nft-spike-boxes.png)

**Figure 6（原文 p.14）**：On-policy NFT 与 ART（首步更新）在 OCR 任务前 100+ rollout 的三量两率实时探针对比（黄条标出 rollouts 43–45 崩溃期）。NFT 崩溃的罪魁祸首既不是输出力变大，也不是跨样本忽然对齐，而是特定状态下参数对一致性力的单样本响应率发生爆炸。
- **`[1]` 输出力平稳无尖峰**：崩溃前 NFT 的 $\overline{F_i}$ 在 `0.001–0.007` 波动且未见尖峰（整体反而低于平稳在 `0.005` 附近的 ART），崩溃后跌至趋近 `0`，仅看输出空间察觉不到即将发生的爆炸。
- **`[2]` 单样本响应率 $\kappa_F$ 暴走**：NFT 在第 43–45 轮 $\kappa_F$ 从初始约 `44` 飙升到 `1,239` / `2,784`；而移除一致性力的 ART 全程平缓在 `250` 附近缓慢爬升。
- **`[3]` 聚合保留率平静而训练分断崖崩盘**：$\gamma$ 在崩盘前处于正常波动区间（25%–50%），随后 Train OCR 垂直跌零，而 ART 稳定收敛至接近 `1.0`。

![Figure 7 ART adaptive restoration](./images/fig07-art-restoration.png)

**Figure 7（原文 p.14）**：ART 在近 800 rollouts 上第二次更新窗口的引导 vs 恢复力对比。(a) 恢复力的 $\kappa_F$ 随引导 $\kappa_F$ 同步爬升且始终高出一截（$10^3\to 10^4$ 量级）；(b) 聚合保留率约 40% 高于引导 ~25–30%；(c) 进 Adam 前聚合梯度范数比 $A_{\text{rest}}/A_{\text{guide}}$ 在约第 100 rollout 之后大多高于 `1`（尖峰可达 `5–10`），自动护航不崩。

- **NFT vs ART 选型边界与少步蒸馏警示（§5.3.3 & Appendix C.1）**：

![NFT vs ART 对比表](./images/table-nft-vs-art.png)

**Table（原文 p.15 Discussion 无编号原表）**：`DiffusionNFT` 与 `DiffusionART` 近似机制及偏差来源对比。理想目标都是状态条件协方差；NFT 以局部估计加自洽力近似（偏差来自前向–反向一致性缺口），ART 以提示级共享协方差近似（偏差来自全局–局部协方差缺口）。

  - **少步蒸馏后的坑（Appendix C.1）**：从 $t=1$ 纯噪声走单步 Euler 时，直线加噪定义的理想前向场会塌缩为所有样例的条件均值 $v_{\text{fwd}}^{\text{old}}(\epsilon,1,c)=\mathbb{E}[x_0\mid c]-\epsilon$，丢失 seed 依赖的多样性映射 $T(\epsilon,c)$。因此若先少步蒸馏再跑 `DiffusionNFT`，既存在前向加噪的训推状态分布失配，又会被残余自洽力破坏已学的跨步轨迹；**若训练顺序可选，原文建议仅在少步蒸馏前用 NFT**（至于已蒸馏底座改用 `DiffusionART / ART-Flash` 属机理推论，原文尚未在蒸馏模型上实测验证）。

---

## 5. 力尺度竞争的工程调参案例（§6 & Appendix E）

- **Case 1：为何调节 `DiffusionNFT` 的 $\beta$ 在单步更新无效、两步更新剧变？（§6.1 & Appendix E.3）**：
  - 将 Eq. 24 除以 $2\beta^2$：$\frac{f}{2\beta^2} = \frac{2r-1}{\beta}(u-v_{\text{old}}) - (v_\theta - v_{\text{old}})$（Eq. 25）。
  - 无 EMA 且每轮只更新 1 次时，$v_\theta=v_{\text{old}}$，无恢复力，改变 $\beta$ 只是全局缩放整个梯度，被 Adam 吸收（$\beta=1$ 与 `0.1` 首步速度变化 MSE 几乎相等：`0.002318` vs `0.002311`）。
  - 加入第 2 次更新后恢复力激活，$\beta$ 变为**恢复/引导相对尺度旋钮**：$\beta$ 从 `1` 降到 `0.1` 使恢复相对引导系数缩为 `1/10`，实测梯度模长比从 `4.85` 降至 `0.78`——`β=0.1` 学得更快但也更易抖动。
  - **尺度反转陷阱（Appendix E.3）**：即使恢复力的输出力 RMS 比引导力小 `9.4×`，其参数梯度模长却大 `4.9×`，直接把到达 OCR `0.9` 的步数从 `21` 步拖慢 `15.2×` 到 `320` 步！

![Figure 8 Beta competition](./images/fig08-beta-competition.png)

**Figure 8（原文 p.16）**：(a) 无 EMA 时 1 次更新 vs 2 次不重叠更新下 $\beta=1$ 与 $\beta=0.1$ 的 OCR 曲线；(b) 首次速度位移 MSE 与第二次更新恢复/引导梯度模长比。仅当两股力同时存在并发生竞争时，$\beta$ 才能通过调节相对比例影响收敛与稳定。

![Figure 11 Output-to-gradient reversal](./images/fig11-output-to-grad-reversal.png)

**Figure 11（原文 p.24, Appendix E.3，改编自 `DiffusionART` [30, Fig. 3a,c]）**：(A) $\beta=1$ 无 EMA NFT 的 1 次 vs 2 次更新 OCR 曲线；(B) 二次更新探针中输出力与参数梯度的尺度反转柱状图。不能凭输出力弱（`9.4x smaller`）就忽略恢复力，映射到参数空间后它反而主导全局（`4.9x larger`）。

- **Case 2：如何调节 KL / Reference MSE 正则系数 $\lambda$？（§6.2 & Appendices E.1–E.2）**：
  - 因为各输出维度独立探索噪声在参数空间投的票互相抵消（Appendix E.1），而基于终点的流形力坐标相关性强，**相同输出力在不同算法下激发的参数梯度相差约 30–40 倍**（`Flow-GRPO` 到 `DiffusionART` 约 `34×`，Table 2 六项最大跨度约 `38×`）。恢复力与 Reference MSE 沿着「模型刚刚或已经最敏感移动过的方向 $-d_i$」拉回（Appendix E.2），单样本响应率更高且聚合保留约 `40%`。
  - **黄金法则**：别拿 KL loss 数值对标 policy loss 数值！应离线比对**聚合梯度范数** $\lambda A_{\text{ref}}$ 与 $A_{\text{guidance}}$。

![Table 2 Force response probe](./images/table02-force-response.png)
![Table 2 红框解读](./images/annotated/table02-force-response-boxes.png)

**Table 2（原文 p.16）**：同一套诊断条件下六种力源的输出力 $F$、单样本梯度 $P$、聚合梯度 $A$（数值单位均为 $10^{-3}$，例如 ART 的 $P = 553\times 10^{-3}$）以及响应率 $P/F$、保留率 $A/P$ 实测对照表。不同算法的聚合保留率接近（`24.7%–41.8%`），真正拉开鸿沟的是跨越 38 倍的单样本响应率 $P/F$。
- **`[1]` 策略引导响应率三连跳**：`Flow-GRPO`（`3.8`）→ `NFT`（`41.4`，约 `11×`）→ `DiffusionART`（`128.6`，约 `3×` NFT），而保留率都在 `24.7%–29.7%` 之间。
- **`[2]` 恢复/参考力极高响应率与 $\lambda$ 换算**：`EMA restoration` / `Second-update restoration` / `Reference MSE` 的输出力 $F$ 仅 `0.435–0.765`，但 $P/F$ 飙至 `137.9–145.6` 且保留率约 `37.2%–41.8%`。据此对齐 $A_{\text{guidance}}$ 与 $\lambda A_{\text{ref}}$ 得到的离线等模长系数 $\lambda_{\text{match}}$ 分别为：`Flow-GRPO = 0.0379`、`DiffusionNFT = 1.62`、`DiffusionART = 5.81`（注：原文明确强调此为概念换算，非直接训练推荐值）。

---

## 6. 大规模视频/音画配方与横向参照（Appendix F + TSAIL Slides）

### 6.1 DiffusionART-Flash 原理与 HunyuanVideo 13B 实测（Appendix F.1）
- **核心设计**：利用第 4 节发现的「参数共享跨步迁移」，在保留完整 ODE rollout 采样的前提下，只在极高噪声窗口 $\mathcal{H}$ 内随机不放回抽 $m$ 步做两次不重叠更新。高噪区的第二重红利是：$t\to 1$ 时 $x_t$ 接近与端点无关的纯噪，此时 ART 用的**全局提示级协方差恰好逼近真实条件协方差**，缩小了表里说的 Global–local bias！
- **抗窗口敏感性**：由于 ART 每个状态施加的力本就指向奖励提升，没有 `Flow-GRPO-Fast` 的信用错配，因此**对具体选哪几个高噪步极不敏感**（即使仅训 $t=1$ 单步，收敛速度和稳定性也相近，仅奖励上限略低）。

![Algorithm 2 DiffusionART-Flash](./images/alg02-diffusionart-flash.png)

**Algorithm 2（原文 p.25, Appendix F.1）**：`DiffusionART-Flash` 单轮训练迭代伪代码（以 HunyuanVideo $T=16, \mathcal{H}=\{0,1,2,3\}, m=2$ 为例）。Rollout 缓存选定步的旧速度与状态后算组内协方差 $G(c)$ 并冻结 target $v_{\theta}^{(0)}+G(c)$，然后把样本对半分两批执行两次正 MSE 更新（工程推荐缓存 rollout 速度避免第二次更新重跑旧模型 forward）。

![Figure 12 DiffusionART-Flash on HunyuanVideo](./images/fig12-art-flash-hunyuan.png)

**Figure 12（原文 p.25）**：HunyuanVideo-13B 上 `DiffusionART (full traj)`（16 步全训）与 `DiffusionART-Flash`（仅训高噪前 4 步中抽 2 步）的视觉质量 VQ 与运动质量 MQ 原始训练曲线（等权）。每次更新处理样本–时步对减少 `8×`（2 vs 16），而 VQ 与 MQ 爬升轨迹几乎贴合全轨迹版本。

### 6.2 MiniMax-H3 音视频联合全参 RL 配方（Appendix F.2）
- **规模与采样设置**：64 GPUs（context parallelism = 2），全参数微调；每轮 32 prompts × 8 clips，分辨率 `864 × 480`（480p），24 fps 共 124 帧（~5 秒），10 步 ODE。
- **分流高噪采步**：每轮在视频前 4 步（$\sigma\in[0.966,1]$）抽 2 步、音频前 3 步（$\sigma\in[0.923,1]$）抽 2 步（独立无放回），双流损失等权平均。
- **六维奖励聚合与优化器**：各项先在同 prompt 8 条 clip 内各自减均值除标准差，再分别加权合成视频/音频目标：
  $$R_{\text{video}} = \text{VideoAlign} + 1.5\,\text{HPSv3} + \text{DeSync} + 0.5\,\text{ImageBind},\qquad R_{\text{audio}} = 0.5\,\text{AudioBox} + \text{CLAP} + \text{DeSync} + 0.5\,\text{ImageBind}$$
  用全 8 条 clip 算并冻结协方差引导，再按每 prompt `4+4` 不重叠拆分（保 prompt 覆盖度）更新 2 次；AdamW `lr = 1e-5`，冻结参考速度 MSE 系数 `1e-3`。

![Figure 13 MiniMax-H3 training rewards](./images/fig13-minimax-h3.png)

**Figure 13（原文 p.26）**：`MiniMax-H3` 64 卡全参训练 75 个 rollout（每 rollout 2 次更新，共 150 次更新）的六项原始奖励曲线（未做组内归一化）。VideoAlign（`~1.58 → ~2.21`）、HPSv3（`~9.67 → ~12.4`）、AudioBox（`~0.347 → ~0.433`）、CLAP（`~0.712 → ~0.736`）、DeSync（`~0.76 → ~0.86`）、ImageBind（`~0.226 → 0.260`，峰值 `~0.292`）整体显著上行。

### 6.3 配套背景：TSAIL Talk Slides（Slides 28–29，引自 DiffusionART [30]）
> 注：以下两项主结果来自作者清华 TSAIL Slides（`tsail-diffusion-rl-en.pdf`）中汇报的配套前作 `DiffusionART` [30]（已核对 Slides 28–29 原件），**未列入本篇 `2612.26994v1` PDF 正文**，仅作横向性能参照：
- **视频评测基准（Slide 28）**：在 `HunyuanVideo-13B (T2V)` 上，DiffusionART 的 `VQ / MQ / TA` 达 `8.970 / 4.224 / 2.111`（对比 DiffusionNFT(EMA) `6.827 / 2.683 / 2.096` 与 Flow-GRPO-Fast `3.149 / 1.874 / 1.667`）；在 `Wan2.1-14B (I2V)` 上，DiffusionART 的 `VQ / MQ` 达 `11.196 / 10.476`（对比 NFT `5.516 / 4.161` 与 Flow-GRPO-Fast `5.771 / 4.710`）。
- **Pairwise 偏好与极小 $K$（Slide 29）**：即便退化为只靠成对比较的 Pairwise 反馈，$K=2$ 在 `260.8` GPU 小时取得 `Eval VQ = 12.235`，相比 $K=8$ 的 `12.092`（`883.3` GPU 小时）省下 **3.4×** 算力。

---

## 7. 结论与开放研究方向（§7, §4.2, §5.2）

- **结论（§7）**：以高维视觉生成作为检验平台，建立了连接输出空间受力与参数空间更新梯度的统一心智模型；据此完整剖析了 Reverse RL（动作信用与时步先验）、Forward RL（自洽力风险与恢复力本质）及 Mixed RL（自适应恢复力与少步兼容）的机理，并给出 Off-policy 与 KL 正则的通用调参规则。
- **作者明确提出的三条 Valuable Research Directions（§4.2 p.8 & §5.2 p.13）**：
  1. **免手调时步的 Reverse RL**：能否在大规模下直接估计单步动作对最终奖励的真实增量贡献，彻底省去 `Flow-GRPO-Fast` 在视频上的繁琐时步窗调参？
  2. **无偏消除 Forward RL 一致性力**：能否不引入新偏差地逐状态无偏估计 $\Delta_{\text{fwd}}$ 或条件归一化因子 $q(s)$ 以加权抵消一致性力？如果彻底消去，是否还需要恢复力？
  3. **更好的引导 + 自适应恢复力**：若受限于高维条件分布估计难度而必须保留恢复力，如何构造低偏差引导配合免调自适应恢复（即本文 `DiffusionART / Flash` 走出的路径）。

---

## 8. 读者批判与启发（分析，非原文主张）

1. **「25× 加速」与端到端吞吐的口径落差**：导言（§1, p.2）称 `DiffusionART-Flash` 将 **training stage 加速 25×**，而正文 Appendix F.1 在 HunyuanVideo-13B 上展示的是 16 步减至 2 步即 **8× update 阶段采样对缩减**（仅评 VQ/MQ 两项，未公布端到端 wall-clock 加速比）；在包含完整 rollout 生成（如 F.2 MiniMax-H3 的 10 步 ODE + 6 个 RM 打分）的实际 RL 链路中，端到端收益将明显小于纯 update 阶段 `8×`/`25×`。
2. **Train Reward 曲线为主的验证缺口**：本篇报告定位是机理拆解，除 `Table 1`（1,018 prompts held-out OCR）、`Fig 4A`（held-out OCR）、`Fig 3c,d`（paired OCR）及 `Fig 2d/3a-b/9`（GenEval eval）外，后续机理与大规模验证（`Fig 6d/8a/11A/12/13`）均只报告了 **Train reward**（`Fig 7` 为二步更新力探针曲线；尤其是 `MiniMax-H3` 75 个 rollout 的曲线在尾部出现 ImageBind/CLAP 波动，且未放 held-out 评测集、人类盲测或 KL 偏移/reward hacking 量化检查）。引用其结论时，应对其泛化与抗 hacking 表现保持审慎。
3. **Table 2 离线 $\lambda_{\text{match}} = 5.81$ 与 MiniMax-H3 实操 `1e-3` 的张力需看清**：原文明确注明 `Table 2` 的 `5.81` 是「让参考正则梯度与引导梯度 **1:1 等模长**」的概念换算，并非训练推荐值；实操在 `MiniMax-H3` 上实际采用的参考速度 MSE 系数是 **`1e-3`**（即压制到约 1/5800 量级，避免把模型死锁在参考分布上）。若误把 `5.81` 当超参起手值，可能明显抑制甚至锁死学习（基于量级关系的推测，原文未做该组消融）。

---

## 对我们的用处

1. **动作条件视频生成 / 具身物理世界模型（如 `Wan` / `HunyuanVideo` / `Cosmos` 扩散底座）的 RL 后训练配方**：视频任务前几步决定场景几何与运动主轴，`Flow-GRPO` 默认低噪偏权与状态错配会淹没高噪有效信用；应优先在 Reverse RL 中启用「同组共享初始噪声 + 高噪步窗」，或直接切换到 `DiffusionART-Flash`（从前 3–4 个高噪步中随机抽 2 步更新：HunyuanVideo 前 4 步抽 2 步省 `8×` update 采样对，MiniMax-H3 视频前 4 步 / 音频前 3 步各抽 2 步，几乎免调时步窗）。
2. **少步蒸馏（1–4 步）与 RL 后训练的顺序建议**：Appendix C.1 给出了单步直线场理想前向速度塌缩为条件均值的直觉分析，并辅以原文实测观察（先少步蒸馏再跑 `DiffusionNFT` 会持续伤害少步生成）；工程上**建议先做 NFT 再蒸馏**，或（作为机理推论，原文尚未实测）在已蒸馏底座上尝试只在自身生成轨迹更新的 `DiffusionART / Flash`。
3. **KL 正则调参与崩溃监测的直接落地工具**：跨算法切换或调试扩散 RL 崩盘时，直接挂载本文「三量两率」探针——一旦监测到单样本响应率 $\kappa_F$ 剧烈攀升即预警即将坍缩，并始终用离线聚合梯度范数比 $\lambda A_{\text{ref}} / A_{\text{guidance}}$ 对齐 KL/参考正则系数，避免用 Loss 数值直接比对导致数量级失调。

---

## BibTeX

```bibtex
@article{wan2026supercharging,
  title   = {Supercharging Visual Generation: Observations, Insights, and Recipes for Scaling Diffusion Reinforcement Learning},
  author  = {Wan, Zhenglin and Chen, Jiayu and Mao, Weijia and Zhou, Pengfei and Zhao, Wangbo and Kong, Fangyuan and Wan, Pengfei and Gai, Kun and You, Yang},
  journal = {arXiv preprint arXiv:2612.26994},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.26994}
}
```
