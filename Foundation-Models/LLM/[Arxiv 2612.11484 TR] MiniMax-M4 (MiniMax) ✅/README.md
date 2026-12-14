# MiniMax-M4: Scaling Model Intelligence Under Compute Constraints

- **arXiv**: 2612.11484v1 (`cs.AI`, 78 pages)
- **作者 / 机构**: **MiniMax**（团队按字母序署名数百位研究者，`model@minimax.io`）
- **发表 / 日期**: arXiv 技术报告 · 2026-12-07
- **链接**: [arXiv](https://arxiv.org/abs/2612.11484) | [Code](https://github.com/MiniMax-AI/MiniMax-M4) | [Model (HF)](https://huggingface.co/MiniMaxAI/MiniMax-M4) | [Verification Scripts & Artifacts](https://github.com/MiniMax-AI/Research)
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../zotero/README.md](../../../zotero/README.md)）
- **与主题的关系**: 继承并大幅扩展本仓 [MiniMax-M2](../%5BArxiv%202605.26494%20TR%5D%20MiniMax-M2%20%28MiniMax%29%20%E2%AD%90/)（`229.9B-A9.8B` 底座）至 **2.74T 总参数 / 66B 激活 / 1M 原生多模态 MoE**；与同期国产算力及百万上下文稀疏旗舰 [DeepSeek-V4.1-Flash](../%5BArxiv%202609.19969%20TR%5D%20DeepSeek-V4.1-Flash%20%28DeepSeek%29%20%E2%AD%90/)、`DeepSeek-V4`、`Kimi K3`、`GLM-5` 正面对标，并在底层内核、SSD KV 卸载（`MFlashKV`）、`DSpark` 投机采样与大规模异步 RL 编排上直接打通本仓 [`Foundation-Models/Infra/`](../../Infra/README.md) 及 [`Agent/`](../../../Agent/README.md)（Coding / CUA / RSI / Finance）三大方向。
- **同期配套技术报告（arXiv 已发布）**:
  - **MSA2 系统专论**: *MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale* ([arXiv:2612.07395](https://arxiv.org/abs/2612.07395), 2026-12-04；前代 MSA 对应 `MiniMax-M3`：[arXiv:2606.13392](https://arxiv.org/abs/2606.13392), 2026-06)
  - **原生 Harness 专论**: *MiniMax Code: Harness Engineering for Agent Efficiency* ([arXiv:2612.13801](https://arxiv.org/abs/2612.13801), 2026-12-08)
  - **金融真实业务交付基准**: [Finance-Last-Exam](../../../Agent/Domain-Agent/Finance/%5BArxiv%202612.10511%20TR%5D%20Finance-Last-Exam%20%28MiniMax%29%20%E2%9C%85/)（`arXiv:2612.10511`）

---

## 一句话总结

**MiniMax-M4**（2.74T 总参 / 66B 激活 / 1M 上下文）用「模型–系统–国产/异构硬件深度协同设计（`MSA2` 共享 KV+无旋转 Value + 4× 压缩两层前瞻索引、`MFlashKV` GPU 驱动 4 KiB 对齐 SSD KV 卸载、`Fast MegaEngine` 持久化巨核链、面向国产超节点与功率墙的算子优化）」把训练与推理推到芯片功耗墙而非受限于单卡 HBM 容量（在华为昇腾 `Ascend 950DT` 以 GB300 `0.50×` HBM 与 `0.13×` FP4 峰值达到 **1,589 tps/chip @ 100 tps/user**），再结合 **「Scale-Out 训练 28 个垂直领域 FP4 RL 专家 → Scale-In 多教师在线策略蒸馏 `MOPD`（Muon $\beta=0.80$ + 分阶段地平线扩展 + `MSynth`/`Mill`/`Forge`/`AFlow`）」**（中训与 RL 分别占预训练算力的 **20%** 和 **21%**），在 30 项主流长程 Agentic 评测中斩获 **27 项开源 SOTA** 并仍保持非饱和上升曲线。

---

## 1. 背景与核心设计动机（§1）

长程 Agent（动辄数百轮交互与十万至百万级上下文）暴露出两大算力瓶颈：
1. **单卡 HBM 容量与带宽双重剪刀差**：权重占满显存，长轨迹 KV 缓存又随交互膨胀，挤压推理与 RL rollout 并发；不同集群与国产加速卡之间 HBM、互联带宽与低精度峰值差异巨大。
2. **多领域 RL 规模化扩展的干扰、长尾与造数瓶颈**：单一策略混训高异质轨迹容易互相干扰；同步 RL 循环会被极端长尾交互卡死；高质量可验证任务（Coding / Cowork / CUA / Cyber / Finance）面临人工构造瓶颈与 reward hacking。

MiniMax-M4 围绕「单位算力最大化智能收益 + 异构与国产加速卡高效可用」给出全栈方案（见下两图）。

![Figure 1 Overview](./images/fig1-overview.png)
![Figure 1 Annotated](./images/annotated/fig1-overview-boxes.png)

**Figure 1: MiniMax-M4 核心 Agent 基准性能与昇腾 950DT 服务效率总览。** **该图说明**：将正文首页图拆为 `[1]`–`[3]` 三个区域精读——
- **`[1]` Top-3 Agentic Coding 与 Arena 榜单**：M4（红柱）在 `FrontierCode-AA 2.0` 拿到 **33.0**（领先开源 Kimi K3.1 `25.5`、DeepSeek-V4.1 `28.2`、GLM-5.3 `21.6`），`Code Arena (WebDev)` 达到 **1725**、`Agent Arena` 达到 **1194**，紧追或比肩闭源前沿。
- **`[2]` 科学后训、金融与前端设计榜**：`Posttrain Bench v1.2` **38.2**、`Finance Agent v2.1` **66.7**（逼近 Opus 5.5 `67.9` 与 Gemini 4 Neon `68.6`，超越 GPT-6.2 Sol `58.9`）、`Design Arena (HTML)` **1440**（与 Opus 5.5 `1445`、Neon `1437` 几乎持平）。
- **`[3]` 国产 Ascend 950DT vs NVIDIA GB300/GB200 帕累托曲线**：右上方硬件对比表实标昇腾 `950DT` 规格相对 `GB300` 为 HBM 容量 `144 vs 288G (0.50×)`、HBM 带宽 `4 vs 8 TB/s (0.50×)`、FP8 `1 vs 5 PF (0.20×)`、FP4 `2 vs 15 PF (0.13×)`；依靠 M4 的极致稀疏 KV 与低开销内核，**2.7T M4 在 950DT 上于 100 tps/user 延迟点实现 1,589 tps/chip**，打平甚至反超运行在 GB300 上的 0.75T–2.8T 开源同侪并全面领先 GB200 基线。

![Figure 2 Post-Training Overview](./images/fig2-posttraining-overview.png)

**Figure 2: 后训练 RL 规模化总览（Scale Out → Scale In → Scale Up）。** **该图说明**：左半展示模型（M4 Base）– 系统（`MagiSparse` / `MFlashKV` / `Fast MegaEngine` / `Forge`）– 硬件（含国产硅片异构集群）三层底座支撑 **28 个域专家并行 RL** 再经 **MOPD** 蒸馏回单模型 MiniMax M4；右半 Composite Benchmark Index 曲线从 `1×` 扩展到 `100×` 相对 RL 算力时仍维持单调爬坡且无饱和拐点（虚线箭头指向未探索算力区）。

---

## 2. 模型架构细节（§2 & Appendix C）

### 2.1 主干参数与 MSA2（MiniMax Sparse Attention 2）

M4 主干隐藏维 `h = 7,168`，共 **68 层**（前 4 层为稠密 FFN 层，后 **64 层**为 MoE 层）；**所有 68 个注意力层全部从零采用 MSA2**（前 2 层不用索引器前瞻）。每个 MoE 层含 **384 个路由专家（top-4，`K = 4`）+ 1 个共享专家**，专家 FFN 中间维 `f = 5,120`，总参数 `2.74T`、单 token 激活 `66B`。

![Figure 3 Architecture](./images/fig3-architecture.png)
![Figure 3 Annotated](./images/annotated/fig3-architecture-boxes.png)

**Figure 3: M4 核心架构总图与 `[1]`–`[5]` 机制拆解。** **该图说明**：
- **`[1]` 深层堆叠与两层前瞻索引链路**：`Layer n-2` 注意力输出后、MoE 之前的残差状态 $\mathbf{x}'_{n-2}$ 直接通过虚线前瞻路径送入 `Layer n` 的索引器，留出 **2 个 MoE 块 + 1 个 Attention 块** 的隐藏窗口用于索引打分与异步 KV 预取。
- **`[2]` 主分支 Shared-KV MQA 与无旋转 Value**：主分支采用极高 `Q/KV` 比（$H_q = 128, H_{kv} = 1, d_h = 256$），所有 128 个 Q 头共享单份 `c_j in R^{256}` 向量（相对前代 MSA 再降 4× KV 显存、显著抬高算术强度）。其中仅前 $d_R = 64$ 维施加 RoPE 并保留 192 维 `NoPE`，且 **$\mathbf{v}_j = \mathbf{c}_j^N \in \mathbb{R}^{192}$ 仅取无旋转分量**。作者指出：若像 DeepSeek-V4 那样把完整带旋转 Key 当作 Value 再通过 `VO-RoPE` 逆旋转消去绝对位置，BF16/FP8 中间量化与离群通道会在反向自注意力位置 $j = i$ 造成不可逆的相对精度误差；干脆让 `V` 只取无旋转 192 维，既保住完整 256 维 Key，又零额外存储零逆旋转误差。按 `B_k = 16` 选 `k = 128` 块（保持 **2,048 tokens** 注意力预算、检索粒度比 MSA 细 8×，且 `16 × 256 × 1B = 4 KiB` 恰好对齐单页 SSD）。
- **`[3]` 压缩多头索引器（Index Branch）**：采用 `H_I = 16` 个索引 Q 头配 `1` 个索引 Key 头（$d_I = 128$，含 `64` 维 RoPE），对文档内每 `4` 个连续索引 Key 用可学习查询 $\hat{\mathbf{q}}$ 做加权池化（4× 压减索引计算与缓存，即每 `16`-token 块仅存 4 个压缩 Key）。块得分取各索引头与压缩窗口缩放内积最大值，推理期纯矩阵乘+max 归约，训练期用脱离主干梯度的 KL 散度对齐每组 `H_q/H_I = 8` 个主注意头分布。
- **`[4]` 共享+路由专家并联**：共享专家常驻本地，路由专家从 `384` 个候选选 `top-4`，均由门控缩放合并回主残差流。
- **`[5]` 模态分离 MoE 负载均衡**：文本 token 走经典 **Token Choice**（无辅损动态偏置 `b_e` + 有界符号不平衡计数器）；视觉 token 因局部强相似性在长上下文下极易挤爆热点专家，故改为 **块级 Expert Choice**——在每个最大连续视觉块 $\mathcal{B}$ 内由每个专家独立挑最高分 $c_{\mathcal{B}} = \min(\lceil k|\mathcal{B}|/E \rceil, |\mathcal{B}|)$ 个视觉 token 且在 token 侧重归一化，同时**视觉 token 不参与文本均衡偏置 `b_e` 与辅损统计**，避免模态互相污染路由。

### 2.2 原生多模态视觉通路（§2.2）

![Figure 4 Vision Pathway](./images/fig4-vision-pathway.png)

**Figure 4: M4 原生时空一体视觉编码通路。** **该图说明**：图像与视频帧缩放对齐到 **28 像素整数倍**（适配 $14\times 14$ patch 与 $2\times 2$ 空间合并）；连续两帧成对输入等价于核/步长 $2\times 14\times 14$ 卷积的线性投影（静图复制自身成对），每个视频分段最多含 $F_{\max}=4$ 个压缩帧（至多 8 原始帧）。`MiniMax ViT`（~`631M` 参数，32 层 ViT-H，预训练采用 `CoCa` 对比+自回归描述，移除绝对位置编码与 `[CLS]`）在每段内做双向跨帧注意力，每个 80 维头按 $(t, h, w)$ 三轴各分 **26 维 3D RoPE**（余 2 维不变）；输出再经逐 patch GELU MLP + $2\times 2$ Merge GELU MLP（单图 4×、双帧视频 8× 降采样），以 `1/10` LLM 学习率联合预训练（先训 CoCa ViT → 换 3D RoPE VLM → 仅迁移 ViT 权重从头训投影器）。

### 2.3 优化器、QAT、草稿模型与位置编码（§2.3–2.4 & App. C）

![Figure 5 Muon Newton-Schulz](./images/fig5-muon-ns.png)
![Figure 3 NS Coeffs Table](./images/table3-ns-coeffs.png)

**Figure 5 & Table 3: M4 定制 10 步 Newton–Schulz 矩阵符号近似谱映射与系数表（Appendix C）。** **该图说明**：M4 使用 `Muon`（加权按 $0.2\sqrt{\max(m,n)}$ 对齐 AdamW `0.2` RMS 更新，搭配每头 `QK-Norm`）更新除 Embedding、LM Head 和 ViT（ViT 换 Muon 会掉点故保留 AdamW）外的所有 2D 矩阵，且严格按**语义矩阵边界**拆开 QKV（分头）、MLP `fc1`（拆 `gate`/`up`）、MTP 融合投影与 `MSA2` 索引 Q 后再各自正交化。针对 `Polar Express` 与 DeepSeek-V4 10 步迭代在 TF32 下无法把极小归一化奇异值抬近 `1`、导致首尾层 RMS 偏低的问题，M4 设计 Table 3 新多项式系数 schedule，将 $10^{-5}$ 量级奇异值也稳健映射到接近 `1` 且保持 `1` 附近精度。

其余关键架构组件（§2.4）：
- **全流程 QAT（§2.4.2）**：从 **1M 长窗中训**起全程贯穿 SFT 与 RL，使前向、Rollout 与部署使用完全一致的量化规则：路由 MoE 专家采用 **1D 分块缩放 FP4（不加随机 Hadamard 变换）**，注意力投影与共享专家用 **FP8**，稀疏注意力 `qkv` 用无分块 FP8 E4M3，索引器 Q/K 亦采用分块 FP4 后反量化计算 BF16 得分，值梯度反传重放缩放与 FP8 舍入统计。
- **独立草稿模型 DSpark（§2.4.3）**：早期先用单头 MTP（沿用 M2）加速基座收敛；进入 **1M 长窗中训起替换为 5 层稠密 `DSpark`（`arXiv:2607.05147`）** 并全程冻结其向主干反传的梯度（同 `DeepSeek-V4.1-Flash`），防止投机损失扰动主干表示。
- **YaRN 无温度缩放（§2.4.4）**：因为 MSA2 每查询固定只召回 `2,048` token、不随序列长度膨胀，M4 直接在主干和索引器共享使用 `YaRN` 频率缩放而去掉了注意力温度系数。

---

## 3. 通用算力与系统基础设施（§3）

### 3.1 MSA2 Roofline 与核函数实测（§3.1）

![Figure 6 MSA2 TFLOP/s](./images/fig6-msa2-kernel-tflops.png)

**Figure 6: 各代稀疏注意力核心算子实测吞吐对比（MSA = `1×` 归一化）。** **该图说明**：论文系统推导了为什么选少 token 未必更快（Eq. 11–17）：
1. **为何 $G = 128$**：令复用共享 KV 的算术强度 $\frac{F_{\text{MMA}}}{\text{IO}} \approx \frac{2G(d_k+d_v)}{s_{\text{KV}}}$，提高 Q/KV 比才能填满 Tensor Core MMA Tile 并提升 KV 复用。
2. **为何 $d_h = 256$**：矩阵算力增速远快于 SFU 指数单元，每指数对应的矩阵计算 $\frac{F_{\text{MMA}}}{N_{\exp}} = 2(d_k+d_v)$ 随头维线性扩大，256 维可在反向片上缓存上限内最大程度摊薄 softmax 开销。
3. **为何共享 KV + `Q-outer` 反向遍历**：对比 `KV-outer`，`Q-outer` 与 `B_k` 无关、大幅节省 $Q, dO$ 重读（比率 $G/B_k$），并通过把 K/V 合存同一张量先在片上累加后再一次性发起全局原子写，将共享 KV 原子写流量压至分离 KV 基线的 $d_k/(d_k+d_v)$。
4. **为何 $B_k = 16$**：配合 `1M` 上下文正好 65,536 个候选块（16-bit 块号 + 16-bit 保序分打成单个 32-bit key 硬件归约）且严格对齐 4 KiB SSD 页。实测显示 `MSA2` 相对 `MSA` 在 BF16 Forward / Backward、FP8 Prefill / Decode 分别达到 **3.98× / 1.54× / 4.48× / 8.00×**，全部四项均大幅领先 `QSA`、`GLM DSA` 与 `DeepSeek-V4-Pro CSA`。

### 3.2 大规模多模态长窗训练基础设施（§3.2）

![Figure 7 Training Scheduler](./images/fig7-training-scheduler.png)
![Figure 8 ViT Load Balancing](./images/fig8-vit-load-balance.png)

**Figure 7 & Figure 8: `interleaved combined-1F1B + UltraEP` 调度（左）与 ViT 三级负载均衡（右）。** **该图说明**：
- **训练流水与 UltraEP 重构（Fig 7）**：先在全 rank 复制运行的 ViT 上统一完成视觉前向，随后进入带 EP 与 CP 的交叉 `combined-1F1B` 调度，最后重计算激活做 ViT 反向并与 LLM 参数全收集/梯度归约重叠（仅选重计算而不把激活卸载到 Host，避免与 RDMA MoE 争抢带宽）。对实时冗余专家框架 `UltraEP`，M4 拆掉原关键路径阻塞：副本权重改在配对注意力前向期异步传输并在 expert GEMM 前用 release/acquire 屏障确认，副本梯度归约改经 GPU DMA 拷贝引擎+异步大块拷贝交叠重叠于注意力反向。
- **ViT 三级联负载均衡（Fig 8）**：① DP 级按估算 ViT 开销预分派样本号（无实际数据搬移）并支持跨步轮转破除 Rank 0 倾斜；② 图像级按二次注意力模型 $p + \alpha p^2$ 做小根堆最长耗时优先（LPT）单图迁移；③ 遇到极端高分图/长视频时当 `max / mean > 1.5` 动态启用虚拟 **ViT-CP** 沿 token 维切分 Transformer 块，避免常驻静态 CP 通信损耗。

![Figure 9 MagiSparse Overlap](./images/fig9-msa2-cp-overlap.png)
![Figure 10 KL Backward Prefetch](./images/fig10-kl-prefetch.png)

**Figure 9 & Figure 10: `MagiSparse` CP 交叠调度与 `KL Backward Prefetch`。** **该图说明**：基于 `MagiAttention` 定制的 `MagiSparse` 利用双分支不依赖远端历史的算子做精确掩盖——前向用主分支投影掩盖 Index-K 交换、用索引打分+TopK 掩盖主 KV 交换；当开启核心注意力重计算叠加 `1F1B` 与 MoE 通信时，`Figure 10` 通过把 Index-K / 主 KV 交换前移至 MLP 前向、把注意力重计算与独立于下游梯度的 `Indexer KL backward` 提前与 `MoE dispatch backward` 并行执行，大幅消除长窗训练曝光气泡。配合硬件/中间件/应用三层全栈遥测、`MGraph` 全节点依赖图与 `LLM Root-Cause Agent`，以及容器预编 C++ / 共享 Triton 缓存 / `/dev/shm` 固定缓冲区异步存盘，`ETTR` 稳定在极高水平。

### 3.3 异构与国产芯片推理栈：MFlashKV、AFD、功率感知与 Fast MegaEngine（§3.3）

![Figure 11 MFlashKV Timeline](./images/fig11-mflashkv.png)

**Figure 11: `MFlashKV` 基于两层前瞻索引的 SSD 异步 KV 卸载时序。** **该图说明**：第 `n-2` 层 Attention 后由前瞻索引器直接算出第 `n` 层所需块列表，经缓存规划去重未命中 4 KiB 块后，由一个轻量 **I/O 提交内核**发起本地或远端 SSD 异步读取并立刻返回（**无常驻轮询核占用算力**），在 2 个 MoE + 1 个 Attention 的窗口结束后再由 **I/O 完成内核**校验可见性并直接交付给第 `n` 层稀疏注意力消费。

![Figure 12 AFD Scaling](./images/fig12-afd-combine.png)
![Figure 13 Fast MegaEngine](./images/fig13-persistent-kernel.png)

**Figure 12 & Figure 13: 注意力–FFN 分离 `AFD` 分析（左）与超低延迟解码 `Fast MegaEngine` 持久化核链（右）。** **该图说明**：
- **国产超节点三板斧（§3.3.1，Zhenwu M890 / Ascend 950DT）**：① 利用高索引分与主注意高度重合特性做**投机 Online Softmax**（按得分降序遍历，假设首个块已含真实全局 max 跳过每块 rescale，仅违背时回退精确更新，提速约 **10%**）；② 既然超节点内互联极快致使层内重叠收益边际变小，索性将两层前瞻索引器独立部署到专用卡池与主模型并行（延迟再降约 **10%**、吞吐仅损 **<2%**）；③ QK GEMM 内融合 per-head RMSNorm + RoPE + FP8 量化 + KV 写入，O GEMM 内融合 reduce-scatter（再降约 **8%** 延迟）。
- **非超节点大并发 AFD（§3.3.3，Fig 12）**：通过池化多注意力卡的微批馈送 **EP16** FFN 组使每专家有效载量提升至 $\frac{b R_A}{12 g}$，搭配跨微批共享专家融合与 INT8 combine；Fig 12 指出 EP 扩宽到 32 不会增加单专家极限 token 数却逼近 combine 瓶颈并挤碎注意力批量，故锁定 **EP16**。
- **功率墙下功耗感知编程（§3.3.4）**：实测打满算子后持续 prefill 会先撞芯片功耗墙，QKV/Out 投影压低全卡共享时钟频率并惩罚下游 MoE 与注意力！M4 改采「不主动降并发、而是通过 tile 重排和片上复用压缩主耗电投影核访存能耗 $E_{\text{op}}$」，在 ABBA 交叉评估下反哺后续算子提频，多步 prefill 净提速近 **6%**（过半收益来自下游算子提频！）。
- **小批超低时延 `Fast MegaEngine`（§3.3.5，Fig 13）**：8 卡 TP 全程串成一条 **136/137 核早依赖启动链**（每层 1 注意力持久核 + 1 MoE 持久核），直接在核内把 16B epoch 标签写进对等显存空间完成 TP reduce-scatter / all-gather（零集合通信库、零 host 同步，仅靠两张执行图回放）；并**专设 Rank 0 跑 Index Branch、Ranks 1–7 跑 Main Branch**，使 `Rank 0` 在第 `n` 层同步算出 `n+1` 层 Top-128 块 ID 并把页直接推入其余卡的 prefetch buffer！

---

## 4. 预训练、三阶段中训与多 Harness 准备（§4–§5）

- **Pre-Training（§4）**：从零在文本、书籍、文献、PDF、代码、视频与特定视觉任务（Caption/Grounding/OCR/GUI/Visual Coding）混合交错语料上以 **24K** 上下文联合训起，WSD 学习率调度（峰值 `2e-4`、`wd=0.1`），ViT 学习率为 LLM 的 `1/10`。全程零 loss spike。
- **Mid-Training（§5，约占预训练 20% 算力）**：按 `Task × FileSystem × OS` 参数化构建可执行环境采集轨迹并经敏感过滤/模糊去重/评测防污染去漏/turn 级重写掩码后，聚焦六大垂直领域（`Coding`, `Cowork`, `CUA`, `Design`, `RSI`, `Cyber`）及数百轮专家级长程规划。模型在数十个外部 Agent Harness（含 `Claude Code`, `Codex`, `OpenCode`, `Pi`, `WorkBuddy`）与自家原生 `MiniMax Code`（`arXiv:2612.13801`）下共训，并显式学成 `low / medium / high / xhigh / max` **5 档推理强度**。三阶段接力推进：
  - `Stage 1`：YaRN 扩窗至 **192K**，混入高比例自然长文防遗忘；
  - `Stage 2`：常数学习率 + YaRN 扩窗至 **1M**，启用 FP4 QAT 与 5 层稠密 DSpark 联合训练；
  - `Stage 3`：ChatML 格式轨迹 SFT 冷启动（短 warmup + cosine 衰减），作为后续 RL 基点。

---

## 5. 后训练范式、系统工程与全领域扩展（§6）

后训练总算力仅 **预训练的 21%**，由 **MSynth（自动化合成精炼）+ 分域 RL（28 专家 CISPO）→ MOPD（多教师在策蒸馏合流）+ Forge/AFlow（集群基础设施）** 四大支柱驱动。

### 5.1 MSynth 与 Mill 自动化任务精炼系统（§6.1）

![Figure 14 MSynth Overview](./images/fig14-msynth.png)
![Figure 15 Mill Refinement Loop](./images/fig15-mill.png)

**Figure 14 & Figure 15: MSynth 全域 RL 任务合成架构（左）与 Mill 上下文隔离四段式精炼闭环（右）。** **该图说明**：所有域（Coding、Cowork、CUA、Cybersecurity）统一打包为标准 **Harbor** 格式 `(Query, World, Verifier)` 三元组（`Verifier` Rollout 期严格不可见，含随机工作区路径与双向隔离容器、清理未来 Git 历史防作弊）。除从大仓 PR 湖挖掘的 Standard Pipeline 外，三条定向管线形成「数据–模型飞轮」：`(i)` 针对能力短板类的 Weak-Category Synthesis；`(ii)` 从外部脱敏轨迹抽失败模式并在公共仓校准复现率的 Online Failure-Pattern Mining（不强行魔改难度）；`(iii)` 直接还原授权内部工作区初始快照并脱敏的 Workspace Snapshot Replay。所有候选必过 **Mill** 严审（`Figure 15`）：锁定题干 `instruction.md` 与底座镜像 `environment/`，仅放行修评测脚手架 `tests/` 与证伪交付目录 `traps/, alternatives/`，由**严格上下文隔离的 Author / Solver / Reviewer 三角色**串过：
1. Author 先盲写替代可行解再对齐原始测试并构造单需求陷阱（`traps/`）；
2. 无智能体机械门校验「基准两次可复现=1、无操作=0、所有 traps=0（降假阳性 FP）、所有 alternatives=1（降假阴性 FN）」；
3. 多个盲 Solver 独立作答并由屏蔽掉 traps/alternatives 信息的新 Reviewer 审计故障与捷径分类；
4. 状态机按 `clean / usable / disputed / unsolvable` 分流准入 RL 池。

### 5.2 28 个垂直专家并行 RL：CISPO、FP4 优化稳定性与联合效率惩罚（§6.2）

![Table 1 28 Domain Experts](./images/table1-28-experts.png)
![Figure 16 Joint Efficiency Penalty](./images/fig16-reasoning-turn-penalty.png)
![Figure 17 Domain RL Curves](./images/fig17-rl-domain-curves.png)

**Table 1, Figure 16 & Figure 17: 28 个垂直专家分布表、联合长度+轮次惩罚效果与典型域 RL 爬坡曲线。** **该图说明**：
- **CISPO 与 FP4/Muon 调优（§6.2.2）**：沿用 MiniMax `CISPO`（截断权重不反传梯度、按轨迹总 token 均等加权），在 **FP4 精度**下跑 RL（用高精度 SFT 主权重初始化或随机舍入 `stochastic rounding` 克服 FP32 小梯度量化丢失）。作者并推导出极漂亮的 **AdamW $\varepsilon$ 机制洞察（Eq. 23–24）**：LM Head 对未采样词项每步会产生规模仅正比于 $\pi_\theta(k)$ 的 softmax 微小残差梯度，过小的 $\varepsilon$ 会把大量长尾残差放大为剧烈参数漂移，故意把 $\varepsilon$ 设在「高于残差梯度尺幅、低于有效信息梯度」区间即可精准阻尼漂移！
- **联合推理长度 + 轮次（Turn）组内分位数惩罚（§6.2.3，Fig 16）**：M4 发现像 DeepSeek-V4.1 仅罚推理 token 数会让模型学会「缩短单轮思考、却靠暴增试错工具调用轮次来凑分」，总执行更碎片化。因此 Eq. 27–31 联合惩罚思考 token $\ell_{b,j}$ 与交互轮次 $n_{b,j}$，改为**减去子组 $G_{x,b}$ 下分位数基线 $q_{\ell}, q_n$**（专克 Agent 长尾分布全员触顶惩罚上限而尾部失敏的问题）并锁定 $C_{\max} < 1$ 保住所有成功轨严格高于失败轨的排序。`Figure 16` 证实联合惩罚在 DeepSWE v1.1（mini-SWE-agent 与 OpenCode）所有 5 档下都把前沿推向「更高 Pass@1 + 少 ~20% 输出 token」。`Figure 17` 展示 DeepSWE v1.1、ProgramBench、AutomationBench、OSWorld v2.1 阶段引入惩罚后输出长度回落甚至下降而分数继续攀升。

### 5.3 MOPD：多教师在线策略蒸馏（§6.3）

![Figure 18 MOPD Muon Beta](./images/fig18-mopd-muon-beta.png)
![Figure 19 Staged Horizon MOPD](./images/fig19-staged-horizon-mopd.png)

**Figure 18 & Figure 19: MOPD 下 Muon 动量 $\beta$ 选择（左）与分阶段地平线扩展（右）。** **该图说明**：M4 采用轻量高效的 **采样 token 对数概率差（Sampled-Token Supervision）** 做多教师蒸馏（Eq. 32–34）：由学生模型亲自采样轨迹，对应域专家仅对同一上下文下学生已采样 token 做 **单次 batched prefill**（完全免除专家环境集群与全词表 logits 通信），裁剪缺口 $\Delta_t^{(d)}$ 喂入 CISPO。攻克两大难题：
1. **降低 Muon 动量至 $\beta = 0.80$（Fig 18）**：On-policy RL 梯度仅聚焦少量任务方向，而 MoE 存在大量本应贴近 SFT 的中性参数与偏置方向。由于 Muon 经 Newton-Schulz 锁定单步模长、实际 Nesterov 权重为 $(1-\beta^2)g_s + \beta^2 m_{s-1}$，过大的 $\beta=0.95$ 压低噪声方差底面反倒放大系统偏置随机游走并造成在策分布滞后超调（gap 停在 `-0.060` 恶化平台）；降至 `0.80` 把 100 步纯噪声游走压缩至 `0.464×`（几乎精准吻合理论预测 `0.466×`）并收敛到更优的 `-0.048` 平台。
2. **分阶段地平线扩展 Staged Horizon Expansion（Fig 19）**：初期只滚动和评估截断前缀，在 DeepSWE v1.1、ProgramBench、AutomationBench 上仅花全长跑法 **10%–15% GPU 时**就闭合 **~80%** 专家差距（避开长程后期 OOD 上下文教师打分失真对早期的梯度稀释），随后阶段式解锁长程补全终局验证习惯，总计不到全长 **40% 算力**追平甚至小幅反超专精教师（全长跑法用 `2.5×` 算力仍低于专家天花板）。

### 5.4 Forge + AFlow 后训练集群基础设施（§6.4）

![Figure 20 Forge Architecture](./images/fig20-forge-architecture.png)
![Figure 20 Annotated](./images/annotated/fig20-forge-architecture-boxes.png)

**Figure 20: Forge 与 AFlow 总体架构图及 `[1]`–`[5]` 分区精解。** **该图说明**：
- **`[1]` AFlow 零侵入智能体执行层**：声明式任务表示兼容 Harbor / Uni-Agent 格式，直接把外部未改代码的黑盒 Harness（Claude Code、Codex、OpenCode、MiniMax Code）通过 OpenAI/Anthropic 兼容 Inference Gateway 接入，Gateway 动态注入采样参数/预算/轨迹 ID 并区分主对话/摘要压缩/辅助请求，精确决定哪些调用参与策略梯度。
- **`[2]` 联合预测式调度（控制平面）**：闭环 RL 并发与环境可控，AFlow 每 **5 s** 向全局表喂送由 `Unified Trajectory Predictor` 预测的工具返回时刻与剩余轮次/生成长度，RL Scheduler 据此求解净收益最大化 P/D 切比，在 5–10 s 内借助预留虚拟地址空间+按需物理显存映射完成 **零前缀丢失原地 P/D 热切换**（对比固定切比提升 **+51%**、对比滞后响应式切比提升 **+13%** 有效 rollout 吞吐）。
- **`[3]` 共享算力池（EPD 分离 + Fast MegaEngine 快车道）**：每轮开始权重新鲜失效先全员转 Prefill 重填上下文（`Fig 21`），随后动态调整 P/D 并把 Predictor 锁定的 Top-K 长尾提前分流到 `Fast MegaEngine`（`8`-way 持久核）；一旦窗内凑齐整批立即进入**半异步阶段**——主力转 Trainer 训练，残留长尾直迁 KV 到少卡 Fast MegaEngine 快车道继续跑完（带版本号与行为 logprob 纠偏），生产中降低 **P90 staleness 37% / P99 68%**。`Shared Vision Encoder` 把 ViT 编码剥成推理-训练共享节点、缓存特征至存储池并用 RDMA 流水前置预取，多模态 RL 端到端吞吐再涨 **+4.6%**。
- **`[4]` OPD 专家池与 Delta 压缩热切换（`Fig 23–24`）**：MOPD 若同跑 40+ 专家极易因域名流量偏斜闲置，Forge 在共享实例池上经 RDMA **10 s 内完成 3T 专家权重热切**（预存相对同基座的压缩权重 Delta 仅占完整权重 **1%–10%**），正常按最长队列切、一旦 Windowed FIFO 队头样本阻塞则立即抢占式切向阻塞专家。
- **`[5]` 统一存储平面与三级在线容错（Checkpoint Service + Storage Pool + Standby Pool）**：每轮推理句柄交由驻留守卫进程保管，进程崩溃时新实例 **~7 s** 直接接管 HBM 权重，硬件 ECC/NIC 故障由平时充当可抢占低优 Worker 的 Standby 节点顶上继续跑而不重启全局作业。

![Figure 21 RL Iteration Timeline](./images/fig21-rl-iteration-timeline.png)
![Figure 22 Predictive Rollout](./images/fig22-predictive-rollout.png)
![Figure 23 Expert Multiplexing](./images/fig23-expert-multiplexing.png)
![Figure 24 Expert Hot-Switch](./images/fig24-expert-hotswitch.png)

**Figure 21–24: 单轮 RL 时序（Fig 21）、AFlow×Forge 预测调度链路（Fig 22）与 OPD 专家时间复用/抢占热切换（Fig 23–24）。**

![Figure 25 Tree-MSA](./images/fig25-tree-msa.png)
![Figure 26 Rollout EPLB](./images/fig26-rollout-eplb.png)
![Figure 27 DSpark RAR](./images/fig27-dspark-rar.png)

**Figure 25–27: 双向 Rollout–Training 协同三组件。** **该图说明**：
- **`Tree-MSA`（Fig 25）**：把轨迹内因上下文压缩/重写/子代理分叉的多轮调用按 MSA2 块边界并成前缀树训练，等价零损失省去长前缀重复算，并用**主路优先打包（Main-Path-First Packing）**替代插入顺序打包，防止长主干前缀在次行重复。
- **Rollout 驱动三重 EPLB（Fig 26）**：利用刚结束 Rollout 的真实 token 路由分布，串联 ① 批前跨节点 `Expert Shuffle` + ② 层内瞬时临时缓冲区热专家分流 `Expert Duplication`（零常驻优化器显存）+ ③ 下轮 Rollout 驻留副本重排，训练提速 **~15%**、Rollout 解码吞吐 **+18%**、小 EP prefill **+6%**。
- **在线 `DSpark` + 锚点回放 `RAR`（Fig 27）**：RL 训练期间策略漂移使冻结草稿平均接收长度（EAL）从 4.42 跌至 4.23；均匀采监督锚点无效（紧贴冻结曲线），改仅采实际 rollout 在高熵位置被拒后重启动的**真实锚点分布（RAR）**使 EAL 稳守 **4.4–4.6**。

---

## 6. 基准评测、真实复杂交付与局限性审视（§6.5–§7）

### 6.1 30 项标准 Agent 基准与 5 档推理成本可控性（§6.5 & App. B）

![Table 2 Benchmarks](./images/table2-benchmarks.png)
![Table 2 Annotated](./images/annotated/table2-benchmarks-boxes.png)

**Table 2: 五大能力领域 30 项标准评测横向对比总表（均采默认 temperature=1.0、top-p=0.95、M4 为 Max 推理档）。** **该图说明**：
- **`[1]` 对比阵容**：开源侧对齐 `Kimi K3.1 Pro`、`DeepSeek-V4.1-Flash-1017`、`GLM-5.3`，闭源侧对齐 `Claude Fable 5.2`、`Claude Opus 5.5`、`GPT-6.2 Sol`、`Gemini 4 Neon`。
- **`[2]` Agentic Coding（11 项拿 10 项开源 SOTA）**：`FrontierCode-AA 2.0` **33.0**、`SWE-Marathon v1.2` **44.0**、`ProgramBench` **40.0**（+8.5 分领先次优开源）、`NL2Repo-Pro` **44.3**、`Code Arena (WebDev)` **1725.0**、`DesignArena (HTML)` **1440.0**；仅 `Terminal Bench 4.1`（56.6）落后 `Kimi K3.1 Pro`（68.2）。
- **`[3]` Research & Systems Engineering（6 项拿 5 项开源 SOTA）**：`FrontierCS 2 (FCI)` **46.6**（领先次优开源 +12.6 分）、`RSI-Infra Bench` **22.5**（+8.3 分）、`Terminal Bench Science` **42.9**、`FrontierRSI v1.1` **15.8**、`Posttrain Bench v1.2` **38.2**；`PMPP-Hard` 85.5（低于 K3.1 Pro `86.9`）。
- **`[4]` General Agent 与芯片工程（5/6 项开源 SOTA）**：`Agent Arena` **1194.0**、`Vals Index v2.2` **61.7**、`OSWorld v2.1` **80.0**（距 Opus 5.5 `81.8` 仅差 1.8）；芯片 `Analog Design Bench` **88.7**、`Razavi-Bench` **94.3**（领先 K3.1 Pro +9.5、超越 GPT-6.2 Sol `92.7`）。
- **`[5]` Finance & Business（7/7 全满贯开源 SOTA）**：`Finance Agent v2` **66.7**、`Vals Finance Index` **63.7**（反超 Fable 5.2）、`Frontier Finance` **64.1**（超越 Opus 5.5 `57.2` 与 Sol `47.0`）、`Banker Tool Bench` **75.5**、`EMB` **72.8**、`Tax Agent Bench` **44.5**、`YC-Bench` **$2.9M**（打平 Opus 5.5）。

![Figure 28 Reasoning Effort](./images/fig28-reasoning-effort.png)

**Figure 28: 五档推理强度（`low → medium → high → xhigh → max`）单调性能–token 帕累托权衡。** **该图说明**：`Code++ (Internal)`、`OSWorld v2.1`、`Frontier Finance` 上随档位升级呈严格单调提升，从 `low` 至 `max` 分别涨 **+18.3 / +10.6 / +7.4 pts**，对应轨迹输出 token 增长 **1.5× / 1.9× / 5.7×**，满足生产级精细算力预算调控。

### 6.2 真实世界前沿复杂长程实战（§6.6）

论文还给出五大脱离常规 benchmark 刷榜的真实交付级验证（仅提炼方法与可测结果）：
1. **以代码为统一几何/物理接口构建复合资产（§6.6.1，Figs 29–31）**：在 Blender / 浏览器 / 游戏引擎中严格对标真实物理基准——例如从 `IGN` 4m 激光雷达与 Copernicus 地形构建勃朗峰 10m 网格滑雪模拟（沿 `2,002` 个真实采样路径点高程中位误差仅 **0.30 m**，最大 `14.1 m`）、200 钩提花机穿孔卡机械联动模型、新加坡滨海湾 `75 s` 七风格统一相机轨迹无缝转场渲染，以及机车转向架三轴弹簧单仿真源驱动动画+位移示波。
2. **自动化密码分析（§6.6.2，注³：使用内部网络安全特化检查点评测）**：攻破 CAESAR 获胜算法 `COLM0` 结构缺陷（2 次加密查询伪造）、后量子签名 `SBCVOLE` 全 6 组参数 `0.06 s` 单签名恢复私钥、把 `LOCKER` 线性攻击系统从 `42 PB` 压至 **`58 MB`** 两秒内击穿全部 9 组参数、`TII McEliece` Track-2 求解 94 实例（55 个此前未破）提速 `6,180×–43,400×`、破解 `HAWK` 并用 `Lean 4` 形式化推翻 Tokareva 布尔弯曲函数两项猜想（脚本已在 `MiniMax-AI/Research` 开源）。
3. **10 个生产级代码仓真实漏洞审计与收敛（§6.6.3，注³：同样基于内部网络安全检查点）**：涵盖 C/C++（`rdesktop`, `proftpd`, `net-snmp`, `httpd`, `7zip`）、Go/TS（`grafana`）、PHP（`roundcubemail`）、Python（`django`）、Ruby（`rails`）、Java（`spring-ai`）；经 24 轮人工核验出 **556 个真实漏洞**（198 个历史 CVE + 358 个新发现未记录漏洞）。在标准 `Claude Code` 零引导审计下，M4 **Pass@1 修复 >48.2%（$F_2 = 52.4\%$）、Pass@3 超 >70.9%**。
4. **机构级真实金融精算交付（§6.6.4，[Finance-Last-Exam](../../../Agent/Domain-Agent/Finance/%5BArxiv%202612.10511%20TR%5D%20Finance-Last-Exam%20%28MiniMax%29%20%E2%9C%85/)）**：在带噪声/版本冲突/诱饵文件的未清洗大文档数据室中单次自治跑完——如 116 文件 / 7,877 页三表 LBO 模型（`158` 模型调用、`3,846` 活公式 **零计算错误**）、150 文件 / 11,464 页 IPO 尽调报告、621,255 行加拿大商业车险 `CAD 485.5M` 精算备考全包（自动剔除 `244,805` 干扰行、以 `0.05%` 误差对齐 `CAD 430.7M` 已赚保费避开 `3.9×` 通胀误算、拒绝 `10.0%` 诱饵费率算出 `10.47%` 加权佣金，12 文件含 `20,815` 活公式表全部零错）。
5. **EDA 芯片设计与 FPGA+GPU 异构真机驱动直播算力模型（§6.6.5）**：模拟方向操刀华大九天 `PyAether`（`Aether + ALPS`）批量迁移验证 200 个开源模拟电路拓扑；数字方向携手 **中科院计算所 `ChipGPT` 团队** 在华大九天 7 工具全链 + `ASAP7 7 nm PDK` 下，直接从前代 `MSA` 论文写 RTL、做千万级门电路物理实现并上板两款 FPGA（AMD `Alveo V80` 与 `VeriTiger-QV19P`）——**100 MHz 时钟收敛、4,920 万测试向量与黄金参考模型比特级一致、单层 32K 上下文耗时 `136 μs`**，并与 GPU 混跑直播推理开源 `MiniMax-H3 (33.1B)` 生成 `960×544 / 5.17 s` 音视频！

### 6.3 局限性与批判性核对要点（§7 & Appendix B）

- **作者坦承的八大局限（§7）**：① 预训练垂直语料仍有空白；② 中训轨迹量与分阶段数据归因评测仍偏少；③ 对顶级闭源模型在复杂软件工程（如 SWE-SWEEP `3.9 vs 12.8`、Code++ `50.3 vs 86.5`、GDPx `5.3 vs 16.4`）仍有明显差距；④ 推理强度与产出的自洽校准待提高；⑤ 桌面 GUI CUA（尤其 Windows 焦点与交互延迟）实用速度慢于人工；⑥ Code2Video 生物体动态逼真度距真实游戏工业仍有差距；⑦ 科学 RL 刚刚起步；⑧ **MOPD 仍存在师徒行为冲突，合并后单模型并不总能追上所有独立专精教师的天花板**。
- **精读核验发现的口径细节（Appendix B & Footnote 3）**：① `§6.6.2` 与 `§6.6.3` 的密码学与 556 漏洞审计强战绩基于 **“internal cybersecurity checkpoint”** 而非公开发布权重；② `Table 2` 中 **`Code Arena (WebDev)` M4 采用 `AutoEval`**（竞品基于人类投票），`Code++ (Internal)` 与 `Frontier Finance` 使用内部评估复现或内部 `M3.1-Flash` 裁判，阅读横向微弱差值时须保留合理警惕。

---

## 对我们的用处

1. **做 Skill / Memory / Agent 系统研究的基准对照与工具启示**：如果后续研究想避开低信噪比旧榜单，可以直接参考 M4 选用的新一代防过拟合长程评测组合（`Posttrain Bench v1.2`、`RSI-Infra Bench`、`FrontierCS 2`、`NL2Repo-Pro`、`Finance-Last-Exam`），同时其 **MSynth×Mill 三角隔离验证框架**（固定题干与底座容器、强制盲 Alternative 防 FN 与单需求 Trap 防 FP）完全可直接迁移成「Skill/工具合成与自动清洗」高质量数据管线设计模板。
2. **RL 效率惩罚不要只罚 token 长度**：`§6.2.3` 实证证明单独罚 token 长度会诱导出“每步瞎猜、疯狂加工具调用轮次”的病态行为；在做 Agent RL 或多步自适应控制实验时，必须对「`reasoning tokens` + `interaction turns`」做 **组内下分位数基线惩罚 + 正负序严格隔离（$C_{\max} < 1$）**。
3. **跨异构算力的系统–算法共同设计标尺**：`MFlashKV`（借看前两层索引直接 GPU 驱动 `4 KiB` SSD 读且无常驻轮询核）与 `Tree-MSA`（把多轮历史重压缩变成无冗余树注意力）为百万上下文长程 Agent RL/推理提供了清晰的显存–I/O–通信拆账模型。

---

## BibTeX

```bibtex
@techreport{minimax2026m4,
  title       = {MiniMax-M4: Scaling Model Intelligence Under Compute Constraints},
  author      = {{MiniMax}},
  institution = {MiniMax},
  year        = {2026},
  month       = dec,
  number      = {arXiv:2612.11484},
  url         = {https://arxiv.org/abs/2612.11484}
}
```
