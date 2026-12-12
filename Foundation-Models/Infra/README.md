# Foundation-Models / Infra（底座算子内核、KV 服务调度、训推系统与压缩量化基础设施）

本目录收录**基础模型层的系统与效率基础设施（AI Systems & Inference Infra）**工作，涵盖算子内核与编译、推理服务与 KV 调度、大规模训练与 Agentic RL 基础设施、低比特量化压缩以及多模态视觉 Token 压缩五大正交子方向（共 **51 篇** = `8` Kernels-Compilation + `9` Serving-KV + `9` Training-RL-Infra + `6` Quantization + `19` Token-Compression，其中 **22 篇已完成精读 `✅`**）：

- **算子内核与智能体编译器（[`./Kernels-Compilation/`](./Kernels-Compilation/README.md)，8 篇，1 篇 `✅`）**：从 `FlashAttention-3`、`ThunderKittens`、`FlashInfer`、`ParallelKittens`、`CODA` 与百万窗线性注意力并行 `FlashQLA`，演进到编译器–Agent 共设计 `CAKE` 与全栈特化引擎工厂 [`µSmith ✅`](./Kernels-Compilation/%5BArxiv%202612.02898%5D%20muSmith%20%28NVIDIA-UToronto%29%20%E2%9C%85/)；
- **推理服务与 KV 缓存调度（[`./Serving-KV/`](./Serving-KV/README.md)，9 篇，1 篇 `✅`）**：从 `SGLang`、`Mooncake`、`MegaScale-Infer` 奠基，到突破多轮存储带宽墙 `DualPath`、跨数据中心 `PrfaaS`、混合缓存 `TideCache`、线上投机 `DSpark`、Harness 成本剖析 `Agency`，直至面向多分支/Compaction 生命周期的 [`Evolving Infra ✅`](./Serving-KV/%5BArxiv%202611.12304%5D%20Evolving-Infra%20%28GIT-UIUC-Berkeley-MIT%29%20%E2%9C%85/)；
- **大规模训练、异步 RL 与沙盒云（[`./Training-RL-Infra/`](./Training-RL-Infra/README.md)，9 篇，1 篇 `✅`）**：涵盖 `HybridFlow (veRL)`、`MegaScale-MoE`、`MegaScale-Omni`、`AReaL`、`Laminar`、`Full-Pipeline-FP8-RL`、`Prorsa`（RL 采样动态 PD）、`TideSand`（测量保真沙盒复用）与 DeepSeek 十万并发沙盒云 [`DSec ✅`](./Training-RL-Infra/%5BArxiv%202609.22978%5D%20DSec%20%28DeepSeek-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/)；
- **低比特量化与稀疏加速（[`./Quantization/`](./Quantization/README.md)，6 篇）**：涵盖扩散模型低秩吸收 `SVDQuant (Nunchaku)`、Paged 服务实证 `SAW-INT4`、`NVFP4` 二阶缩放精修 `H-Scale`、Agent 闭环自动量化 `QDA`、Vera Rubin 2:4 稀疏 FP4 `VR-SparseQuant` 与免校准 2-bit 格型 KV 压缩 `SealKV`；
- **多模态视觉 Token 压缩专题（[`./Token-Compression/`](./Token-Compression/README.md)，19 篇全精读 `✅`）**：集中归档视觉 Token 剪枝、融合与缓存压缩论文、综述（`arXiv:2507.20198` `✅⭐`）及横向实验对比。

> **三层 Infra 边界**：通用大模型算子、并行训练框架、服务端调度、量化与视觉 Token 压缩归本目录；**异步 Agent 动作层投机调度与写边界事务**（如 `HybridSpec-CUA` / `CommitJIT`）保留在 [Agent/Tool-Use](../../Agent/Tool-Use/)；**具身策略分布式 RL 系统**（如 `RLinf`）与**实时动作流异步推理（RTC）**分别保留在 [Embodied-AI/VLA-WM](../../Embodied-AI/VLA-WM/%5BarXiv%202509.15965%5D%20RLinf%20%28%E6%B8%85%E5%8D%8E-%E5%8C%97%E5%A4%A7-Berkeley%29%20%E2%9C%85%E2%AD%90/) 与 [Embodied-AI/VLA-RTC](../../Embodied-AI/VLA-RTC/)（含 [RTC](../../Embodied-AI/VLA-RTC/%5BNeurIPS%202025%5D%20RTC%20%28PI-Berkeley%29%20%E2%9C%85%E2%AD%90/)、[VLASH](../../Embodied-AI/VLA-RTC/%5BArxiv%202512.01031%5D%20VLASH%20%28MIT-NVIDIA%29%20%E2%9C%85%E2%AD%90/)）。

---

## 1. Kernels & Compilation（[`./Kernels-Compilation/`](./Kernels-Compilation/README.md)，8 篇，1 篇 `✅`）

| 标题 | 发布 / 会议 | 机构 | 核心机制 / 系统收益 | 状态 |
|---|---|---|---|---|
| [µSmith](./Kernels-Compilation/%5BArxiv%202612.02898%5D%20muSmith%20%28NVIDIA-UToronto%29%20%E2%9C%85/) | arXiv 2612.02898 (2026-12) | **NVIDIA** / **UToronto** | **Agentic 特化推理引擎工厂**：源码级 Graph IR + PDL/Lamport 重叠 + 零宿主同步 CUDA Graph；GB300 同交互吞吐最高 **16.0×**、单用户 **1.42×–1.70×** | **精读 `✅`** |
| [CAKE](./Kernels-Compilation/%5BArxiv%202608.12629%5D%20CAKE%20%28NVIDIA-CMU%29/) | arXiv 2608.12629 (2026-08) | **NVIDIA** / **CMU** | **Compiler–Agent Co-Design**：Typed `Cake IR` + 静态硬件契约验证；B200 `FlashMLA` **1.144×**、`KDA` **2.05×** | 基础收录 |
| [FlashQLA](./Kernels-Compilation/%5BArxiv%202611.32039%5D%20FlashQLA%20%28%E9%98%BF%E9%87%8CQwen%29/) | arXiv 2611.32039 (2026-11) | **Alibaba Qwen** | **Gated DeltaNet 百万窗序列并行**（已开源）：Dual CP + Auto CP，8 卡 1M 窗较 FLA KCP 提速 **4.8×** | 基础收录 |
| [CODA](./Kernels-Compilation/%5BArxiv%202605.19269%5D%20CODA%20%28MIT-Princeton%29/) | arXiv 2605.19269 (2026-05) | **MIT** / **Princeton** / Together / Meta | **GEMM-Epilogue 代数重写**（已开源）：固定主循环 + 4 类受限 Epilogue 原语，片上融合 RMSNorm/SwiGLU/RoPE | 基础收录 |
| [ParallelKittens](./Kernels-Compilation/%5BMLSys%202026%5D%20ParallelKittens%20%28Stanford%29/) | MLSys 2026 (`2511.13940`) | **Stanford** | **多 GPU 计算—通信融合 DSL**（已开源）：8 原语 + `<50` 行实现 TP/SP/EP；8×H100 SP 提速 **4.08×** | 基础收录 |
| [FlashInfer](./Kernels-Compilation/%5BMLSys%202025%5D%20FlashInfer%20%28UW-CMU-NVIDIA%29/) | MLSys 2025 (`2501.01005`) | **UW** / **NVIDIA** / **CMU** | **Block-Sparse 注意力推理引擎**（已开源）：统一 Paged/Radix/Tree KV + CUDA Graph 调度，SGLang ITL **-29%–69%** | 基础收录 |
| [ThunderKittens](./Kernels-Compilation/%5BICLR%202025%5D%20ThunderKittens%20%28Stanford%29/) | ICLR 2025 (`2410.20399`) | **Stanford** | **轻量 16×16 Tile 内核 DSL**（已开源）：LCSF 异步模板；反向胜 FA-3 **10%–40%**、SSM **8×**、线性注意力 **14×** | 基础收录 |
| [FlashAttention-3](./Kernels-Compilation/%5BNeurIPS%202024%5D%20FlashAttention-3%20%28Colfax-NVIDIA-Together%29/) | NeurIPS 2024 (`2407.08608`) | Colfax / Meta / **NVIDIA** / **Princeton** / Together | **Hopper 异步精确注意力**（已开源）：TMA/WGMMA + GEMM-Softmax 交错 + 块级 FP8；H100 FP16 **740 TFLOPs/s** | 基础收录 |

---

## 2. Serving & KV-Cache（[`./Serving-KV/`](./Serving-KV/README.md)，9 篇，1 篇 `✅`）

| 标题 | 发布 / 会议 | 机构 | 核心机制 / 系统收益 | 状态 |
|---|---|---|---|---|
| [Evolving Infra](./Serving-KV/%5BArxiv%202611.12304%5D%20Evolving-Infra%20%28GIT-UIUC-Berkeley-MIT%29%20%E2%9C%85/) | arXiv 2611.12304 (2026-11) | GaTech / UIUC / **UC Berkeley** / **NVIDIA** / **OpenAI** / **MIT** | **Agent 自适应动态 PD 服务**（已开源）：**6.2 s** 对称切相 + 在线 NNLS 模型 + 分支引用计数淘汰；较 Dynamo 吞吐 **2.73×**、CC P95 TTFT **-13.92×** | **精读 `✅`** |
| [TideCache](./Serving-KV/%5BArxiv%202611.26619%5D%20TideCache%20%28MIT-ETH-UCSD%29/) | arXiv 2611.26619 (2026-11) | **MIT** / ETH / UCSD | **混合注意力透明缓存与按层流式预取**（基于 SGLang）：Agent 对话轮次最高 **2.04×**、P50 TTFT 快 **1.40×–3.05×** | 基础收录 |
| [Agent-Harness-SysOpt (Agency)](./Serving-KV/%5BArxiv%202611.12122%5D%20Agent-Harness-SysOpt%20%28Berkeley%29/) | arXiv 2611.12122 (2026-11) | **UC Berkeley** / Northwestern / UIUC | **Agent Harness 成本剖析与中间层**：实证重读上下文占 **73%** 费用；`Agency` 透明砍费高达 **35%** 无损精度 | 基础收录 |
| [DSpark](./Serving-KV/%5BArxiv%202607.05147%5D%20DSpark%20%28DeepSeek-%E5%8C%97%E5%A4%A7%29/) | arXiv 2607.05147 (2026-07) | **DeepSeek** / **PKU** | **半自回归草稿 + 置信度调度校验**：在 `DeepSeek-V4` 线上高并发流量下相对 `MTP-1` 提速 **60%–85%** | 基础收录 |
| [Prefill-as-a-Service](./Serving-KV/%5BArxiv%202604.15039%5D%20Prefill-as-a-Service%20%28Kimi-%E6%B8%85%E5%8D%8E%29/) | arXiv 2604.15039 (2026-04) | **Moonshot AI (Kimi)** / **Tsinghua** | **跨数据中心 100Gbps 以太网 PrfaaS-PD**：借混合模型低 KV 密度外包 Prefill；总吞吐 **+54%**、P90 TTFT **-64%** | 基础收录 |
| [DualPath](./Serving-KV/%5BArxiv%202602.21548%5D%20DualPath%20%28DeepSeek-%E5%8C%97%E5%A4%A7-%E6%B8%85%E5%8D%8E%29/) | arXiv 2602.21548 (2026-02) | **PKU** / **Tsinghua** / **DeepSeek** | **Storage→Decode→RDMA→Prefill 双路径加载**：1,152 卡验证离线吞吐 **1.87×**、在线多轮 Agent **1.96×** | 基础收录 |
| [MegaScale-Infer](./Serving-KV/%5BSIGCOMM%202025%5D%20MegaScale-Infer%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29/) | SIGCOMM 2025 (`2504.02263`) | **ByteDance Seed** / **PKU** | **MoE 层内 Attention–FFN 异构分离**：乒乓流水线 + 自研 M2N 通信库；单卡吞吐最高 **1.90×** | 基础收录 |
| [Mooncake](./Serving-KV/%5BFAST%202025%5D%20Mooncake%20%28Kimi-%E6%B8%85%E5%8D%8E%29/) | FAST 2025 Best Paper (`2407.00079`) | **Moonshot AI (Kimi)** / **Tsinghua** | **KVCache 为中心 PD 分离架构**（已开源）：跨节点 CPU/DRAM/SSD 池 + 预测早拒；仿真 Goodput **+525%**、线上 **+75%** | 基础收录 |
| [SGLang](./Serving-KV/%5BNeurIPS%202024%5D%20SGLang%20%28Berkeley-Stanford%29/) | NeurIPS 2024 (`2312.07104`) | **Stanford** / **UC Berkeley** | **RadixAttention 前缀树与压缩状态机解码**（已开源）：面向结构化 LM Programs 最高 **6.4×** 吞吐 | 基础收录 |

---

## 3. Training & RL Infra（[`./Training-RL-Infra/`](./Training-RL-Infra/README.md)，9 篇，1 篇 `✅`）

| 标题 | 发布 / 会议 | 机构 | 核心机制 / 系统收益 | 状态 |
|---|---|---|---|---|
| [DSec](./Training-RL-Infra/%5BArxiv%202609.22978%5D%20DSec%20%28DeepSeek-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) | arXiv 2609.22978 (2026-09) | **DeepSeek** / **Tsinghua** | **十万并发 Agentic RL 沙盒云平台**：`EROFS+3FS` 按需提速 **1.71×–1.76×**、写盘 **-57%**，`pmem+FPR` 降峰值内存 **40.2%**，`Core Scheduling` 护延迟 + 四层防作弊 | **精读 `✅`** |
| [TideSand](./Training-RL-Infra/%5BArxiv%202611.31118%5D%20TideSand%20%28Berkeley%29/) | arXiv 2611.31118 (2026-11) | **UC Berkeley** / Harbor / **Stanford** | **测量保真沙盒高密超分**（已开源）：工具错峰 + 推测换出 + 选择性回滚；吞吐 **3.8×–10×**、AlgoTune 偏差降 **19×** | 基础收录 |
| [Prorsa](./Training-RL-Infra/%5BArxiv%202610.16592%5D%20Prorsa%20%28%E5%8C%97%E5%A4%A7-%E5%B0%8F%E7%B1%B3%29/) | arXiv 2610.16592 (2026-10) | **PKU** / **Xiaomi** | **Agentic RL Rollout 动态 PD 切换**（基于 VeRL+SGLang）：轨迹生命周期预测热切相，Rollout 提速 **1.11×–4.05×**（最高 **7.3×**） | 基础收录 |
| [Full-Pipeline-FP8-RL](./Training-RL-Infra/%5BArxiv%202609.22870%5D%20Full-Pipeline-FP8-RL%20%28UW-%E5%AD%97%E8%8A%82Seed%29/) | arXiv 2609.22870 (2026-09) | **UW** / **ByteDance Seed** | **全链路 FP8 RL 校准裁剪**：修正量化噪声挤出负优势 token 导致的熵爆，`Calibrated Clipping` 恢复 BF16 精度 + **1.5×** 提速 | 基础收录 |
| [MegaScale-Omni](./Training-RL-Infra/%5BArxiv%202605.08962%5D%20MegaScale-Omni%20%28%E5%AD%97%E8%8A%82Seed-%E4%B8%8A%E4%BA%A4%29/) | arXiv 2605.08962 (2026-05) | **ByteDance Seed** / SJTU | **超大规模 MLLM 弹性训练**：Encoder–LLM 时空复用 + 解耦长短序列并行，较主流多模态训练框架提速 **1.27×–7.57×** | 基础收录 |
| [Laminar](./Training-RL-Infra/%5BArxiv%202510.12633%5D%20Laminar%20%28%E6%B8%AF%E5%A4%A7-%E5%AD%97%E8%8A%82Seed%29/) | arXiv 2510.12633 (2025-10) | HKU / **ByteDance Seed** | **轨迹级全去锁异步 RL**：Relay Workers 参数中继取消全局权重同步栅栏 + 动态重打包；1,024×H800 最高 **5.48×** | 基础收录 |
| [AReaL](./Training-RL-Infra/%5BNeurIPS%202025%5D%20AReaL%20%28%E6%B8%85%E5%8D%8E-%E8%9A%82%E8%9A%81%29/) | NeurIPS 2025 (`2505.24298`) | **Tsinghua IIIS** / **Ant Group** | **全异步推理 RL 开山系统**（已开源）：生成—训练解耦消除长尾气泡 + 陈旧度约束与解耦 PPO；512×H800 最高 **2.77×** | 基础收录 |
| [MegaScale-MoE](./Training-RL-Infra/%5BEuroSys%202026%5D%20MegaScale-MoE%20%28%E5%8C%97%E5%A4%A7-%E5%AD%97%E8%8A%82Seed%29/) | EuroSys 2026 (`2505.11432`) | **PKU** / **ByteDance Seed** | **千卡 MoE 通信压缩与全重叠**：Attention/FFN 层内分离并行 + 算子内外重叠；1,440×H800 训 352B MoE 提速 **1.88×** | 基础收录 |
| [HybridFlow (veRL)](./Training-RL-Infra/%5BEuroSys%202025%5D%20HybridFlow-veRL%20%28%E6%B8%AF%E5%A4%A7-%E5%AD%97%E8%8A%82%29/) | EuroSys 2025 (`2409.19256`) | HKU / **ByteDance** | **开源 RLHF 混合控制器底座 `verl`**（已开源）：单/多控制器混合编程 + `3D-HybridEngine` 零冗余重分片，提速 **1.53×–20.57×** | 基础收录 |

---

## 4. Quantization（[`./Quantization/`](./Quantization/README.md)，6 篇）

| 标题 | 发布 / 会议 | 机构 | 核心机制 / 系统收益 | 状态 |
|---|---|---|---|---|
| [SealKV](./Quantization/%5BArxiv%202612.02036%5D%20SealKV%20%28Princeton-Amazon%29/) | arXiv 2612.02036 (2026-12) | **Princeton** / Amazon Annapurna Labs | **免校准格型 KV 压缩融合内核**：`Sealed Blocks` + 块均值消去 + 核内寄存器反量化；2-bit **6.6×** 压缩、64K vLLM 解码 **3.44×** | 基础收录 |
| [VR-SparseQuant](./Quantization/%5BArxiv%202611.25717%5D%20VR-SparseQuant%20%28Nebius-MIT%29/) | arXiv 2611.25717 (2026-11) | Nebius / **MIT** | **Vera Rubin 2:4 稀疏 FP4（VRFP4）**：双稀疏微流叠加细化离群激活 + 共享权重内核；GEMM 较 BF16 提速 **1.7×–3.1×** | 基础收录 |
| [QDA](./Quantization/%5BArxiv%202611.23388%5D%20QDA%20%28MIT-NVIDIA%29/) | arXiv 2611.23388 (2026-11) | **MIT** / **NVIDIA** | **Agent 闭环自动量化配方**：隐藏长轨迹 KL 分钟级代理 + 可组合 PTQ 库；W3/W4 全面反超，320B GLM-5.3-Flash NVFP4 恢复 **98.3%** | 基础收录 |
| [H-Scale](./Quantization/%5BArxiv%202608.28113%5D%20H-Scale%20%28%E9%98%BF%E9%87%8CQwen%29/) | arXiv 2608.28113 (2026-08) | **Alibaba Qwen** | **NVFP4 (`g=16`) 二阶组缩放精修**：激活对角 Hessian 搜索最优硬件 scale，**零推理额外开销** 抬升全线 NVFP4 基线 | 基础收录 |
| [SAW-INT4](./Quantization/%5BArxiv%202604.19157%5D%20SAW-INT4%20%28Together%29/) | arXiv 2604.19157 (2026-04) | **Together AI** | **真实 Paged 服务约束下的 KV 量化实证**（已开源）：Token-wise INT4 + 块对角 Hadamard 旋转 + 融合内核，省显存 **4×** 且无吞吐损失 | 基础收录 |
| [SVDQuant](./Quantization/%5BICLR%202025%20Spotlight%5D%20SVDQuant%20%28MIT-NVIDIA%29/) | ICLR 2025 Spotlight (`2411.05007`) | **MIT** / **NVIDIA** / **CMU** / **Princeton** / **UC Berkeley** | **DiT W4A4 低秩吸收 + `Nunchaku` 引擎**（已开源）：16-bit SVD 分支吸收离群点 + 融合核；`FLUX.1` 省显存 **3.5×**、提速 **3.0×–3.1×** | 基础收录 |

---

## 5. 视觉 Token 压缩专题（[`./Token-Compression/`](./Token-Compression/README.md)，19 篇全精读 `✅`）

集中研究 MLLM 视觉输入压缩与端侧/长视频推理显存优化，包含 2 篇全景综述与 17 篇方法精读（`FastV`、`SparseVLM`、`CDPruner`、`IDPruner`、`VScan`、`PyramidDrop`、`VisionZip`、`DivPrune`、`HoloV`、`SCOPE`、`HiDivDrop`、`VisionTrim`、`StopLooking`、`ToDRE`、`Nuwa`、`SwiftVLM`、`FSR`）：

- 👉 进入专题目录总表：[Token-Compression/README.md](./Token-Compression/README.md)
- 👉 指标横向对比与方法汇总：[methods-list.md](./Token-Compression/methods-list.md) · [indicator-comparison.md](./Token-Compression/indicator-comparison.md)

---

## 跨层关联

- **对应模型架构层（[../LLM/](../LLM/)）**：`FlashQLA` 与 `TideCache` 直接服务 [Qwen3.8-Next-Arch](../LLM/%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 与 [KDA+](../LLM/%5BArxiv%202611.34051%5D%20KDA-Plus%20%28Kimi%29%20%E2%AD%90/) 混合线性注意力；`DSpark`、`DualPath` 与 `DSec` 支撑 [DeepSeek-V4](../LLM/%5BArxiv%202606.19348%20TR%5D%20DeepSeek-V4%20%28DeepSeek%29%20%E2%AD%90/) / `DeepSeek-V4.1-Flash`；`µSmith` 全栈特化覆盖上述 6 款旗舰 MoE。
- **对应 Agent 动作与沙盒层（[../../Agent/](../../Agent/)）**：`DSpark` ↔ [HybridSpec-CUA](../../Agent/Tool-Use/%5BArxiv%202612.00870%5D%20HybridSpec-CUA%20%28%E4%B8%8A%E4%BA%A4%29/)；`Evolving Infra` / `Agency` ↔ [Letting Models Manage Their Own Context](../../Agent/Harness-RSI/%5BArxiv%202611.34147%20TR%5D%20Letting%20Models%20Manage%20Their%20Own%20Context%20%28NVIDIA%29%20%E2%9C%85%E2%AD%90/)；`DSec` / `TideSand` ↔ [Terminal-Bench](../../Agent/Evaluation-Benchmark/%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/) 与 [AgenticRL-Bench](../../Agent/Evaluation-Benchmark/%5BEigentAI%202026%20TR%5D%20AgenticRL-Bench%20%E2%9C%85/)。
- **对应具身控制层（[../../Embodied-AI/](../../Embodied-AI/)）**：`SVDQuant` 赋能 DiT / 世界模型量化部署，`Token-Compression` 与 [ME-VLM](../../Embodied-AI/Embodied-Agent/%5BArxiv%202609.24526%20TR%5D%20ME-VLM%20%28%E7%90%86%E6%83%B3%E6%B1%BD%E8%BD%A6%29%20%E2%AD%90/)、[`RLinf`](../../Embodied-AI/VLA-WM/%5BarXiv%202509.15965%5D%20RLinf%20%28%E6%B8%85%E5%8D%8E-%E5%8C%97%E5%A4%A7-Berkeley%29%20%E2%9C%85%E2%AD%90/) 及 [VLA-RTC](../../Embodied-AI/VLA-RTC/) 互补。
