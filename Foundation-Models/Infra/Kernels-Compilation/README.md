# Kernels & Compilation（GPU 算子、Tile DSL、多卡融合与智能体编译器）

> 本目录归属 [Foundation-Models / Infra](../README.md)，集中收录 GPU 注意力/线性注意力算子内核、Tile 编程抽象、单节点多卡计算—通信融合内核、以及 Compiler–Agent Co-Design 与 Agentic 特化推理引擎工厂（共 **8 篇**，含 **1 篇精读 `✅`**）。

## 收录论文（8 篇）

| 标题 | 发布 / 会议 | 机构 | 核心机制与实测收益 | 状态 |
|---|---|---|---|---|
| [µSmith](./%5BArxiv%202612.02898%5D%20muSmith%20%28NVIDIA-UToronto%29%20%E2%9C%85/) | arXiv 2612.02898 (2026-12) | **NVIDIA** / **UToronto** | **Agentic 特化推理引擎工厂**：源码级 Graph IR + PDL/Lamport 重叠 + 零宿主同步 CUDA Graph；GB300 6 大 MoE 同交互吞吐最高 **16.0×**、单用户快 **1.42×–1.70×**，8×A100 跑赢 8×H100 vLLM **1.72×** | **已通读（含红框图解）`✅`** |
| [CAKE](./%5BArxiv%202608.12629%5D%20CAKE%20%28NVIDIA-CMU%29/) | arXiv 2608.12629 (2026-08) | **NVIDIA** / **CMU** | **Compiler–Agent Co-Design**：Typed `Cake IR` 显式表达 warp/barrier/内存契约 + 静态可归因验证；B200 `FlashMLA` **1.144×**、`KDA` **2.05×**（4 项已提上游 FlashInfer PR） | 基础收录 |
| [FlashQLA](./%5BArxiv%202611.32039%5D%20FlashQLA%20%28%E9%98%BF%E9%87%8CQwen%29/) | arXiv 2611.32039 (2026-11) | **Alibaba Qwen** | **Gated DeltaNet 百万窗序列并行**（已开源）：衰减感知边界预处理 + Dual CP + Auto CP；8 卡 1M 窗较 FLA KCP 前向提速 **4.8×**、前反向 **4.4×** | 基础收录 |
| [CODA](./%5BArxiv%202605.19269%5D%20CODA%20%28MIT-Princeton%29/) | arXiv 2605.19269 (2026-05) | **MIT** / **Princeton** / Together / Meta | **代数重写 + GEMM Epilogue 融合**（已开源）：固定 GEMM 主循环 + 4 类受限 Epilogue 原语，片上吸收 RMSNorm/SwiGLU/RoPE 砍掉 HBM 往返（同步验证 Claude Code 生成） | 基础收录 |
| [ParallelKittens](./%5BMLSys%202026%5D%20ParallelKittens%20%28Stanford%29/) | MLSys 2026 (`2511.13940`) | **Stanford** | **多 GPU 计算—通信融合 DSL**（已开源）：用 8 个原语与 `<50` 行设备代码替代分步 NCCL 编排 TP/SP/EP；8×H100 SP 提速 **4.08×**、DP/TP **2.33×**、EP **1.22×** | 基础收录 |
| [FlashInfer](./%5BMLSys%202025%5D%20FlashInfer%20%28UW-CMU-NVIDIA%29/) | MLSys 2025 (`2501.01005`) | **UW** / **NVIDIA** / **CMU** / Perplexity | **LLM 推理注意力内核引擎**（已开源）：Block-Sparse BSR/Ragged 统一异构 KV + JIT 定制 + CUDA Graph 负载均衡；集成 SGLang 降 ITL **29%–69%** | 基础收录 |
| [ThunderKittens](./%5BICLR%202025%5D%20ThunderKittens%20%28Stanford%29/) | ICLR 2025 (`2410.20399`) | **Stanford** | **轻量 Tile 内核 DSL**（已开源）：16×16 Warp Tile + LCSF 异步模板 + Grid 持久化；H100 追平 cuBLAS/FA-3、反向超越 **10%–40%**、SSM **8×**、线性注意力 **14×** | 基础收录 |
| [FlashAttention-3](./%5BNeurIPS%202024%5D%20FlashAttention-3%20%28Colfax-NVIDIA-Together%29/) | NeurIPS 2024 (`2407.08608`) | Colfax / Meta / **NVIDIA** / **Princeton** / Together | **Hopper 异步与 FP8 精确注意力**（已开源）：TMA/WGMMA Warp-Specialization + GEMM–Softmax 交错 + 块级 FP8 不相干量化；H100 FP16 达 **740 TFLOPs/s**（75% 利用率）、FP8 **~1.2 PFLOPs/s** | 基础收录 |

## 演化脉络

- **手写异步原语 → 窄语义 DSL/IR → Agent 自主系统工厂**：从 `FlashAttention-3` 确立 Hopper `WGMMA/TMA` 异步范式，到 `ThunderKittens / ParallelKittens` 与 `CODA` 沉淀出窄约束原语，再到 `CAKE`（编译器–Agent 双向演进 IR）与 `µSmith`（跨算子/图/NCCL/PD 边界的源码级全栈 Agent 工厂）把算子工程全面推向智能体自治。
- **关联主线**：与 [Serving-KV](../Serving-KV/README.md) 的运行时调度、[Quantization](../Quantization/README.md) 的核内反量化（如 `SealKV` / `Nunchaku`）及 [LLM 底座架构](../../LLM/) 的线性注意力（`Qwen3.8-Next-Arch`、`KDA+`）直接配套。
