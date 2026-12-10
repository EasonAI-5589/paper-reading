# Quantization（低比特量化、KV-Cache 压缩、2:4 稀疏 FP4 与智能体调优）

> 本目录归属 [Foundation-Models / Infra](../README.md)，集中收录针对扩散模型 DiT、Blackwell `NVFP4` / Vera Rubin `VRFP4` 下一代硬件指令的低比特权重量化、真实 Paged Serving 约束下的低比特 KV-Cache 压缩内核，以及 Agent 闭环自动搜索量化配方工作（共 **6 篇**）。

## 收录论文（6 篇）

| 标题 | 发布 / 会议 | 机构 | 核心机制与实测收益 | 状态 |
|---|---|---|---|---|
| [SealKV](./%5BArxiv%202612.02036%5D%20SealKV%20%28Princeton-Amazon%29/) | arXiv 2612.02036 (2026-12) | **Princeton** / Amazon Annapurna Labs | **免校准格型 KV 压缩融合内核**：`Sealed Blocks` 分块 Viterbi Trellis + 块均值消去 + 核内寄存器反量化；2-bit **6.6×** KV 压缩、64K vLLM 解码提速 **3.44×** | 基础收录 |
| [VR-SparseQuant](./%5BArxiv%202611.25717%5D%20VR-SparseQuant%20%28Nebius-MIT%29/) | arXiv 2611.25717 (2026-11) | Nebius / **MIT** | **Vera Rubin 原生 2:4 稀疏 FP4（VRFP4）**：双稀疏微流细化离群激活 + 共享权重 GEMM；GEMM 较 BF16 提速 **1.7×–3.1×**（覆盖 VLM） | 基础收录 |
| [QDA](./%5BArxiv%202611.23388%5D%20QDA%20%28MIT-NVIDIA%29/) | arXiv 2611.23388 (2026-11) | **MIT** / **NVIDIA** | **Agent 闭环自动量化配方搜索**：隐藏推理轨迹 KL 分钟级代理评估 + 可组合 PTQ 库；W3/W4 全面反超专家与官方版（320B GLM-5.3-Flash NVFP4 恢复 **98.3%**） | 基础收录 |
| [H-Scale](./%5BArxiv%202608.28113%5D%20H-Scale%20%28%E9%98%BF%E9%87%8CQwen%29/) | arXiv 2608.28113 (2026-08) | **Alibaba Qwen** | **NVFP4 (`g=16`) 组缩放因子二阶精修**：激活对角 Hessian 搜索最优硬件 scale，严格 **零推理额外开销** 抬升 RTN/GPTQ 等基线 | 基础收录 |
| [SAW-INT4](./%5BArxiv%202604.19157%5D%20SAW-INT4%20%28Together%29/) | arXiv 2604.19157 (2026-04) | **Together AI** | **真实 Paged 服务约束下的系统实证**（已开源）：揭示复杂通道混合/VQ 因破坏布局反降吞吐，收敛到 Token-wise INT4 + 块对角 Hadamard + 融合内核（KV 省 **4×**） | 基础收录 |
| [SVDQuant](./%5BICLR%202025%20Spotlight%5D%20SVDQuant%20%28MIT-NVIDIA%29/) | ICLR 2025 Spotlight (`2411.05007`) | **MIT** / **NVIDIA** / **CMU** / **Princeton** / **UC Berkeley** | **DiT W4A4 低秩离群点吸收与 `Nunchaku` 融合引擎**（已开源）：16-bit SVD 分支吸离群值 + 算子融合；`FLUX.1` 省显存 **3.5×**、4090/5090 较 W4A16 提速 **3.0×–3.1×** | 基础收录 |

## 核心趋势

- **系统约束优先于离线 PPL**：`SAW-INT4` 与 `SealKV` 均从真实 `vLLM/PagedAttention` 内存排布和寄存器级融合反推量化方案，避免「离线精度高、线上变慢」的伪增益。
- **硬件代际与混合注意力适配**：从 `SVDQuant`（FP4/INT4 DiT）到 `H-Scale`（Blackwell `NVFP4`）与 `VR-SparseQuant`（Vera Rubin 2:4 稀疏 `VRFP4`），再到 `QDA` 用可组合 PTQ 库 + 代理 KL 自动适配 `Gated DeltaNet` 混合模型与长思维链模型。
- **相关专题**：多模态视觉输入 Token 剪枝与融合见 [Token-Compression](../Token-Compression/README.md)，低比特 KV 内核融合见 [Kernels-Compilation](../Kernels-Compilation/README.md)。
