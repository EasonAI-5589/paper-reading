# Training & RL Infra（大规模分布式训练、异步 RL 框架与高密沙盒集群）

> 本目录归属 [Foundation-Models / Infra](../README.md)，集中收录千卡级 MoE/多模态预训练通信并行系统、同步/全异步大模型 RL 框架、全链路低精度数值稳定工程、RL Rollout PD 动态调度与高并发 Agentic 沙盒基础设施（共 **9 篇**，含 **1 篇精读 `✅`**）。

## 收录论文（9 篇）

| 标题 | 发布 / 会议 | 机构 | 核心机制与实测收益 | 状态 |
|---|---|---|---|---|
| [DSec](./%5BArxiv%202609.22978%5D%20DSec%20%28DeepSeek-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) | arXiv 2609.22978 (2026-09) | **DeepSeek** / **Tsinghua** | **超大规模 Agentic RL 沙盒云平台**（开源 Rust OverlayBD/`ublk`）：支撑 `DeepSeek-V3.2~V4.1` 日均 ~300 万次调度、峰值 >380K 并发；`EROFS + 3FS` 按需拉取提速 **1.71×–1.76×**、写盘 **-57%**，`pmem+FPR` 降峰值内存 **40.2%**，`Core Scheduling` 压 SMT 延迟膨胀至 **17.3%**，将 Agent Loop 迁出可抢占 GPU Pod + AppArmor/eBPF 纵深防作弊 | **已通读（含红框图解）`✅`** |
| [TideSand](./%5BArxiv%202611.31118%5D%20TideSand%20%28Berkeley%29/) | arXiv 2611.31118 (2026-11) | **UC Berkeley** / Harbor / GaTech / **Stanford** | **测量保真沙盒高密复用**（已开源）：工具粒度错峰排程 + 推测换出 + 争抢选择性回滚；吞吐高独占 **3.8×–10×**、AlgoTune 偏差降 **19×** | 基础收录 |
| [Prorsa](./%5BArxiv%202610.16592%5D%20Prorsa%20%28%E5%8C%97%E5%A4%A7-%E5%B0%8F%E7%B1%B3%29/) | arXiv 2610.16592 (2026-10) | **PKU** / **Xiaomi** | **Agentic RL Rollout 动态 PD 调度**（基于 VeRL+SGLang）：轨迹生命周期预测短窗 PD 需求并热切相；端到端 Rollout 加速 **1.11×–4.05×**（通用 Agent 最快 **7.3×**） | 基础收录 |
| [Full-Pipeline-FP8-RL](./%5BArxiv%202609.22870%5D%20Full-Pipeline-FP8-RL%20%28UW-%E5%AD%97%E8%8A%82Seed%29/) | arXiv 2609.22870 (2026-09) | **UW** / **ByteDance Seed** | **全链路 FP8 RL 数值稳定**：诊断负优势 token 被量化噪声挤出裁剪界致熵爆，以 `Calibrated Clipping` 对齐 BF16 分位数恢复精度的同时提速 **1.5×** | 基础收录 |
| [MegaScale-Omni](./%5BArxiv%202605.08962%5D%20MegaScale-Omni%20%28%E5%AD%97%E8%8A%82Seed-%E4%B8%8A%E4%BA%A4%29/) | arXiv 2605.08962 (2026-05) | **ByteDance Seed** / SJTU | **超大规模多模态 LLM 弹性训练**：Encoder–LLM 时空复用 + 解耦长短序列并行 + 动态加载重排；超越主流 MLLM 框架 **1.27×–7.57×** | 基础收录 |
| [Laminar](./%5BArxiv%202510.12633%5D%20Laminar%20%28%E6%B8%AF%E5%A4%A7-%E5%AD%97%E8%8A%82Seed%29/) | arXiv 2510.12633 (2025-10) | HKU / **ByteDance Seed** | **轨迹级全去锁异步 RL 后训练**：Relay Workers 参数中继消除全局权重同步栅栏 + 动态重打包；1,024×H800 最高提速 **5.48×** | 基础收录 |
| [AReaL](./%5BNeurIPS%202025%5D%20AReaL%20%28%E6%B8%85%E5%8D%8E-%E8%9A%82%E8%9A%81%29/) | NeurIPS 2025 (`2505.24298`) | **Tsinghua IIIS** / **Ant Group** / HKUST | **全异步推理 RL 开山系统**（已开源）：解耦生成与训练消除长 CoT 木桶气泡 + 陈旧度控制与解耦 PPO 目标；512×H800 提速最高 **2.77×** | 基础收录 |
| [MegaScale-MoE](./%5BEuroSys%202026%5D%20MegaScale-MoE%20%28%E5%8C%97%E5%A4%A7-%E5%AD%97%E8%8A%82Seed%29/) | EuroSys 2026 (`2505.11432`) | **PKU** / **ByteDance Seed** | **千卡 MoE 通信压缩与全重叠训练**：Attention/FFN 层内分离并行 + 算子内/间全重叠 + 低精度通信压缩；1,440×H800 训 352B MoE 提速 **1.88×** | 基础收录 |
| [HybridFlow (veRL)](./%5BEuroSys%202025%5D%20HybridFlow-veRL%20%28%E6%B8%AF%E5%A4%A7-%E5%AD%97%E8%8A%82%29/) | EuroSys 2025 (`2409.19256`) | HKU / **ByteDance** | **开源 RLHF 混合控制器底座 `verl`**（已开源）：单控制器数据流编排 + 多控制器算子并行 + `3D-HybridEngine` 零冗余重分片；PPO 提速 **1.53×–20.57×** | 基础收录 |

## 演化脉络

- **混合同步底座 → 轨迹全异步 → 多轮沙盒与环境基建**：从 `HybridFlow (veRL)` 解决训推一体重分片、`MegaScale-MoE/Omni` 解决千卡预训练并行通信，演进至 `AReaL → Laminar → Full-Pipeline-FP8-RL` 打破长 CoT 同步木桶并推进全 FP8 训推；而面向多轮 Agentic RL，核心瓶颈转移到 **`Prorsa`（动态 PD 采样调度）+ `DSec`（十万并发可抢占沙盒云）+ `TideSand`（超分工具保真度）** 三位一体协同底座。
- **注意边界**：具身策略分布式 RL 系统 [`RLinf`](../../../Embodied-AI/VLA-WM/%5BarXiv%202509.15965%5D%20RLinf%20%28%E6%B8%85%E5%8D%8E-%E5%8C%97%E5%A4%A7-Berkeley%29%20%E2%9C%85%E2%AD%90/) 保留在 [Embodied-AI/VLA-WM](../../../Embodied-AI/VLA-WM/) 目录下。
