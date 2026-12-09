# Foundation-Models / Infra（底座训练、序列并行、投机解码与推理压缩基础设施）

本目录收录**基础模型层的系统与效率基础设施（AI Systems & Inference Infra）**工作，涵盖分布式并行内核、百万窗线性注意力序列并行、高并发投机解码与多模态视觉 Token 压缩（共 **21 篇** = 2 篇系统/并行篇 + 19 篇精读视觉 Token 压缩专题 `./Token-Compression/`）：

- **序列并行与内核级长上下文基础设施**：以 `FlashQLA` 为代表的百万上下文线性注意力 / Gated DeltaNet 上下文并行算子与内核工程；
- **推理调度、投机解码与高效服务（Serving）**：以 `DSpark` 为代表的线上高并发置信度感知半自回归草稿校验与服务效率优化；
- **多模态 Token Compression（`./Token-Compression/`，19 篇 `✅`）**：原顶层 `MLLM-Token-Compression/` 于 `2026-12-10` 迁入，集中归档视觉 Token 剪枝、融合与缓存压缩论文、综述（`arXiv:2507.20198` `✅⭐`）及横向实验对比。

> **三层 Infra 边界**：通用大模型算子、并行训练框架、服务调度与视觉 Token 压缩归本目录；**异步 Agent 环境 RL 与动作层投机调度**（如 `Forge` / `HybridSpec-CUA`）保留在对应底座技术报告与 [Agent/Tool-Use](../../Agent/Tool-Use/)；**具身策略分布式 RL 系统**（如 `RLinf`）与**实时动作流异步推理（RTC）**分别保留在 [Embodied-AI/VLA-WM](../../Embodied-AI/VLA-WM/%5BarXiv%202509.15965%5D%20RLinf%20%28%E6%B8%85%E5%8D%8E-%E5%8C%97%E5%A4%A7-Berkeley%29%20%E2%9C%85%E2%AD%90/) 与 [Embodied-AI/VLA-RTC](../../Embodied-AI/VLA-RTC/)（含 [RTC](../../Embodied-AI/VLA-RTC/%5BNeurIPS%202025%5D%20RTC%20%28PI-Berkeley%29%20%E2%9C%85%E2%AD%90/)、[VLASH](../../Embodied-AI/VLA-RTC/%5BArxiv%202512.01031%5D%20VLASH%20%28MIT-NVIDIA%29%20%E2%9C%85%E2%AD%90/)）。

## 1. 训练并行内核与高并发推理系统（2 篇）

| 标题 | 发布 | 机构 | 核心机制 / 系统收益 | 状态 |
|---|---|---|---|---|
| [FlashQLA](./%5BArxiv%202611.32039%5D%20FlashQLA%20%28%E9%98%BF%E9%87%8CQwen%29/) | arXiv 2611.32039 (2026-11) | **Alibaba Qwen** | **Gated DeltaNet 百万窗序列并行**（已开源）：衰减感知预处理 + Dual CP + Auto CP，8 卡 1M 窗较 FLA KCP 提速 **4.8×** | 基础收录 |
| [DSpark](./%5BArxiv%202607.05147%5D%20DSpark%20%28DeepSeek-%E5%8C%97%E5%A4%A7%29/) | arXiv 2607.05147 (2026-07) | **DeepSeek** / **PKU** | **半自回归草稿 + 置信度调度校验**：在 `DeepSeek-V4` 线上高并发流量下相对 `MTP-1` 提速 **60%–85%** | 基础收录 |

## 2. 视觉 Token 压缩专题（`./Token-Compression/`，19 篇全精读 `✅`）

集中研究 MLLM 视觉输入压缩与端侧/长视频推理显存优化，包含 2 篇全景综述与 17 篇方法精读（`FastV`、`SparseVLM`、`CDPruner`、`IDPruner`、`VScan`、`PyramidDrop`、`VisionZip`、`DivPrune`、`HoloV`、`SCOPE`、`HiDivDrop`、`VisionTrim`、`StopLooking`、`ToDRE`、`Nuwa`、`SwiftVLM`、`FSR`）：

- 👉 进入专题目录总表：[Token-Compression/README.md](./Token-Compression/README.md)
- 👉 指标横向对比与方法汇总：[methods-list.md](./Token-Compression/methods-list.md) · [indicator-comparison.md](./Token-Compression/indicator-comparison.md)

## 跨层关联

- **对应模型架构层（[../LLM/](../LLM/)）**：`FlashQLA` 直接服务 [Qwen3.8-Next-Arch](../LLM/%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 与 [KDA+](../LLM/%5BArxiv%202611.34051%5D%20KDA-Plus%20%28Kimi%29%20%E2%AD%90/) 线性注意力百万窗并行；`DSpark` 为 [DeepSeek-V4](../LLM/%5BArxiv%202606.19348%20TR%5D%20DeepSeek-V4%20%28DeepSeek%29%20%E2%AD%90/) 提供高并发推理调度支持；`Token-Compression` 与 [Gemma 4](../LLM/%5BArxiv%202607.02770%20TR%5D%20Gemma-4%20%28DeepMind%29%20%E2%AD%90/) / 端侧 VLM 端云剪枝形成对照。
- **对应 Agent 动作层**：`DSpark`（Token 级投机解码）↔ [HybridSpec-CUA](../../Agent/Tool-Use/%5BArxiv%202612.00870%5D%20HybridSpec-CUA%20%28%E4%B8%8A%E4%BA%A4%29/)（CUA 动作轨投机调度）与 `后缀 KV 复用`（[Letting Models Manage Their Own Context](../../Agent/Harness/%5BArxiv%202611.34147%20TR%5D%20Letting%20Models%20Manage%20Their%20Own%20Context%20%28NVIDIA%29%20%E2%9C%85%E2%AD%90/)）。
- **对应具身控制层**：与真机 VLM 端侧视觉压缩（[ME-VLM](../../Embodied-AI/Embodied-Agent/%5BArxiv%202609.24526%20TR%5D%20ME-VLM%20%28%E7%90%86%E6%83%B3%E6%B1%BD%E8%BD%A6%29%20%E2%AD%90/)）、分布式 VLA RL 系统（[RLinf](../../Embodied-AI/VLA-WM/%5BarXiv%202509.15965%5D%20RLinf%20%28%E6%B8%85%E5%8D%8E-%E5%8C%97%E5%A4%A7-Berkeley%29%20%E2%9C%85%E2%AD%90/)）及流式实时控制（[Embodied-AI/VLA-RTC](../../Embodied-AI/VLA-RTC/)）对读。
