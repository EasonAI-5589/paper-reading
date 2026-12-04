# 大厂旗舰模型与架构技术报告（Foundation Models & Architecture）

本目录集中收录 **近一年（2025-12 – 2026-12）**大厂旗舰底座模型的技术报告与底层架构突破（涵盖 ByteDance Seed & Seedance、DeepSeek、Kimi / Moonshot AI、Alibaba Qwen、Tencent Hunyuan、Zhipu GLM-5、MiniMax-M2、Google Gemma 4 等），聚焦真正改写能力上限与推理成本曲线的系统级设计：

- **旗舰语言与 Agentic 底座**：百万上下文 MoE、快/慢双模式推理、异步 Agentic RL 基础设施与长程工具调用配方；
- **原生全模态与音视频世界生成**：四模态联合参考生成（`Seedance 2.0` / `1.5 Pro`）、全模态 Agent（`Qwen3.8-Omni`）与无编码器端侧多模态底座（`Gemma 4`）；
- **底层架构与系统组件**：混合线性注意力（`KDA+` / `GDN` + `FlashQLA`）、稀疏全注意力（`CSA2` / `QSA` / `HiLS`）、残差拓扑重构（`mHC` / `AttnRes` / `Gated Residual`）、主机内存查表条件记忆（`Engram`）、极稀疏 MoE PID 负载均衡（`ID Balancing`）、投机解码（`DSpark`）与强化中训练（`$T^5$`）。

> 纯外部记忆与测试时参数化记忆（TTT / Fast Weights）见 [Memory](../Memory/)；运行时上下文框架见 [Harness](../Harness/)；Skill / Harness 自改进见 [RSI](../RSI/)；通用评测基准见 [Evaluation-Benchmark](../Evaluation-Benchmark/)；具身物理世界模型见 [Robotic/VLA-WM](../../Robotic/VLA-WM/)。

## 已收录论文（24 篇，2025-12 – 2026-12）

### 1. 旗舰语言与 Agentic 底座技术报告（10 篇）

| 标题 | 发布 | 机构 | 核心架构 / 技术亮点 | 状态 |
|---|---|---|---|---|
| ⭐ [Seed2.0 Model Card](./%5BArxiv%202607.00248%20TR%5D%20Seed2.0%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2607.00248 (2026-06) | **ByteDance Seed** | **前瞻性评测牵引的旗舰底座**：聚焦真实复杂场景，重点攻克**长尾知识**与**复杂指令遵循**，统筹推理、视觉与搜索能力 | 基础收录 |
| ⭐ [Seed1.8 Model Card](./%5BArxiv%202603.20633%20TR%5D%20Seed1.8%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2603.20633 (2026-03) | **ByteDance Seed** | **面向通用真实世界 Agency**：统一搜索、代码生成执行与 GUI 交互接口，支持延迟/成本感知推理与可配置思考模式 | 基础收录 |
| ⭐ [DeepSeek-V4.1-Flash](./%5BArxiv%202609.19969%20TR%5D%20DeepSeek-V4.1-Flash%20%28DeepSeek%29%20%E2%AD%90/) | arXiv 2609.19969 (2026-09) | **DeepSeek** | **552B MoE + CED（Prefill 8B / Decode 16B）**：`CSA2` 跨层复用 + FP4 KV 将 HBM KV 压至 **890 B/token**（1/4），SWA Bounded Replay 压至 SSD 1/8 | 基础收录 |
| ⭐ [DeepSeek-V4](./%5BArxiv%202606.19348%20TR%5D%20DeepSeek-V4%20%28DeepSeek%29%20%E2%AD%90/) | arXiv 2606.19348 (2026-04) | **DeepSeek** | **1.6T-A49B Pro / 284B-A13B Flash**：`CSA+HCA` + `mHC` + `Muon` + 32T 语料；1M 窗比 V3.2 仅需 **27% FLOPs** 与 **10% KV Cache** | 基础收录 |
| ⭐ [DeepSeek-V3.2](./%5BArxiv%202512.02556%20TR%5D%20DeepSeek-V3.2%20%28DeepSeek%29%20%E2%AD%90/) | arXiv 2512.02556 (2025-12) | **DeepSeek** | **DSA 稀疏注意力 + 可扩展 RL + 大规模 Agentic 任务合成**；`Speciale` 夺 2025 IMO 与 IOI 金牌 | 基础收录 |
| ⭐ [Kimi K3](./%5BArxiv%202607.24653%20TR%5D%20Kimi-K3%20%28Kimi%29%20%E2%AD%90/) | arXiv 2607.24653 (2026-07) | **Moonshot AI (Kimi)** | **2.8T-A104B MoE / 1M 窗 / 原生视觉**：`KDA` + `Attention Residuals` + `Stable LatentMoE`（16/896 专家），缩放效率较 K2 提 **~2.5×** | 基础收录 |
| ⭐ [Kimi K2.5](./%5BArxiv%202602.02276%20TR%5D%20Kimi-K2.5%20%28Kimi%29%20%E2%AD%90/) | arXiv 2602.02276 (2026-02) | **Moonshot AI (Kimi)** | **Visual Agentic Intelligence**：联合图文预训练/RL + 模型自主导向 **Agent Swarm** 并行编排，最高降低 **4.5×** 延迟 | 基础收录 |
| ⭐ [Hunyuan-A13B](./%5BArxiv%202609.27284%20TR%5D%20Hunyuan-A13B%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2609.27284 (2026-09) | **Tencent Hunyuan** | **80B-A13B 开源 MoE**：20T STEM 强化语料 + SFT/RL + **快/慢双模式思维链**，低激活延迟逼近超大模型能力 | 基础收录 |
| ⭐ [GLM-5](./%5BArxiv%202602.15763%20TR%5D%20GLM-5%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/) | arXiv 2602.15763 (2026-02) | **Zhipu AI / Tsinghua** | **从 Vibe Coding 到 Agentic Engineering**：`DSA` 长窗架构 + 生成/训练完全解耦的**异步 Agent RL 基础设施与算法** | 基础收录 |
| ⭐ [MiniMax-M2 Series](./%5BArxiv%202605.26494%20TR%5D%20MiniMax-M2%20%28MiniMax%29%20%E2%AD%90/) | arXiv 2605.26494 (2026-05) | **MiniMax** | **229.9B-A9.8B 极小激活**：可执行工作区轨迹 + `Forge`（FIFO/前缀树合并/三层解耦）+ `M2.7` 自主改训练与改脚手架 | 基础收录 |

### 2. 原生全模态与音视频世界生成底座（4 篇）

| 标题 | 发布 | 机构 | 核心架构 / 技术亮点 | 状态 |
|---|---|---|---|---|
| ⭐ [Seedance 2.0](./%5BArxiv%202604.14148%20TR%5D%20Seedance-2.0%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2604.14148 (2026-04) | **ByteDance Seed** | **四模态输入原生音视频联合生成**：支持文本/图像/音频/视频联合参考与编辑（最多 3 视频+9 图+3 音频），4–15s 原生 480p/720p + `Fast` 版 | 基础收录 |
| ⭐ [Seedance 1.5 pro](./%5BArxiv%202512.13507%20TR%5D%20Seedance-1.5-Pro%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2512.13507 (2025-12) | **ByteDance Seed** | **双分支 DiT + 跨模态联合模块**：多阶段 SFT + 多维奖励 RLHF + **>10× 推理加速**，强化方言口型同步与电影级运镜 | 基础收录 |
| ⭐ [Qwen3.8-Omni](./%5BArxiv%202609.25611%20TR%5D%20Qwen3.8-Omni%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) | arXiv 2609.25611 (2026-09) | **Alibaba Qwen** | **1M 窗原生全模态 Agent**（`Qwen3.8-Omni-Flash`）：承接 `Qwen3.8-Next` MoE，文本 Agency 迁移至音视频，配套开源 `Qwen-Live-Harness` & `Qwen-MM-Plugins` | 基础收录 |
| ⭐ [Gemma 4](./%5BArxiv%202607.02770%20TR%5D%20Gemma-4%20%28DeepMind%29%20%E2%AD%90/) | arXiv 2607.02770 (2026-07) | **Google DeepMind** | **2.3B–31B Dense + MoE 原生多模态家族**：12B 采用统一**无编码器（encoder-free）**原始音画 patch 输入，全系集成 thinking mode | 基础收录 |

### 3. 注意力、MoE、残差与后训练底层架构（10 篇）

| 标题 | 发布 | 机构 | 核心架构 / 技术亮点 | 状态 |
|---|---|---|---|---|
| ⭐ [Qwen3.8-Next Architecture](./%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) | arXiv 2608.30320 (2026-08) | **Alibaba Qwen** | **125B-A6B MoE + 51B 主机 n-gram 表**：3:1 `GDN`+`QSA` 微块稀疏 + 四分支 `Gated Residual` + `Muon`，约 **1/9 FLOPs** 逼近 397B-A17B | 基础收录 |
| ⭐ [mHC](./%5BArxiv%202512.24880%5D%20mHC%20%28DeepSeek%29%20%E2%AD%90/) | arXiv 2512.24880 (2025-12) | **DeepSeek** | **流形约束超连接**：将 Hyper-Connections 连接空间投影到流形上恢复恒等映射属性，解决大规模训练不稳（已落地 `DeepSeek-V4`） | 基础收录 |
| ⭐ [Conditional Memory (Engram)](./%5BArxiv%202601.07372%5D%20Conditional-Memory-Engram%20%28DeepSeek-%E5%8C%97%E5%A4%A7%29%20%E2%AD%90/) | arXiv 2601.07372 (2026-01) | **DeepSeek** / **PKU** | **条件记忆第二稀疏轴**：O(1) $N$-gram 查表扩至 27B + MoE×Engram **U 型缩放律** + 主机内存预取，NIAH `84.2→97.0`、BBH `+5.0` | 基础收录 |
| [DSpark](./%5BArxiv%202607.05147%5D%20DSpark%20%28DeepSeek-%E5%8C%97%E5%A4%A7%29/) | arXiv 2607.05147 (2026-07) | **DeepSeek** / **PKU** | **半自回归草稿 + 置信度调度校验**：在 `DeepSeek-V4` 线上高并发流量下相对 `MTP-1` 提速 **60%–85%** | 基础收录 |
| ⭐ [Attention Residuals](./%5BArxiv%202603.15031%20TR%5D%20Attention-Residuals%20%28Kimi%29%20%E2%AD%90/) | arXiv 2603.15031 (2026-03) | **Moonshot AI (Kimi)** | **AttnRes & Block AttnRes**：用跨深度层 outputs 上的内容相关 softmax 注意力替代 PreNorm 固定累加（已落地 `Kimi K3`） | 基础收录 |
| ⭐ [KDA+](./%5BArxiv%202611.34051%5D%20KDA-Plus%20%28Kimi%29%20%E2%AD%90/) | arXiv 2611.34051 (2026-11) | **Moonshot AI (Kimi)** | **根除线性注意力递归状态爆炸**：基于 `KDA` 对称 delta 更新加入独立擦写门控，证明 **$O(\sqrt{T})$ 状态增长上界**，128K RULER `+6.80` | 基础收录 |
| ⭐ [ID Balancing](./%5BArxiv%202609.39137%5D%20ID-Balancing%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) | arXiv 2609.39137 (2026-09) | **Alibaba Qwen** | **PID 控制视角统一极稀疏 MoE 均衡**：整合 DeepSeek (I) 与 Kimi K3 (P) 为积分-微分控制器，Top-3-of-768 MaxVio 降 **>50%** | 基础收录 |
| [FlashQLA](./%5BArxiv%202611.32039%5D%20FlashQLA%20%28%E9%98%BF%E9%87%8CQwen%29/) | arXiv 2611.32039 (2026-11) | **Alibaba Qwen** | **Gated DeltaNet 百万窗序列并行**（已开源）：衰减感知预处理 + Dual CP + Auto CP，8 卡 1M 窗比 FLA KCP 提速 **4.8×** | 基础收录 |
| ⭐ [T⁵ Twin-Critic](./%5BArxiv%202609.32791%5D%20T5-Twin-Critic%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | arXiv 2609.32791 (2026-09) | **Tencent Hunyuan** / **Tsinghua** | **强化中训练单轨 Token 级信用分配**：双评论家条件矩鞍点混合校准，相对无评论家方法均值 **`+7.8%`**、步耗时降 **`-63.4%`** | 基础收录 |
| ⭐ [HiLS-Attention](./%5BArxiv%202607.02980%5D%20HiLS-Attention%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2607.02980 (2026-07) | **Tencent Hunyuan** | **LM loss 端到端学习分层分块检索**：检索得分直接参与前向融合，实现 **>64× 长度外推**（90% 召回），支持旧模型轻量续训改造 | 基础收录 |

## 跨子方向关联

- **与 [Agent/Memory](../Memory/) 对读**：`DeepSeek Engram`（$O(1)$ 主机查表条件记忆）与 `Qwen3.8-Next` 51B 主机 n-gram 表代表「预训练静态稀疏记忆」，而 [Titans](../Memory/%5BArxiv%202501.00663%5D%20Titans%20%28Google%29%20%E2%9C%85%E2%AD%90/) 与 [In-Place TTT](../Memory/%5BICLR%202026%5D%20In-Place%20TTT%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) 代表「推理期动态测试时写入」。
- **与 [Agent/Harness](../Harness/) & [Agent/RSI](../RSI/) 对读**：`Seed1.8` / `Seed2.0` 与 [Context-Folding](../Harness/%5BArxiv%202510.11967%5D%20Context-Folding%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) 构成 ByteDance Seed 上下联动；`Qwen3.8-Omni` 直接配套开源 `Qwen-Live-Harness`；`MiniMax-M2.7`、`GLM-5` 的异步 Agent RL 则直接对接 [Terminal-RSI](../RSI/%5BArxiv%202610.22192%5D%20Terminal-RSI%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-NUS%29%20%E2%9C%85%E2%AD%90/) 与 [HarnessRL](../RSI/%5BArxiv%202610.26426%5D%20HarnessRL%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/)。
- **与 [Robotic/VLA-WM](../../Robotic/VLA-WM/) 对读**：`Seedance 2.0` / `Seedance 1.5 pro` 的多模态视音频联合世界生成架构，可与具身视频物理世界模型（[Cosmos Policy](../../Robotic/VLA-WM/%5BArxiv%202601.16163%5D%20Cosmos-Policy%20%28NVIDIA-Stanford%29%20%E2%9C%85%E2%AD%90/)、[Ctrl-World](../../Robotic/VLA-WM/%5BICLR%202026%5D%20Ctrl-World%20%28Stanford-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85%E2%AD%90/)）互相借鉴多条件可控生成与长程时序一致性设计。
