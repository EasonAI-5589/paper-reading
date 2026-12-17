# 基础模型与底层基础设施（Foundation Models & Infra）

本主线为整个仓库的最底层底座，集中收录 **近一年（2025-12 – 2026-12）** 大厂旗舰底座模型技术报告、核心模型架构创新、训推效率基础设施（Infra）及纯底座能力评测（Evaluation），按 **5 个正交二级子目录**组织（共 **91 篇**）：

- **语言、全模态与旗舰 Agentic 底座 + 架构（`./LLM/`，22 篇）**：合并原 `LLM/` 与 `Agent/` 底座子目录，统一收齐 DeepSeek、ByteDance Seed、Moonshot Kimi、Alibaba Qwen、Tencent Hunyuan、Zhipu GLM、MiniMax、Google DeepMind `Gemma 4` 等旗舰技术报告（14 篇），以及 `mHC`、`Engram`、`AttnRes`、`KDA+`、`ID Balancing`、`HiLS-Attention`、`T⁵ Twin-Critic` 等注意力/MoE/残差/后训练架构（8 篇）；
- **原生视频与音画交互生成底座（`./Video-Generation/`，10 篇，1 篇 `✅`）**：含精读 [`Scaling Diffusion RL ✅`](./Video-Generation/%5BArxiv%202612.26994%5D%20Scaling-Diffusion-RL%20%28NUS-%E5%BF%AB%E6%89%8B-%E6%B8%AF%E7%A7%91%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/)，以及 `Seedance 2.0` / `1.5 Pro`、快手 `Kling-Omni`、阿里 `Wan-Streamer` / `Wan-Move` / `Wan-Weaver`、NVIDIA-清华 `Causal-rCM`、生数-清华 `Vidu S3` 与 `LTX-2`；
- **物理世界模型与交互仿真引擎（`./World-Model/`，6 篇）**：World Labs（李飞飞）`Atlas`、NVIDIA `Cosmos 3` / `Cosmos Interactive Sim` / `Lyra 2.0`、阿里 `Qwen-RobotWorld` 与腾讯 `VideoWorld 2`；
- **底座训练并行内核与推理加速基础设施（[`./Infra/`](./Infra/README.md)，51 篇，22 篇 `✅`）**：按 `Kernels-Compilation/`（8，含精读 [`µSmith ✅`](./Infra/Kernels-Compilation/%5BArxiv%202612.02898%5D%20muSmith%20%28NVIDIA-UToronto%29%20%E2%9C%85/)、`CAKE`、`FlashQLA`、`CODA`、`ParallelKittens`、`FlashInfer`、`ThunderKittens`、`FlashAttention-3`）、`Serving-KV/`（9，含精读 [`Evolving Infra ✅`](./Infra/Serving-KV/%5BArxiv%202611.12304%5D%20Evolving-Infra%20%28GIT-UIUC-Berkeley-MIT%29%20%E2%9C%85/)、`TideCache`、`Agency`、`DSpark`、`PrfaaS`、`DualPath`、`MegaScale-Infer`、`Mooncake`、`SGLang`）、`Training-RL-Infra/`（9，含精读 [`DSec ✅`](./Infra/Training-RL-Infra/%5BArxiv%202609.22978%5D%20DSec%20%28DeepSeek-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/)、`TideSand`、`Prorsa`、`Full-Pipeline-FP8-RL`、`MegaScale-Omni`、`Laminar`、`AReaL`、`MegaScale-MoE`、`veRL`）、`Quantization/`（6，`SealKV`、`VR-SparseQuant`、`QDA`、`H-Scale`、`SAW-INT4`、`SVDQuant`）与视觉 Token 压缩专题 [`./Infra/Token-Compression/`](./Infra/Token-Compression/README.md)（19 篇全精读 `✅`）五大子方向组织；
- **纯底座能力与防污染评测（`./Evaluation/`，2 篇）**：无工具循环的底座原生能力评测基准，包括预训练外上下文即时学习 `CL-bench` 与反人工插针真实长文证据追踪 `WildTrace`（从 `Agent/Evaluation-Benchmark/` 边界切分迁入）。

> **三层技术栈导航**：底座之上是数字/软环境 Agent 系统与方法主线 [`Agent/`](../Agent/)（Skills / RSI / Harness / Memory / Tool-Use / Evaluation-Benchmark / Domain-Agent / Economic-World-Model），以及物理世界具身智能主线 [`Embodied-AI/`](../Embodied-AI/)（VLA-WM / VLA-RTC / Embodied-Agent）。各子目录收什么、不收什么及跨层关联见对应目录 `README.md`。

## 已收录论文（91 篇，2025-12 – 2026-12 主力 + Infra 51 篇全谱系）

### 1. 语言、全模态底座与底层架构 LLM（`./LLM/`，22 篇）

#### 1.1 旗舰语言、全模态与 Agentic 底座技术报告（14 篇）

| 标题 | 发布 | 机构 | 核心架构 / 技术亮点 | 状态 |
|---|---|---|---|---|
| ⭐ [DeepSeek-V4.1-Flash](./LLM/%5BArxiv%202609.19969%20TR%5D%20DeepSeek-V4.1-Flash%20%28DeepSeek%29%20%E2%AD%90/) | arXiv 2609.19969 (2026-09) | **DeepSeek** | **552B MoE + CED（Prefill 8B / Decode 16B）**：`CSA2` 跨层复用 + FP4 KV 将 HBM KV 压至 **890 B/token**（1/4），SWA Bounded Replay 压至 SSD 1/8 | 基础收录 |
| ⭐ [DeepSeek-V4](./LLM/%5BArxiv%202606.19348%20TR%5D%20DeepSeek-V4%20%28DeepSeek%29%20%E2%AD%90/) | arXiv 2606.19348 (2026-04) | **DeepSeek** | **1.6T-A49B Pro / 284B-A13B Flash**：`CSA+HCA` + `mHC` + `Muon` + 32T 语料；1M 窗比 V3.2 仅需 **27% FLOPs** 与 **10% KV Cache** | 基础收录 |
| ⭐ [DeepSeek-V3.2](./LLM/%5BArxiv%202512.02556%20TR%5D%20DeepSeek-V3.2%20%28DeepSeek%29%20%E2%AD%90/) | arXiv 2512.02556 (2025-12) | **DeepSeek** | **DSA 稀疏注意力 + 可扩展 RL + 大规模 Agentic 任务合成**；`Speciale` 夺 2025 IMO 与 IOI 金牌 | 基础收录 |
| ⭐ [Seed2.0 Model Card](./LLM/%5BArxiv%202607.00248%20TR%5D%20Seed2.0%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2607.00248 (2026-06) | **ByteDance Seed** | **前瞻性评测牵引的旗舰底座**：聚焦真实复杂场景，重点攻克**长尾知识**与**复杂指令遵循**，统筹推理、视觉与搜索能力 | 基础收录 |
| ⭐ [Seed1.8 Model Card](./LLM/%5BArxiv%202603.20633%20TR%5D%20Seed1.8%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2603.20633 (2026-03) | **ByteDance Seed** | **面向通用真实世界 Agency**：统一搜索、代码生成执行与 GUI 交互接口，支持延迟/成本感知推理与可配置思考模式 | 基础收录 |
| ⭐ [Kimi K3](./LLM/%5BArxiv%202607.24653%20TR%5D%20Kimi-K3%20%28Kimi%29%20%E2%AD%90/) | arXiv 2607.24653 (2026-07) | **Moonshot AI (Kimi)** | **2.8T-A104B MoE / 1M 窗 / 原生视觉**：`KDA` + `Attention Residuals` + `Stable LatentMoE`（16/896 专家），缩放效率较 K2 提 **~2.5×** | 基础收录 |
| ⭐ [Kimi K2.5](./LLM/%5BArxiv%202602.02276%20TR%5D%20Kimi-K2.5%20%28Kimi%29%20%E2%AD%90/) | arXiv 2602.02276 (2026-02) | **Moonshot AI (Kimi)** | **Visual Agentic Intelligence**：联合图文预训练/RL + 模型自主导向 **Agent Swarm** 并行编排，最高降低 **4.5×** 延迟 | 基础收录 |
| ⭐ [Qwen3.8-Omni](./LLM/%5BArxiv%202609.25611%20TR%5D%20Qwen3.8-Omni%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) | arXiv 2609.25611 (2026-09) | **Alibaba Qwen** | **1M 窗原生全模态 Agent**（`Qwen3.8-Omni-Flash`）：承接 `Qwen3.8-Next` MoE，文本 Agency 迁移至音视频，配套开源 `Qwen-Live-Harness` & `Qwen-MM-Plugins` | 基础收录 |
| ⭐ [Hunyuan-A13B](./LLM/%5BArxiv%202609.27284%20TR%5D%20Hunyuan-A13B%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2609.27284 (2026-09) | **Tencent Hunyuan** | **80B-A13B 开源 MoE**：20T STEM 强化语料 + SFT/RL + **快/慢双模式思维链**，低激活延迟逼近超大模型能力 | 基础收录 |
| [GLM-5.4 ✅](./LLM/%5BZ.ai%202026%20TR%5D%20GLM-5.4%20%28%E6%99%BA%E8%B0%B1%29%20%E2%9C%85/) | Z.ai 博客/TR (2026-11) | **Zhipu AI (Z.ai)** | **~750B Loop Transformer（`78→106` 等效深度）**：`GLM-5` 续训循环中间 28 层 ×2 轮 + 逐 token `Damp Gate` + `Two-Bank Sparse MLA`（`128-tok` 滑窗）+ Pass 2 零 Indexer 复用（30B `AIME25 +11.3` / 输出 `-14.9%`），迈向「泛 Coding」 | **精读 `✅`（3图+3红框）** |
| ⭐ [GLM-5](./LLM/%5BArxiv%202602.15763%20TR%5D%20GLM-5%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/) | arXiv 2602.15763 (2026-02) | **Zhipu AI / Tsinghua** | **从 Vibe Coding 到 Agentic Engineering**：`DSA` 长窗架构 + 生成/训练完全解耦的**异步 Agent RL 基础设施与算法** | 基础收录 |
| [MiniMax-M4 ✅](./LLM/%5BArxiv%202612.11484%20TR%5D%20MiniMax-M4%20%28MiniMax%29%20%E2%9C%85/) | arXiv 2612.11484 (2026-12) | **MiniMax** | **2.74T-A66B / 1M 原生多模态 MoE**：`MSA2`（128Q/1KV 共享无旋转 V + `B_k=16` 两层前瞻索引）+ `MFlashKV` SSD 卸载（昇腾 950DT **1,589 tps/chip**）+ `MSynth/Mill` + 28 域专家 → `MOPD`（27/30 开源 SOTA） | **精读 `✅`（31图+4红框）** |
| ⭐ [MiniMax-M2 Series](./LLM/%5BArxiv%202605.26494%20TR%5D%20MiniMax-M2%20%28MiniMax%29%20%E2%AD%90/) | arXiv 2605.26494 (2026-05) | **MiniMax** | **229.9B-A9.8B 极小激活**：可执行工作区轨迹 + `Forge`（FIFO/前缀树合并/三层解耦）+ `M2.7` 自主改训练与改脚手架 | 基础收录 |
| ⭐ [Gemma 4](./LLM/%5BArxiv%202607.02770%20TR%5D%20Gemma-4%20%28DeepMind%29%20%E2%AD%90/) | arXiv 2607.02770 (2026-07) | **Google DeepMind** | **2.3B–31B Dense + MoE 原生多模态家族**：12B 采用统一**无编码器（encoder-free）**原始音画 patch 输入，全系集成 thinking mode | 基础收录 |

#### 1.2 注意力、MoE、残差与后训练底层架构（8 篇）

| 标题 | 发布 | 机构 | 核心架构 / 技术亮点 | 状态 |
|---|---|---|---|---|
| ⭐ [Qwen3.8-Next Architecture](./LLM/%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) | arXiv 2608.30320 (2026-08) | **Alibaba Qwen** | **125B-A6B MoE + 51B 主机 n-gram 表**：3:1 `GDN`+`QSA` 微块稀疏 + 四分支 `Gated Residual` + `Muon`，约 **1/9 FLOPs** 逼近 397B-A17B | 基础收录 |
| ⭐ [mHC](./LLM/%5BArxiv%202512.24880%5D%20mHC%20%28DeepSeek%29%20%E2%AD%90/) | arXiv 2512.24880 (2025-12) | **DeepSeek** | **流形约束超连接**：将 Hyper-Connections 连接空间投影到流形上恢复恒等映射属性，解决大规模训练不稳（已落地 `DeepSeek-V4`） | 基础收录 |
| ⭐ [Conditional Memory (Engram)](./LLM/%5BArxiv%202601.07372%5D%20Conditional-Memory-Engram%20%28DeepSeek-%E5%8C%97%E5%A4%A7%29%20%E2%AD%90/) | arXiv 2601.07372 (2026-01) | **DeepSeek** / **PKU** | **条件记忆第二稀疏轴**：O(1) $N$-gram 查表扩至 27B + MoE×Engram **U 型缩放律** + 主机内存预取，NIAH `84.2→97.0`、BBH `+5.0` | 基础收录 |
| ⭐ [Attention Residuals](./LLM/%5BArxiv%202603.15031%20TR%5D%20Attention-Residuals%20%28Kimi%29%20%E2%AD%90/) | arXiv 2603.15031 (2026-03) | **Moonshot AI (Kimi)** | **AttnRes & Block AttnRes**：用跨深度层 outputs 上的内容相关 softmax 注意力替代 PreNorm 固定累加（已落地 `Kimi K3`） | 基础收录 |
| ⭐ [KDA+](./LLM/%5BArxiv%202611.34051%5D%20KDA-Plus%20%28Kimi%29%20%E2%AD%90/) | arXiv 2611.34051 (2026-11) | **Moonshot AI (Kimi)** | **根除线性注意力递归状态爆炸**：基于 `KDA` 对称 delta 更新加入独立擦写门控，证明 **$O(\sqrt{T})$ 状态增长上界**，128K RULER `+6.80` | 基础收录 |
| ⭐ [ID Balancing](./LLM/%5BArxiv%202609.39137%5D%20ID-Balancing%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) | arXiv 2609.39137 (2026-09) | **Alibaba Qwen** | **PID 控制视角统一极稀疏 MoE 均衡**：整合 DeepSeek (I) 与 Kimi K3 (P) 为积分-微分控制器，Top-3-of-768 MaxVio 降 **>50%** | 基础收录 |
| ⭐ [T⁵ Twin-Critic](./LLM/%5BArxiv%202609.32791%5D%20T5-Twin-Critic%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | arXiv 2609.32791 (2026-09) | **Tencent Hunyuan** / **Tsinghua** | **强化中训练单轨 Token 级信用分配**：双评论家条件矩鞍点混合校准，相对无评论家方法均值 **`+7.8%`**、步耗时降 **`-63.4%`** | 基础收录 |
| ⭐ [HiLS-Attention](./LLM/%5BArxiv%202607.02980%5D%20HiLS-Attention%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2607.02980 (2026-07) | **Tencent Hunyuan** | **LM loss 端到端学习分层分块检索**：检索得分直接参与前向融合，实现 **>64× 长度外推**（90% 召回），支持旧模型轻量续训改造 | 基础收录 |

---

### 2. 原生视频与音画交互生成底座（`./Video-Generation/`，10 篇，1 篇 `✅`）

| 标题 | 发布 | 机构 | 核心架构 / 技术亮点 | 状态 |
|---|---|---|---|---|
| ⭐ [Scaling Diffusion RL ✅](./Video-Generation/%5BArxiv%202612.26994%5D%20Scaling-Diffusion-RL%20%28NUS-%E5%BF%AB%E6%89%8B-%E6%B8%AF%E7%A7%91%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) | arXiv 2612.26994 (2026-12) | **NUS** / **Kling AI** / **HKUST** | **扩散/视频 RL 统一机理与高噪稀疏配方**：以 `Signed MSE` 输出力→响应率 $\kappa_F$→保留率 $\gamma$ 打通 Reverse/Forward/Mixed RL，形式化 `Flow-GRPO-Fast`、提出 `DiffusionART-Flash`（更新采样对省 **8×**）与 `MiniMax-H3` 64 卡音视频配方 | **精读 `✅`（19图+5红框）** |
| ⭐ [Causal-rCM](./Video-Generation/%5BArxiv%202606.25473%20TR%5D%20Causal-rCM%20%28NVIDIA-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | arXiv 2606.25473 (2026-06) | **NVIDIA** / **Tsinghua** | **流式自回归视频少步蒸馏开源配方**：统一 Teacher-Forcing sCM 与 Self-Forcing DMD，实现实时 **1–2 步**交互流生成 | 基础收录 |
| ⭐ [Wan-Streamer](./Video-Generation/%5BArxiv%202606.25041%5D%20Wan-Streamer%20%28%E9%98%BF%E9%87%8C%29%20%E2%AD%90/) | arXiv 2606.25041 / 2607.04443 | **Alibaba Wan** | **端到端实时全双工音视频交互底座**：`v0.1` 抛弃级联、`v0.2` 用 `Thinker-Performer + Ulysses` 推理扩至 **4× 分辨率 + 30 FPS** | 基础收录 |
| ⭐ [Wan-Move](./Video-Generation/%5BNeurIPS%202025%5D%20Wan-Move%20%28%E9%98%BF%E9%87%8C-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | NeurIPS 2025 (`2512.08765`) | **Alibaba Wan** / **Tsinghua** | **零架构改动潜空间轨迹引导**：稠密点轨迹传播首帧特征注入 `Wan-I2V-14B`，已从待读清单正式入库 | 基础收录 |
| ⭐ [Wan-Weaver](./Video-Generation/%5BCVPR%202026%5D%20Wan-Weaver%20%28%E9%98%BF%E9%87%8C-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | CVPR 2026 (`2603.25706`) | **Alibaba Wan** / **Tsinghua** | **图文交错长程生成解耦训练**：`Planner`（文本代理规划）× `Visualizer`（参考图渲染），摆脱原生交错语料依赖 | 基础收录 |
| ⭐ [Seedance 2.0](./Video-Generation/%5BArxiv%202604.14148%20TR%5D%20Seedance-2.0%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2604.14148 (2026-04) | **ByteDance Seed** | **四模态输入原生音视频联合生成**：支持文本/图像/音频/视频联合参考与编辑（最多 3 视频+9 图+3 音频），4–15s 原生 480p/720p + `Fast` | 基础收录 |
| ⭐ [Seedance 1.5 pro](./Video-Generation/%5BArxiv%202512.13507%20TR%5D%20Seedance-1.5-Pro%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2512.13507 (2025-12) | **ByteDance Seed** | **双分支 DiT + 跨模态联合模块**：多阶段 SFT + 多维奖励 RLHF + **>10× 推理加速**，强化方言口型同步与电影级运镜 | 基础收录 |
| ⭐ [Kling-Omni](./Video-Generation/%5BArxiv%202512.16776%20TR%5D%20Kling-Omni%20%28%E5%BF%AB%E6%89%8B%29%20%E2%AD%90/) | arXiv 2512.16776 / 2611.04916 | **Kuaishou Kling** | **生成/编辑/推理统一架构 + 理解栈洞察**：`2611.04916` 揭示瓶颈在语义控制而非像素，`Reference-Grounded Captioning` + PE-RL | 基础收录 |
| ⭐ [Vidu S3](./Video-Generation/%5BArxiv%202612.05429%5D%20Vidu-S3%20%28%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | arXiv 2612.05429 (2026-12) | **Shengshu** / **Tsinghua** | **开源消费级 GPU 1080p 实时双目交互家族**：含 `S3-Avatar` / `S3-Editing` / `S3-Game`（Agent 写规则代码 + 视频流实时渲染） | 基础收录 |
| ⭐ [LTX-2](./Video-Generation/%5BArxiv%202601.03233%5D%20LTX-2%20%E2%AD%90/) | arXiv 2601.03233 (2026-01) | Lightricks | **19B 非对称双流开源音画联合模型**：14B 视频流 + 5B 音频流双向交叉注意力 + 跨模态 AdaLN + 多尺度推理加速 | 基础收录 |

---

### 3. 物理世界模型与交互仿真引擎（`./World-Model/`，6 篇）

| 标题 | 发布 | 机构 | 核心架构 / 技术亮点 | 状态 |
|---|---|---|---|---|
| [Atlas ✅](./World-Model/%5BArxiv%202612.12474%20TR%5D%20Atlas%20%28World%20Labs%29%20%E2%9C%85/) | arXiv 2612.12474 (2026-12) | **World Labs** *(李飞飞组)* | **14B 单流自回归块因果 DiT 统一重建与生成**：`RICE` 逐 patch $\mathrm{SE}(3)$ 编码 + `Scale anchors` + 分层/位逆序千帧推理 + 8 步 SGF 蒸馏，Orbia **85.8** / 2–128 视角 NVS & `Atlas-3D` 全胜 | **精读 `✅`（31图+3红框）** |
| ⭐ [Cosmos 3](./World-Model/%5BArxiv%202606.02800%20TR%5D%20Cosmos-3%20%28NVIDIA%29%20%E2%AD%90/) | arXiv 2606.02800 (2026-06) | **NVIDIA** | **全模态物理世界底座**：统一 **Mixture-of-Transformers（MoT）** 融合视觉/音频/动作预测与世界模拟，全开源代码权重 | 基础收录 |
| ⭐ [Cosmos Interactive Sim](./World-Model/%5BArxiv%202611.06627%5D%20Cosmos-Interactive-Sim%20%28NVIDIA%29%20%E2%AD%90/) | arXiv 2611.06627 (2026-11) | **NVIDIA** | **实时动作条件交互仿真引擎**：支持纯神经渲染与外部物理状态神经渲染双轨闭环（相机漫游/机器人/自动驾驶） | 基础收录 |
| ⭐ [Lyra 2.0](./World-Model/%5BArxiv%202604.13036%5D%20Lyra-2.0%20%28NVIDIA%29%20%E2%AD%90/) | arXiv 2604.13036 (2026-04) | **NVIDIA** | **持久可探索 3D 世界生成**：3D 几何仅做空间帧路由 + 退化历史抗漂移训练，根治长程漫游空间遗忘 | 基础收录 |
| ⭐ [Qwen-RobotWorld](./World-Model/%5BArxiv%202606.17030%20TR%5D%20Qwen-RobotWorld%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) | arXiv 2606.17030 (2026-06) | **Alibaba Qwen** | **60 层双流 MMDiT + 语言统一动作界面**：冻结 VLM 耦合视频 VAE + 8.6M 动作-视频语料，兼做合成增强与策略虚拟评估器 | 基础收录 |
| ⭐ [VideoWorld 2](./World-Model/%5BArxiv%202602.10102%5D%20VideoWorld-2%20%28%E8%85%BE%E8%AE%AF%29%20%E2%AD%90/) | arXiv 2602.10102 (2026-02) | **Tencent** | **动作动力学与视觉外观解耦（dLDM）**：预训练扩散管像素细节，潜动力学潜码专注因果动作迁移与长程规划（已开源） | 基础收录 |

---

### 4. 底座算子内核、KV 服务、训练沙盒与压缩量化 Infra（`./Infra/`，51 篇，22 篇 `✅`）

按五大正交子方向系统收录底座训推与效率基础设施（完整 51 篇目录表见 [Infra/README.md](./Infra/README.md)）：

| 子方向 / 代表条目 | 发布 | 机构 | 核心系统机制 / 技术收益 | 状态 |
|---|---|---|---|---|
| 🔧 [**Kernels-Compilation**](./Infra/Kernels-Compilation/README.md)（8 篇）：[µSmith ✅](./Infra/Kernels-Compilation/%5BArxiv%202612.02898%5D%20muSmith%20%28NVIDIA-UToronto%29%20%E2%9C%85/) · [CAKE](./Infra/Kernels-Compilation/%5BArxiv%202608.12629%5D%20CAKE%20%28NVIDIA-CMU%29/) · [FlashQLA](./Infra/Kernels-Compilation/%5BArxiv%202611.32039%5D%20FlashQLA%20%28%E9%98%BF%E9%87%8CQwen%29/) · [CODA](./Infra/Kernels-Compilation/%5BArxiv%202605.19269%5D%20CODA%20%28MIT-Princeton%29/) · [ParallelKittens](./Infra/Kernels-Compilation/%5BMLSys%202026%5D%20ParallelKittens%20%28Stanford%29/) · [FlashInfer](./Infra/Kernels-Compilation/%5BMLSys%202025%5D%20FlashInfer%20%28UW-CMU-NVIDIA%29/) · [ThunderKittens](./Infra/Kernels-Compilation/%5BICLR%202025%5D%20ThunderKittens%20%28Stanford%29/) · [FlashAttention-3](./Infra/Kernels-Compilation/%5BNeurIPS%202024%5D%20FlashAttention-3%20%28Colfax-NVIDIA-Together%29/) | 2024 – 2026 | **NVIDIA** / **Stanford** / **MIT** / **Qwen** / **UW** / **CMU** | 从 Hopper TMA/WGMMA（FA-3 `740 TFLOPs/s`）、Tile/多卡 DSL（ThunderKittens/ParallelKittens）与百万窗 GDN 并行（FlashQLA `4.8×`），演进至 `CAKE` 编译器–Agent 共设计（KDA `2.05×`）与 `µSmith` 整机源码级特化工厂（GB300 同交互吞吐最高 **16.0×**） | 1 篇 `✅` + 7 篇收录 |
| 🌐 [**Serving-KV**](./Infra/Serving-KV/README.md)（9 篇）：[Evolving Infra ✅](./Infra/Serving-KV/%5BArxiv%202611.12304%5D%20Evolving-Infra%20%28GIT-UIUC-Berkeley-MIT%29%20%E2%9C%85/) · [TideCache](./Infra/Serving-KV/%5BArxiv%202611.26619%5D%20TideCache%20%28MIT-ETH-UCSD%29/) · [Agency](./Infra/Serving-KV/%5BArxiv%202611.12122%5D%20Agent-Harness-SysOpt%20%28Berkeley%29/) · [DSpark](./Infra/Serving-KV/%5BArxiv%202607.05147%5D%20DSpark%20%28DeepSeek-%E5%8C%97%E5%A4%A7%29/) · [PrfaaS](./Infra/Serving-KV/%5BArxiv%202604.15039%5D%20Prefill-as-a-Service%20%28Kimi-%E6%B8%85%E5%8D%8E%29/) · [DualPath](./Infra/Serving-KV/%5BArxiv%202602.21548%5D%20DualPath%20%28DeepSeek-%E5%8C%97%E5%A4%A7-%E6%B8%85%E5%8D%8E%29/) · [MegaScale-Infer](./Infra/Serving-KV/%5BSIGCOMM%202025%5D%20MegaScale-Infer%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29/) · [Mooncake](./Infra/Serving-KV/%5BFAST%202025%5D%20Mooncake%20%28Kimi-%E6%B8%85%E5%8D%8E%29/) · [SGLang](./Infra/Serving-KV/%5BNeurIPS%202024%5D%20SGLang%20%28Berkeley-Stanford%29/) | 2023 – 2026 | **Berkeley** / **MIT** / **DeepSeek** / **Kimi** / **Seed** / **Tsinghua** | 覆盖 RadixAttention 前缀树、KVCache-centric PD 分离（Mooncake）、AF 分离（MegaScale-Infer）、Storage 双路径（DualPath）、跨区以太网 PrfaaS、混合流式缓存（TideCache）、DSpark 投机（`+60%–85%`）、Harness 中间层砍费 `35%`（Agency）与 **6.2 s** 对称切相 Agent 自适应服务（`Evolving Infra` P95 TTFT **-13.92×**） | 1 篇 `✅` + 8 篇收录 |
| 🚀 [**Training-RL-Infra**](./Infra/Training-RL-Infra/README.md)（9 篇）：[DSec ✅](./Infra/Training-RL-Infra/%5BArxiv%202609.22978%5D%20DSec%20%28DeepSeek-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) · [TideSand](./Infra/Training-RL-Infra/%5BArxiv%202611.31118%5D%20TideSand%20%28Berkeley%29/) · [Prorsa](./Infra/Training-RL-Infra/%5BArxiv%202610.16592%5D%20Prorsa%20%28%E5%8C%97%E5%A4%A7-%E5%B0%8F%E7%B1%B3%29/) · [Full-Pipeline-FP8-RL](./Infra/Training-RL-Infra/%5BArxiv%202609.22870%5D%20Full-Pipeline-FP8-RL%20%28UW-%E5%AD%97%E8%8A%82Seed%29/) · [MegaScale-Omni](./Infra/Training-RL-Infra/%5BArxiv%202605.08962%5D%20MegaScale-Omni%20%28%E5%AD%97%E8%8A%82Seed-%E4%B8%8A%E4%BA%A4%29/) · [Laminar](./Infra/Training-RL-Infra/%5BArxiv%202510.12633%5D%20Laminar%20%28%E6%B8%AF%E5%A4%A7-%E5%AD%97%E8%8A%82Seed%29/) · [AReaL](./Infra/Training-RL-Infra/%5BNeurIPS%202025%5D%20AReaL%20%28%E6%B8%85%E5%8D%8E-%E8%9A%82%E8%9A%81%29/) · [MegaScale-MoE](./Infra/Training-RL-Infra/%5BEuroSys%202026%5D%20MegaScale-MoE%20%28%E5%8C%97%E5%A4%A7-%E5%AD%97%E8%8A%82Seed%29/) · [HybridFlow-veRL](./Infra/Training-RL-Infra/%5BEuroSys%202025%5D%20HybridFlow-veRL%20%28%E6%B8%AF%E5%A4%A7-%E5%AD%97%E8%8A%82%29/) | 2024 – 2026 | **DeepSeek** / **Seed** / **Berkeley** / **Tsinghua** / **PKU** / **Xiaomi** | 覆盖混合控制器 `veRL`、千卡 MoE/Omni 预训练、`AReaL`→`Laminar` 轨迹级异步 RL、`Calibrated Clipping` 全链路 FP8 RL、`Prorsa` 采样动态 PD（最高 `7.3×`）、`TideSand` 保真沙盒超分（偏差 `-19×`）与 `DSec` 十万并发沙盒云（>380K 并发 / `pmem+FPR` **-40.2%** 峰值内存） | 1 篇 `✅` + 8 篇收录 |
| 🗜️ [**Quantization**](./Infra/Quantization/README.md)（6 篇）：[SealKV](./Infra/Quantization/%5BArxiv%202612.02036%5D%20SealKV%20%28Princeton-Amazon%29/) · [VR-SparseQuant](./Infra/Quantization/%5BArxiv%202611.25717%5D%20VR-SparseQuant%20%28Nebius-MIT%29/) · [QDA](./Infra/Quantization/%5BArxiv%202611.23388%5D%20QDA%20%28MIT-NVIDIA%29/) · [H-Scale](./Infra/Quantization/%5BArxiv%202608.28113%5D%20H-Scale%20%28%E9%98%BF%E9%87%8CQwen%29/) · [SAW-INT4](./Infra/Quantization/%5BArxiv%202604.19157%5D%20SAW-INT4%20%28Together%29/) · [SVDQuant](./Infra/Quantization/%5BICLR%202025%20Spotlight%5D%20SVDQuant%20%28MIT-NVIDIA%29/) | 2024 – 2026 | **MIT** / **NVIDIA** / **Princeton** / **Qwen** / **Together** | 覆盖 DiT W4A4 `SVDQuant (Nunchaku)`、Paged 服务实证 `SAW-INT4`、`NVFP4` 二阶缩放 `H-Scale`、Agent 闭环搜索 `QDA`（320B 恢复 98.3%）、Vera Rubin 2:4 稀疏 FP4 `VR-SparseQuant` 与免校准 2-bit 格型 KV 压缩 `SealKV`（**6.6×** 省 KV / **3.44×** 解码） | 基础收录 6 篇 |
| 📦 [**Token-Compression 专题**](./Infra/Token-Compression/README.md)（19 篇） | 2024 – 2026 | PKU / THU / ZJU / NUS / 华为 / 字节 / 腾讯 / 阿里 等 | MLLM 视觉 Token 剪枝、融合与长视频显存优化：含 `FastV`、`SparseVLM`、`CDPruner`、`IDPruner`、`VScan`、`PyramidDrop`、`VisionZip` 及全景综述 | **19 篇全 `✅`** |

---

### 5. 纯底座能力与防污染评测（`./Evaluation/`，2 篇）

严格限定无工具循环的底座原生能力评测基准（三层评测边界对照见 [Evaluation/README.md](./Evaluation/README.md)）：

| 标题 | 发布 | 机构 | 核心评测机制与关键发现 | 状态 |
|---|---|---|---|---|
| ⭐ [CL-bench](./Evaluation/%5BArxiv%202602.03587%5D%20CL-bench%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E5%A4%8D%E6%97%A6%29%20%E2%AD%90/) | arXiv 2602.03587 / `2604.27043` | **Tencent Hunyuan** / 复旦 NLP | **剥离预训练记忆测上下文现场学习**：500 上下文 / 1,899 题 / 31,607 Rubric（含日常版 `CL-bench Life`）；前沿模型均值仅 **17.2%**（生活版 **13.8%**） | 基础收录 |
| ⭐ [WildTrace](./Evaluation/%5BArxiv%202607.09328%5D%20WildTrace%20%28%E9%98%BF%E9%87%8CQwen-%E6%B8%AF%E7%A7%91%E5%A4%A7%29%20%E2%AD%90/) | arXiv 2607.09328 (2026-07) | **Alibaba Qwen** / HKUST | **反人工插针自然长文证据追踪**：214 篇真实长文档 × Source-First 7 类因果链 × 线索必要性消融门控（481 任务） | 基础收录 |

---

## 跨层与跨子方向关联

- **底座层内部联动（`LLM/` ↔ `Infra/` ↔ `Evaluation/`）**：`FlashQLA` 加速 [Qwen3.8-Next-Arch](./LLM/%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 与 [KDA+](./LLM/%5BArxiv%202611.34051%5D%20KDA-Plus%20%28Kimi%29%20%E2%AD%90/) 百万窗线性注意力；`DSpark` 为 [DeepSeek-V4](./LLM/%5BArxiv%202606.19348%20TR%5D%20DeepSeek-V4%20%28DeepSeek%29%20%E2%AD%90/) 提供高并发投机解码；`WildTrace` 与 `CL-bench` 校验百万窗底座的真实分析读写上限。
- **向上支撑 [Agent/](../Agent/) 主线**：
  - `Engram` / `Qwen3.8-Next`（预训练静态查表）↔ [Agent/Memory](../Agent/Memory/) 的 [Titans](../Agent/Memory/%5BArxiv%202501.00663%5D%20Titans%20%28Google%29%20%E2%9C%85%E2%AD%90/) 与 [In-Place TTT](../Agent/Memory/%5BICLR%202026%5D%20In-Place%20TTT%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/)（推理期动态测试时写入）；
  - `Seed1.8` / `Seed2.0` / `Qwen3.8-Omni` / `GLM-5` / `MiniMax-M2` ↔ [Agent/Harness](../Agent/Harness-RSI/)、[Agent/Skills](../Agent/Skills/)、[Agent/Tool-Use](../Agent/Tool-Use/) 与 [Agent/RSI](../Agent/Harness-RSI/)；
  - `CL-bench` / `WildTrace` ↔ [Agent/Evaluation-Benchmark](../Agent/Evaluation-Benchmark/)（Agent 闭环任务、Skills 净收益与 `Harness Tax`）。
- **向上支撑 [Embodied-AI/](../Embodied-AI/) 主线**：`World-Model/` 与 `Video-Generation/` 的通用物理世界底座（`Cosmos 3`、`Cosmos Interactive Sim`、`Qwen-RobotWorld`、`VideoWorld 2`、`Wan-Move`、`Seedance 2.0`），与 [Embodied-AI/VLA-WM](../Embodied-AI/VLA-WM/) 中具身 VLA / 动作世界模型（[Cosmos Policy](../Embodied-AI/VLA-WM/%5BArxiv%202601.16163%5D%20Cosmos-Policy%20%28NVIDIA-Stanford%29%20%E2%9C%85%E2%AD%90/)、[Ctrl-World](../Embodied-AI/VLA-WM/%5BICLR%202026%5D%20Ctrl-World%20%28Stanford-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85%E2%AD%90/)、[Motus](../Embodied-AI/VLA-WM/%5BArxiv%202512.13030%5D%20Motus%20%28%E6%B8%85%E5%8D%8E-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/)）形成从底座世界生成到真机策略执行的完整链路；`Video-Generation/` 的 [Scaling Diffusion RL ✅](./Video-Generation/%5BArxiv%202612.26994%5D%20Scaling-Diffusion-RL%20%28NUS-%E5%BF%AB%E6%89%8B-%E6%B8%AF%E7%A7%91%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) 进一步把扩散 RL 机理与少步蒸馏兼容性边界对接至 `World-Model/`（`Atlas`、`Cosmos 3`）、`Embodied-AI/VLA-WM/` 后训练及 [`Infra/Training-RL-Infra`](./Infra/Training-RL-Infra/README.md)；`Infra/Token-Compression` 与 [ME-VLM](../Embodied-AI/Embodied-Agent/%5BArxiv%202609.24526%20TR%5D%20ME-VLM%20%28%E7%90%86%E6%83%B3%E6%B1%BD%E8%BD%A6%29%20%E2%AD%90/) 端侧视觉压缩呼应。
