![Paper Reading Banner](./banner.png)

# Paper Reading 📚

Eason 的文献阅读仓库，按 **Foundation Models**（底座模型与架构 / 训推 Infra / 纯底座评测）、**Agent**（数字环境系统、技能与自进化）与 **Embodied AI**（具身智能与机器人控制）三大长期主线组织。每篇精读论文保留原文 + 内嵌批注，通读论文配原图编号红框图解与核心结果核验。

> **2026-11-29 起在 Zotero 里读论文。** 条目、PDF、高亮和短笔记都在 Zotero 个人库（按课题分 collection，PDF 放 Dropbox `Zotero-PDF/`），agent 通过 Zotero 本地 API 维护。本仓库保存逐节批读笔记，并由 Zotero 导出镜像到 [`zotero-export/`](./zotero-export/)；仓库目录和 Zotero 条目的对照见 [`zotero/INDEX.md`](./zotero/INDEX.md)，分工和每台机器的设置见 [`zotero/README.md`](./zotero/README.md)。仓库里不再放 PDF。

## 为什么有这个仓库

要读的论文很多，难的不是读，而是读完留不下来：读过的找不到，理解了的没归档，归档了的做项目时用不上。这个仓库把「读 → 理解 → 归档 → 用得上」交给 agent 跑成一条流水线，每篇论文读完都留下能检索的东西。

| 环节 | 怎么做 | 留下什么 |
|---|---|---|
| 快速拆解 | 丢一个 arXiv 号，agent 用 `paper-reading` 技能解析全文、讲清楚，需要时逐节批读 | 全文 `full.md`、逐节批读 `sections/`、红框图解 |
| 自动归类 | 按 `Foundation-Models` / `Agent` / `Embodied-AI` 三层主线放进对应目录和 Zotero collection，首页索引同步更新 | 课题目录、索引表 |
| 标出用处 | 每篇卡片写明哪个模块或做法对我们哪个方向的哪件事有用 | 卡片里的「对我们的用处」 |
| 经验回流 | 读出来的读法、写法、画图做法记账，攒够了改进技能 | [LESSONS.md](./LESSONS.md)、[FIGURES.md](./FIGURES.md) |

三个定位：

1. **三大长期主线（自底向上正交分层）：Foundation Models、Agent 与 Embodied AI。**
   - [`Foundation-Models/`](./Foundation-Models/)（5 个正交子方向：`LLM/`、`Video-Generation/`、`World-Model/`、`Infra/`、`Evaluation/`）：近一年大厂旗舰底座与底层架构、算子并行与视觉 Token 压缩基础设施，以及无工具循环的纯底座评测；
   - [`Agent/`](./Agent/)（8 个子方向：`Multi-Agent/`、`Skills/`、`Harness-RSI/`、`Memory/`、`Tool-Use/`、`Evaluation-Benchmark/`、`Domain-Agent/`、`Economic-World-Model/`）：数字环境智能体系统、方法与闭环评测；
   - [`Embodied-AI/`](./Embodied-AI/)（3 个子方向：`VLA-WM/`、`VLA-RTC/`、`Embodied-Agent/`）：物理世界具身策略、动作世界模型、实时分块与机器人 Agent。
2. **一个课题读到啃透为止。** 同一课题的论文在同一个会话里接着读，上下文一直攒着，不读一篇收一篇。
3. **这是后续工作的语料库。** 全文、批读和图解都按固定结构留痕，写论文、做实验、让 agent 检索时直接拿来用。

想知道仓库现在读到什么程度，跑 `python3 scripts/repo_status.py`：每个课题的篇数、批读深度、索引漏列和检查警告都是现查的。

## 怎么用这个仓库

- **放论文**：把 arXiv 号、DOI 或 PDF 丢给 agent，说清要「收录」还是「批读」。agent 先在 Zotero 建条目，再把笔记写进对应课题目录，读完自动提交并推到 `main`。
- **读图**：架构图、方法图在原图副本上打编号红框逐框讲；读到画得好的图记进 [FIGURES.md](./FIGURES.md)，作为画图参考图库的候选。
- **经验回流**：每篇读完把学到的读法、写法、画图做法记进 [LESSONS.md](./LESSONS.md)，攒够了给技能库 [agent-skills](https://github.com/EasonAI-5589/agent-skills) 开 PR。技能都在技能库，本仓库不放技能。
- **关注追踪**：按 **「国内 5+1 × 国外 7 家（L1 掌门 → L2 一线高频署名 TL）× 顶级高校 PI」** 组织的追踪树见 [WATCHLIST.md](./WATCHLIST.md)，配套一键雷达 `python3 scripts/radar_arxiv.py --org google --days 30`（配置见 [scripts/watchlist_anchors.json](./scripts/watchlist_anchors.json)）。
- agent 的完整约定见 [AGENTS.md](./AGENTS.md)，批读格式见 [docs/batch-reading-format.md](./docs/batch-reading-format.md)。

---

## 课题列表

### 🏗 Foundation Models（基础模型、底层架构、Infra 与底座评测，91 篇 = LLM 22 + Video-Generation 10 + World-Model 6 + Infra 51 + Evaluation 2）
以 **近一年（2025-12 – 2026-12）** 大厂旗舰技术报告与架构论文为骨干，按 5 个正交子目录组织：`./LLM/`（旗舰底座 14 + 注意力/MoE/残差/后训练架构 8）、`./Video-Generation/`（10，1 篇 `✅`）、`./World-Model/`（6）、`./Infra/`（`Kernels-Compilation/` 8 + `Serving-KV/` 9 + `Training-RL-Infra/` 9 + `Quantization/` 6 + [`Token-Compression/`](./Foundation-Models/Infra/Token-Compression/README.md) 19 篇全 `✅`，共 51 篇，22 篇 `✅`）与 `./Evaluation/`（纯底座原生能力评测 2）；完整分节总表见 [Foundation-Models/README.md](./Foundation-Models/README.md)。

| 方向 / 代表条目 | 发布 | 机构 | 核心架构与技术亮点 |
|---|---|---|---|
| ⭐ [Seed2.0](Foundation-Models/LLM/%5BArxiv%202607.00248%20TR%5D%20Seed2.0%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) · ⭐ [Seed1.8](Foundation-Models/LLM/%5BArxiv%202603.20633%20TR%5D%20Seed1.8%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | 2607 / 2603 | **ByteDance Seed** | **LLM/Agentic 旗舰底座** - 前瞻性真实评测牵引长尾知识与复杂指令，统一搜索/代码/GUI 接口与可配置思考模式 |
| ⭐ [DeepSeek-V4.1-Flash](Foundation-Models/LLM/%5BArxiv%202609.19969%20TR%5D%20DeepSeek-V4.1-Flash%20%28DeepSeek%29%20%E2%AD%90/) · ⭐ [V4](Foundation-Models/LLM/%5BArxiv%202606.19348%20TR%5D%20DeepSeek-V4%20%28DeepSeek%29%20%E2%AD%90/) · ⭐ [V3.2](Foundation-Models/LLM/%5BArxiv%202512.02556%20TR%5D%20DeepSeek-V3.2%20%28DeepSeek%29%20%E2%AD%90/) | 2609 / 2606 / 2512 | **DeepSeek** | **百万上下文极致效率** - `CED` 非对称激活（Prefill 8B/Decode 16B）+ `CSA2`+FP4 将 HBM KV 压至 1/4、`V4` 1M 窗 FLOPs 降至 27% |
| ⭐ [Kimi K3](Foundation-Models/LLM/%5BArxiv%202607.24653%20TR%5D%20Kimi-K3%20%28Kimi%29%20%E2%AD%90/) · ⭐ [Kimi K2.5](Foundation-Models/LLM/%5BArxiv%202602.02276%20TR%5D%20Kimi-K2.5%20%28Kimi%29%20%E2%AD%90/) | 2607 / 2602 | **Moonshot AI (Kimi)** | **2.8T-A104B + Agent Swarm** - `KDA`+`AttnRes`+`LatentMoE` 提 2.5× 缩放效率，并发 Swarm 降延迟 4.5× |
| ⭐ [Hunyuan-A13B](Foundation-Models/LLM/%5BArxiv%202609.27284%20TR%5D%20Hunyuan-A13B%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) · [GLM-5.4 ✅](Foundation-Models/LLM/%5BZ.ai%202026%20TR%5D%20GLM-5.4%20%28%E6%99%BA%E8%B0%B1%29%20%E2%9C%85/) · ⭐ [GLM-5](Foundation-Models/LLM/%5BArxiv%202602.15763%20TR%5D%20GLM-5%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/) · [MiniMax-M4 ✅](Foundation-Models/LLM/%5BArxiv%202612.11484%20TR%5D%20MiniMax-M4%20%28MiniMax%29%20%E2%9C%85/) · ⭐ [MiniMax-M2](Foundation-Models/LLM/%5BArxiv%202605.26494%20TR%5D%20MiniMax-M2%20%28MiniMax%29%20%E2%AD%90/) | 2611 / 2609 / 2602 / 2612 / 2605 | **Tencent** / **Zhipu** / **MiniMax** | **轻量高效与算力协同旗舰** - 80B-A13B 快慢双模 CoT / `GLM-5.4` 750B Loop Transformer（28层×2循环+`Damp Gate`+混合滑窗 KV+索引复用，30B `AIME25 +11.3`） / `GLM-5` 异步解耦 RL / `M4`（2.74T-A66B / 1M）`MSA2+MFlashKV` 昇腾 950DT 1,589 tps/chip + 28 专家→MOPD（27/30 开源 SOTA） / `M2` 自改脚手架 |
| ⭐ [Qwen3.8-Omni](Foundation-Models/LLM/%5BArxiv%202609.25611%20TR%5D%20Qwen3.8-Omni%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) · ⭐ [Gemma 4](Foundation-Models/LLM/%5BArxiv%202607.02770%20TR%5D%20Gemma-4%20%28DeepMind%29%20%E2%AD%90/) | 2609 / 2607 | **Qwen** / **DeepMind** | **原生全模态底座** - `Qwen3.8-Omni` 1M 窗全模态+`Live-Harness` / `Gemma 4` 12B encoder-free |
| ⭐ [Qwen3.8-Next](Foundation-Models/LLM/%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) · ⭐ [mHC](Foundation-Models/LLM/%5BArxiv%202512.24880%5D%20mHC%20%28DeepSeek%29%20%E2%AD%90/) · ⭐ [Engram](Foundation-Models/LLM/%5BArxiv%202601.07372%5D%20Conditional-Memory-Engram%20%28DeepSeek-%E5%8C%97%E5%A4%A7%29%20%E2%AD%90/) · ⭐ [AttnRes](Foundation-Models/LLM/%5BArxiv%202603.15031%20TR%5D%20Attention-Residuals%20%28Kimi%29%20%E2%AD%90/) · ⭐ [KDA+](Foundation-Models/LLM/%5BArxiv%202611.34051%5D%20KDA-Plus%20%28Kimi%29%20%E2%AD%90/) · ⭐ [ID Balancing](Foundation-Models/LLM/%5BArxiv%202609.39137%5D%20ID-Balancing%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) · ⭐ [T⁵](Foundation-Models/LLM/%5BArxiv%202609.32791%5D%20T5-Twin-Critic%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) · ⭐ [HiLS](Foundation-Models/LLM/%5BArxiv%202607.02980%5D%20HiLS-Attention%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | 2512 – 2611 | **Qwen** / **DeepSeek** / **Kimi** / **Hunyuan** | **LLM 底层架构与后训练突破（8 篇）** - 混合 GDN+QSA / `mHC`&`AttnRes` 残差重构 / `Engram` 主机查表 / `KDA+` $O(\sqrt{T})$ 稳定态 / MoE PID 控制 / `T⁵` 强化中训练 |
| [Atlas ✅](Foundation-Models/World-Model/%5BArxiv%202612.12474%20TR%5D%20Atlas%20%28World%20Labs%29%20%E2%9C%85/) | 2612 | **World Labs** *(李飞飞组)* | **World-Model · 统一重建与生成的自回归世界模型** - 14B 块因果 DiT + `RICE` 逐 patch $\mathrm{SE}(3)$ 编码 + `Scale anchors` + 8 步 SGF 蒸馏，Orbia **85.8**、2–128 视角 NVS & `Atlas-3D` 全面领跑 |
| ⭐ [Scaling Diffusion RL ✅](Foundation-Models/Video-Generation/%5BArxiv%202612.26994%5D%20Scaling-Diffusion-RL%20%28NUS-%E5%BF%AB%E6%89%8B-%E6%B8%AF%E7%A7%91%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) | 2612 | **NUS** / **Kling AI** / **HKUST** | **Video-Generation · 扩散/视频 RL 统一机理与规模化配方** - Signed MSE 输出力→单样本响应率 $\kappa_F$→聚合保留率 $\gamma$，提出 `Flow-GRPO-Fast` / `DiffusionART-Flash`（更新采样对省 **8×**）与 `MiniMax-H3` 64 卡音视频全参 RL 配方 |
| ⭐ [Cosmos 3](Foundation-Models/World-Model/%5BArxiv%202606.02800%20TR%5D%20Cosmos-3%20%28NVIDIA%29%20%E2%AD%90/) · ⭐ [Cosmos Sim](Foundation-Models/World-Model/%5BArxiv%202611.06627%5D%20Cosmos-Interactive-Sim%20%28NVIDIA%29%20%E2%AD%90/) · ⭐ [Lyra 2.0](Foundation-Models/World-Model/%5BArxiv%202604.13036%5D%20Lyra-2.0%20%28NVIDIA%29%20%E2%AD%90/) · ⭐ [Causal-rCM](Foundation-Models/Video-Generation/%5BArxiv%202606.25473%20TR%5D%20Causal-rCM%20%28NVIDIA-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | 2604 – 2611 | **NVIDIA** / **Tsinghua** | **World-Model & Video-Generation：NVIDIA 物理世界矩阵** - `Cosmos 3` MoT 全模态底座 / 双轨实时交互仿真 / 3D 几何空间帧路由抗漂移 / 1–2 步流式少步蒸馏 |
| ⭐ [Qwen-RobotWorld](Foundation-Models/World-Model/%5BArxiv%202606.17030%20TR%5D%20Qwen-RobotWorld%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) · ⭐ [Wan-Streamer](Foundation-Models/Video-Generation/%5BArxiv%202606.25041%5D%20Wan-Streamer%20%28%E9%98%BF%E9%87%8C%29%20%E2%AD%90/) · ⭐ [Wan-Move](Foundation-Models/Video-Generation/%5BNeurIPS%202025%5D%20Wan-Move%20%28%E9%98%BF%E9%87%8C-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) · ⭐ [Wan-Weaver](Foundation-Models/Video-Generation/%5BCVPR%202026%5D%20Wan-Weaver%20%28%E9%98%BF%E9%87%8C-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | 2512 – 2607 | **Alibaba Qwen & Wan** / **Tsinghua** | **World-Model & Video-Generation：阿里 Qwen/Wan 矩阵** - 60 层双流语言条件世界模型 / 全双工 30FPS 实时音画交互 / 零结构改动潜空间运动轨迹控制 / 文本代理交错生成解耦 |
| ⭐ [Seedance 2.0](Foundation-Models/Video-Generation/%5BArxiv%202604.14148%20TR%5D%20Seedance-2.0%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) · ⭐ [1.5 Pro](Foundation-Models/Video-Generation/%5BArxiv%202512.13507%20TR%5D%20Seedance-1.5-Pro%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) · ⭐ [Kling-Omni](Foundation-Models/Video-Generation/%5BArxiv%202512.16776%20TR%5D%20Kling-Omni%20%28%E5%BF%AB%E6%89%8B%29%20%E2%AD%90/) · ⭐ [VideoWorld 2](Foundation-Models/World-Model/%5BArxiv%202602.10102%5D%20VideoWorld-2%20%28%E8%85%BE%E8%AE%AF%29%20%E2%AD%90/) · ⭐ [Vidu S3](Foundation-Models/Video-Generation/%5BArxiv%202612.05429%5D%20Vidu-S3%20%28%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) · ⭐ [LTX-2](Foundation-Models/Video-Generation/%5BArxiv%202601.03233%5D%20LTX-2%20%E2%AD%90/) | 2512 – 2612 | **Seed** / **Kuaishou** / **Tencent** / **Tsinghua** / Lightricks | **业界旗舰音画生成与动作解耦世界（6 篇）** - 四模态联合创作 / `Kling` 语义控制栈 / `VideoWorld 2` 外观×动力学解耦 / `Vidu S3` 代码驱动游戏与 1080p 实时流 / `LTX-2` 14B+5B 非对称音画 |
| [µSmith ✅](Foundation-Models/Infra/Kernels-Compilation/%5BArxiv%202612.02898%5D%20muSmith%20%28NVIDIA-UToronto%29%20%E2%9C%85/) · [CAKE](Foundation-Models/Infra/Kernels-Compilation/%5BArxiv%202608.12629%5D%20CAKE%20%28NVIDIA-CMU%29/) · [FlashQLA](Foundation-Models/Infra/Kernels-Compilation/%5BArxiv%202611.32039%5D%20FlashQLA%20%28%E9%98%BF%E9%87%8CQwen%29/) · [CODA](Foundation-Models/Infra/Kernels-Compilation/%5BArxiv%202605.19269%5D%20CODA%20%28MIT-Princeton%29/) · [ParallelKittens](Foundation-Models/Infra/Kernels-Compilation/%5BMLSys%202026%5D%20ParallelKittens%20%28Stanford%29/) · [FlashInfer](Foundation-Models/Infra/Kernels-Compilation/%5BMLSys%202025%5D%20FlashInfer%20%28UW-CMU-NVIDIA%29/) · [ThunderKittens](Foundation-Models/Infra/Kernels-Compilation/%5BICLR%202025%5D%20ThunderKittens%20%28Stanford%29/) · [FA-3](Foundation-Models/Infra/Kernels-Compilation/%5BNeurIPS%202024%5D%20FlashAttention-3%20%28Colfax-NVIDIA-Together%29/) | 2024 – 2026 | **NVIDIA** / **Stanford** / **MIT** / **Qwen** / **UW** | **Infra · 算子与编译（[Kernels-Compilation](Foundation-Models/Infra/Kernels-Compilation/README.md)，8 篇）** - `µSmith` 源码级 Graph IR 特化工厂 GB300 同交互吞吐最高 **16.0×**、8×A100 反超 8×H100 vLLM **1.72×** / `CAKE` KDA **2.05×** / `FlashQLA` 1M 窗 GDN 并行 **4.8×** |
| [Evolving Infra ✅](Foundation-Models/Infra/Serving-KV/%5BArxiv%202611.12304%5D%20Evolving-Infra%20%28GIT-UIUC-Berkeley-MIT%29%20%E2%9C%85/) · [TideCache](Foundation-Models/Infra/Serving-KV/%5BArxiv%202611.26619%5D%20TideCache%20%28MIT-ETH-UCSD%29/) · [Agency](Foundation-Models/Infra/Serving-KV/%5BArxiv%202611.12122%5D%20Agent-Harness-SysOpt%20%28Berkeley%29/) · [DSpark](Foundation-Models/Infra/Serving-KV/%5BArxiv%202607.05147%5D%20DSpark%20%28DeepSeek-%E5%8C%97%E5%A4%A7%29/) · [PrfaaS](Foundation-Models/Infra/Serving-KV/%5BArxiv%202604.15039%5D%20Prefill-as-a-Service%20%28Kimi-%E6%B8%85%E5%8D%8E%29/) · [DualPath](Foundation-Models/Infra/Serving-KV/%5BArxiv%202602.21548%5D%20DualPath%20%28DeepSeek-%E5%8C%97%E5%A4%A7-%E6%B8%85%E5%8D%8E%29/) · [MegaScale-Infer](Foundation-Models/Infra/Serving-KV/%5BSIGCOMM%202025%5D%20MegaScale-Infer%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29/) · [Mooncake](Foundation-Models/Infra/Serving-KV/%5BFAST%202025%5D%20Mooncake%20%28Kimi-%E6%B8%85%E5%8D%8E%29/) · [SGLang](Foundation-Models/Infra/Serving-KV/%5BNeurIPS%202024%5D%20SGLang%20%28Berkeley-Stanford%29/) | 2023 – 2026 | **Berkeley** / **MIT** / **DeepSeek** / **Kimi** / **Seed** | **Infra · 服务与 KV 调度（[Serving-KV](Foundation-Models/Infra/Serving-KV/README.md)，9 篇）** - `Evolving Infra` 6.2 s 无重启切相+分支引用计数淘汰 CC P95 TTFT **-13.92×** / `DualPath` 破解存储 NIC 瓶颈 **1.96×** / `TideCache` 混合流式 / `DSpark` **+60%–85%** / `Agency` 砍费 **35%** |
| [DSec ✅](Foundation-Models/Infra/Training-RL-Infra/%5BArxiv%202609.22978%5D%20DSec%20%28DeepSeek-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) · [TideSand](Foundation-Models/Infra/Training-RL-Infra/%5BArxiv%202611.31118%5D%20TideSand%20%28Berkeley%29/) · [Prorsa](Foundation-Models/Infra/Training-RL-Infra/%5BArxiv%202610.16592%5D%20Prorsa%20%28%E5%8C%97%E5%A4%A7-%E5%B0%8F%E7%B1%B3%29/) · [FP8-RL](Foundation-Models/Infra/Training-RL-Infra/%5BArxiv%202609.22870%5D%20Full-Pipeline-FP8-RL%20%28UW-%E5%AD%97%E8%8A%82Seed%29/) · [MegaScale-Omni](Foundation-Models/Infra/Training-RL-Infra/%5BArxiv%202605.08962%5D%20MegaScale-Omni%20%28%E5%AD%97%E8%8A%82Seed-%E4%B8%8A%E4%BA%A4%29/) · [Laminar](Foundation-Models/Infra/Training-RL-Infra/%5BArxiv%202510.12633%5D%20Laminar%20%28%E6%B8%AF%E5%A4%A7-%E5%AD%97%E8%8A%82Seed%29/) · [AReaL](Foundation-Models/Infra/Training-RL-Infra/%5BNeurIPS%202025%5D%20AReaL%20%28%E6%B8%85%E5%8D%8E-%E8%9A%82%E8%9A%81%29/) · [MegaScale-MoE](Foundation-Models/Infra/Training-RL-Infra/%5BEuroSys%202026%5D%20MegaScale-MoE%20%28%E5%8C%97%E5%A4%A7-%E5%AD%97%E8%8A%82Seed%29/) · [veRL](Foundation-Models/Infra/Training-RL-Infra/%5BEuroSys%202025%5D%20HybridFlow-veRL%20%28%E6%B8%AF%E5%A4%A7-%E5%AD%97%E8%8A%82%29/) | 2024 – 2026 | **DeepSeek** / **Seed** / **Berkeley** / **Tsinghua** / **PKU** | **Infra · 训练、异步 RL 与沙盒（[Training-RL-Infra](Foundation-Models/Infra/Training-RL-Infra/README.md)，9 篇）** - `DSec` >380K 并发沙盒云（`EROFS+3FS` 提速 **1.76×**、`pmem+FPR` 内存 **-40.2%**） / `Prorsa` Rollout 动态 PD / `TideSand` / `Laminar` / `AReaL` / `veRL` |
| [SealKV](Foundation-Models/Infra/Quantization/%5BArxiv%202612.02036%5D%20SealKV%20%28Princeton-Amazon%29/) · [VR-SparseQuant](Foundation-Models/Infra/Quantization/%5BArxiv%202611.25717%5D%20VR-SparseQuant%20%28Nebius-MIT%29/) · [QDA](Foundation-Models/Infra/Quantization/%5BArxiv%202611.23388%5D%20QDA%20%28MIT-NVIDIA%29/) · [H-Scale](Foundation-Models/Infra/Quantization/%5BArxiv%202608.28113%5D%20H-Scale%20%28%E9%98%BF%E9%87%8CQwen%29/) · [SAW-INT4](Foundation-Models/Infra/Quantization/%5BArxiv%202604.19157%5D%20SAW-INT4%20%28Together%29/) · [SVDQuant](Foundation-Models/Infra/Quantization/%5BICLR%202025%20Spotlight%5D%20SVDQuant%20%28MIT-NVIDIA%29/) · 📦 [Token-Compression（19 篇全 `✅`）](Foundation-Models/Infra/Token-Compression/README.md) | 2024 – 2026 | **MIT** / **NVIDIA** / **Princeton** / **Qwen** / PKU / THU / ZJU 等 | **Infra · 量化与视觉压缩（[Quantization](Foundation-Models/Infra/Quantization/README.md) 6 + [Token-Compression](Foundation-Models/Infra/Token-Compression/README.md) 19 = 25 篇）** - `SealKV` 2-bit **6.6×** KV 压缩+**3.44×** 解码 / `QDA` Agent 量化搜索 / `VR-SparseQuant` 2:4 FP4 / `SVDQuant` DiT 3.5× 省显存 / 视觉 Token 压缩全精读 19 篇 |
| ⭐ [CL-bench](Foundation-Models/Evaluation/%5BArxiv%202602.03587%5D%20CL-bench%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E5%A4%8D%E6%97%A6%29%20%E2%AD%90/) · ⭐ [WildTrace](Foundation-Models/Evaluation/%5BArxiv%202607.09328%5D%20WildTrace%20%28%E9%98%BF%E9%87%8CQwen-%E6%B8%AF%E7%A7%91%E5%A4%A7%29%20%E2%AD%90/) | 2602 / 2607 | **Tencent Hunyuan** / **Alibaba Qwen** / Fudan / HKUST | **纯底座能力评测（2 篇）** - 剥离预训练记忆测上下文现场学习（均值 `17.2%` / 生活版 `13.8%`）× 反人工插针 Source-First 长文档证据追踪（[Evaluation/README.md](Foundation-Models/Evaluation/README.md)） |

### 🤖 Agent（长期主线）
聚焦 Agent 系统、技能体系、运行框架与自进化及评估方法，统一收在 [`Agent/`](./Agent/) 下，按 8 个子方向归类；收什么/不收什么见 [Agent/README.md](./Agent/README.md)。

#### 🤝 Multi-Agent（多智能体编排、派发、动态拓扑、Worktree 并发与交接，31 篇）
集中收录通用多智能体编排、任务派发、动态通信拓扑、异构路由、Worktree/共享状态并发与跨会话交接标杆；全部 31 篇完整清单与周边互链见 [Agent/Multi-Agent/README.md](./Agent/Multi-Agent/README.md)。

| 论文 | 发表 / ID | 机构 | 核心特点 |
|---|---|---|---|
| [MAS-Orchestra](./Agent/Multi-Agent/%5BICML%202026%5D%20MAS-Orchestra%20%28Salesforce-MIT%29%20%E2%9C%85/) · [AOrchestra](./Agent/Multi-Agent/%5BICML%202026%5D%20AOrchestra%20%28DeepWisdom-%E6%B8%AF%E7%A7%91%E5%B9%BF%29%20%E2%9C%85/) | **ICML 2026** | Salesforce / MIT / DeepWisdom / HKUST(GZ) 等 | ✅ 全文精读。比较一次规划和逐轮配置，逐项核对正式版、工作区连续性和计费范围 |
| [Scaling-Agent-Systems](./Agent/Multi-Agent/%5BNature%20Machine%20Intelligence%202026%5D%20Scaling-Agent-Systems%20%28Google-MIT%29%20%E2%9C%85/) | *Nature Machine Intelligence* 2026 | Google / MIT 等 | ✅ 全文精读。6 个基准、260 个配置。分开核对架构选优的验证方式，以及集中式、去中心化的混合模型收益 |
| [MaAS](./Agent/Multi-Agent/%5BICML%202025%20Oral%5D%20MaAS%20%28NUS-%E5%90%8C%E6%B5%8E-NTU%29/) · [AFlow](./Agent/Multi-Agent/%5BICLR%202025%20Oral%5D%20AFlow%20%28DeepWisdom-%E6%B8%AF%E7%A7%91%E5%B9%BF%29/) · [MetaGPT](./Agent/Multi-Agent/%5BICLR%202024%20Oral%5D%20MetaGPT%20%28DeepWisdom-%E6%B8%AF%E4%B8%AD%E6%B7%B1%29/) | **ICML 2025 / ICLR 2025 / ICLR 2024 Oral** | **NUS** / **NTU** / DeepWisdom / **HKUST(GZ)** | 概率超网按单题采样 + `Early-Exit` / 代码工作流 MCTS 搜索 / 软件 SOP 流水线奠基作 |
| [G-Designer](./Agent/Multi-Agent/%5BICML%202025%20Spotlight%5D%20G-Designer%20%28%E5%90%8C%E6%B5%8E-%E6%B8%AF%E4%B8%AD%E6%96%87-NUS%29/) · [MasRouter](./Agent/Multi-Agent/%5BACL%202025%5D%20MasRouter%20%28%E5%90%8C%E6%B5%8E-%E6%AD%A6%E5%A4%A7-NTU%29/) · [AgentSquare](./Agent/Multi-Agent/%5BICLR%202025%5D%20AgentSquare%20%28%E6%B8%85%E5%8D%8E%29/) | **ICML 2025 / ACL 2025 / ICLR 2025** | 同济 / **NTU** / **NUS** / 清华 | VGAE 任务自适应通信图 / 协作模式×角色×异构 LLM 级联路由 / 模块化 Agent 搜索 |
| [Puppeteer](./Agent/Multi-Agent/%5BNeurIPS%202025%5D%20Puppeteer%20%28%E6%B8%85%E5%8D%8E-%E4%B8%8A%E4%BA%A4%29/) · [DyTopo](./Agent/Multi-Agent/%5BArxiv%202602.06039%5D%20DyTopo%20%28%E5%8C%97%E5%A4%A7-Gatech-%E4%B8%9C%E5%8D%97-%E6%B8%85%E5%8D%8E%29/) · [AgentConductor](./Agent/Multi-Agent/%5BICML%202026%5D%20AgentConductor%20%28%E4%B8%8A%E4%BA%A4-%E7%BE%8E%E5%9B%A2%29/) · [AgentRouter](./Agent/Multi-Agent/%5BArxiv%202609.22951%5D%20AgentRouter%20%28BostonU-UT%20Austin%29/) | NeurIPS 2025 / ICML 2026 / arXiv 2602–2609 | 清华 / 上交 / 北大 / BU / UT Austin | 逐轮序列激活 + 早停 / 零训练 `Q-K` 稀疏匹配 / 分层 YAML DAG ($K=2$) / `12M` 步级四档路由（`-72%` 成本） |
| [CAID](./Agent/Multi-Agent/%5BCOLM%202026%5D%20CAID%20%28CMU%29/) · [STORM](./Agent/Multi-Agent/%5BNeurIPS%202026%5D%20STORM%20%28%E4%B8%8A%E4%BA%A4-%E5%8C%97%E5%A4%A7%29/) · [DeLM](./Agent/Multi-Agent/%5BArxiv%202606.10662%5D%20DeLM%20%28Stanford%29/) · [CoAgent](./Agent/Multi-Agent/%5BArxiv%202606.15376%5D%20CoAgent%20%28%E4%B8%8A%E4%BA%A4%29/) · [ParallACT](./Agent/Multi-Agent/%5BArxiv%202611.00314%5D%20ParallACT%20%28UT%20Austin-NVIDIA%29/) | **COLM 2026 / NeurIPS 2026** / arXiv 2606–2611 | **CMU** / **Stanford** / **NVIDIA** / 上交 / 北大 | `git worktree` 异步合流 / 写时状态冲突消解 / 共享上下文去阻塞气泡 / MTPO 并发事务 / 冲突任务暴跌诊断 |
| [ICL-Handover](./Agent/Multi-Agent/%5BArxiv%202608.14528%5D%20ICL-Handover%20%28%E4%B8%9C%E4%BA%AC%E5%A4%A7%E5%AD%A6-RIKEN%29/) · [MAS-ZERO](./Agent/Multi-Agent/%5BArxiv%202505.14996%5D%20MAS-ZERO%20%28Salesforce-MIT%29/) · [AgentOrchestra](./Agent/Multi-Agent/%5BArxiv%202506.12508%5D%20AgentOrchestra%20%28Skywork-NTU%29/) · [CodeCRDT](./Agent/Multi-Agent/%5BArxiv%202510.18893%5D%20CodeCRDT/) · [Compose](./Agent/Multi-Agent/%5BArxiv%202612.06202%5D%20Compose%20%28Microsoft%29/) | arXiv 2505–2612 | 东大-RIKEN / **Salesforce** / **NTU** / **Microsoft** | 跨会话最优三元组交接理论 / 零监督元自设计 / TEA 生命周期协议 / CRDT 观测并发 / 350 仓契约迁移（全 23 篇见专题地图） |
| [Handoff-Debt](./Agent/Multi-Agent/%5BEMNLP%202026%5D%20Handoff-Debt%20%28UT%20Knoxville%29/) · [SWE-Router](./Agent/Multi-Agent/%5BArxiv%202607.00053%5D%20SWE-Router%20%28UCL-UNIST%29/) · [The-Handoff-Tax](./Agent/Multi-Agent/%5BArxiv%202608.24358%5D%20The-Handoff-Tax%20%28AWS%29/) · [Routed-Graph-Handoff](./Agent/Multi-Agent/%5BFindings%20of%20EMNLP%202026%5D%20Routed-Graph-Handoff%20%28Amazon%29/) | EMNLP 2026 / Findings / arXiv | UT Knoxville 等 | 固定工作区测信息视图，区分接手时机、模型切换与局部历史的价值 |
| [Attention-Tax-Handoff-Tax](./Agent/Multi-Agent/%5BArxiv%202610.06069%5D%20Attention-Tax-Handoff-Tax%20%28University%20of%20Amsterdam-Northeastern%20University%29/) · [AgentBaton](./Agent/Multi-Agent/%5BArxiv%202610.35959%5D%20AgentBaton%20%28HKUST-UIUC%29/) · [Signed-but-Not-Safe](./Agent/Multi-Agent/%5BArxiv%202611.07483%5D%20Signed-but-Not-Safe%20%28UMass%20Amherst-Duke-UIUC%29/) · [C2-FAIC](./Agent/Multi-Agent/%5BREALM%202026%20Workshop%5D%20C2-FAIC%20%28%E5%9B%9B%E5%B7%9D%E5%A4%A7%E5%AD%A6%29/) | REALM 2026 / arXiv | 多机构 | 接力中的注意力、模型强弱、共享证据与要求传递 |

#### 🧩 Skills（Agent Skill 优化、超图检索、子代理隔离与 RL 共演化，16 篇）
集中收录围绕 `SKILL.md` / 可复用过程知识包展开的 NeurIPS 2026 与前沿工作（含 4 篇全文红框精读 `✅`）；完整四类总表见 [Agent/Skills/README.md](./Agent/Skills/README.md)。

| 方向 / 代表论文 | 发表 / ID | 机构 | 核心机制 |
|---|---|---|---|
| [SkillOpt](./Agent/Skills/%5BNeurIPS%202026%20Spotlight%5D%20SkillOpt%20%28Microsoft-%E4%B8%8A%E4%BA%A4%29%20%E2%9C%85/) · [SkillGen](./Agent/Skills/%5BNeurIPS%202026%5D%20SkillGen%20%28LMU-Notre%20Dame-Microsoft%29%20%E2%9C%85/) | **NeurIPS 2026 Spotlight / Poster** | **Microsoft** / SJTU / 同济 / 复旦 / LMU / Notre Dame | **文本/轨迹优化（已通读）** - `SkillOpt` 把梯度下降映射成 mini-batch 反思 + `L_t` 编辑预算 + 验证单调门控 + 被拒缓存 + 慢更新（主表 52/52 全胜，GPT-5.5 `58.8%→82.3%`）；`SkillGen` 成败聚类配对净增益门控上线 |
| [HyperSkill](./Agent/Skills/%5BNeurIPS%202026%5D%20HyperSkill%20%28Northwestern-USC%29%20%E2%9C%85/) · [Subagents vs Agent Skills](./Agent/Skills/%5BNeurIPS%202026%5D%20Subagents-vs-Agent-Skills%20%28Microsoft-Cornell%29%20%E2%9C%85/) | **NeurIPS 2026** (`2608.16114` / `2609.09233`) | Northwestern / USC / **Cornell** / **Microsoft** | **超图检索与隔离执行（已通读）** - `HyperSkill` $n$-元超图联结子任务与正/负技能+周期传播合并（GAIA `44.24%`）；`Subagents vs Agent Skills` 揭示 I/O 契约决定性及 **Hybrid** 层级路由最优 |
| [GoSkills](./Agent/Skills/%5BNeurIPS%202026%5D%20GoSkills%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-%E4%B8%AD%E5%A4%A7-UCSD%29/) · [MetaSkill](./Agent/Skills/%5BNeurIPS%202026%5D%20MetaSkill%20%28TokenRhythm-%E8%A5%BF%E7%94%B5%29/) | **NeurIPS 2026** (`2605.06978` / `2610.24723`) | 港中深 / 中大 / UCSD / TokenRhythm / 西电 | **分组角色装配与形式化编排** - `GoSkills` 不改正文仅按 `START/SUPPORT/CHECK/AVOID` 组织并防约束丢失；`MetaSkill` 「内部自然语言 + 边界 DAG」防漏步丢输入 |
| [SkillOS](./Agent/Skills/%5BNeurIPS%202026%5D%20SkillOS%20%28DeepMind-UIUC%29/) · [SkillRL](./Agent/Skills/%5BNeurIPS%202026%5D%20SkillRL%20%28UNC%29/) · [SkillMaster](./Agent/Skills/%5BNeurIPS%202026%5D%20SkillMaster%20%28%E6%B8%85%E5%8D%8E-%E5%B1%B1%E5%A4%A7%29/) · [SkillForge](./Agent/Skills/%5BNeurIPS%202026%5D%20SkillForge%20%28%E4%B8%AD%E7%A7%91%E9%99%A2-%E6%B8%85%E5%8D%8E%29/) | **NeurIPS 2026** (`2605` / `2602` / `2610`) | **DeepMind** / **UIUC** / UNC / **Tsinghua** / 中科院 | **RL 协同演化与生命周期** - 8B 馆长分组流延迟归因 / 分层 `SkillBank`+GRPO / 去外部教师 DualAdv-GRPO（ALFWorld `98.7%`）/ 四态防抖退役解决延迟过时 |
| [SkillLens](./Agent/Skills/%5BNeurIPS%202026%5D%20SkillLens%20%28%E5%A4%8D%E6%97%A6-Microsoft-%E4%B8%8A%E4%BA%A4%29/) · [HyperSkill-GRPO](./Agent/Skills/%5BArxiv%202611.15178%5D%20HyperSkill-GRPO%20%28NTU%29/) · [Skill^∞](./Agent/Skills/%5BArxiv%202610.35434%5D%20Skill-Infinity%20%28NUS%29/) · ⭐ [AGL-SKILL](./Agent/Skills/%5BArxiv%202611.31794%5D%20AGL-SKILL%20%28Microsoft%29%20%E2%AD%90/) · ⭐ [SKILLTIDE](./Agent/Skills/%5BArxiv%202612.04441%5D%20SKILLTIDE%20%28%E6%AD%A6%E5%A4%A7-%E8%85%BE%E8%AE%AF%29%20%E2%AD%90/) · [When Skills Fail to Compose](./Agent/Skills/%5BArxiv%202611.34398%5D%20When-Skills-Fail-to-Compose/) | NeurIPS 2026 / arXiv 2610–2612 | 复旦 / **Microsoft** / **NTU** / NUS / **Tencent TEG** | **消费实证、元优化与生产运维** - 强提取器≠强消费者与三大 Meta-Skill 先验 / 反事实翻盘准入 / Meta-Skill 自指 / Coding Harness 当优化器 / 百万卡平台半年实证 / 组合兼容率 |

#### 🛠🧬 Harness & RSI（运行框架、上下文工程与递归自我改进，80 篇）
将静态/运行时 Harness 与上下文工程与验证缓存（13 篇）和递归自我改进（RSI，67 篇：综述与元审计 7、代码/算法演化 5、自指元改进 4、冻结权重 Harness 自改进 25、Harness×权重协同演化与环境 RL 16、验证器共演化与祛魅门控 6 及增补 4；Skill 专项在上方 `Skills/`）统一收拢至 [`Agent/Harness-RSI/`](./Agent/Harness-RSI/)；完整分节地图、七大可复用机制与推荐阅读顺序见 [Agent/Harness-RSI/README.md](./Agent/Harness-RSI/README.md)，247 篇全景时间线见 [TIMELINE.md](./Agent/Harness-RSI/TIMELINE.md)。

| 论文 | 会议 / ID | 机构 | 方向与核心机制 |
|------|-----------|------|----------------|
| ⭐ [Context-Folding](./Agent/Harness-RSI/%5BArxiv%202510.11967%5D%20Context-Folding%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) · ⭐ [Letting Models Manage Context ✅](./Agent/Harness-RSI/%5BArxiv%202611.34147%20TR%5D%20Letting%20Models%20Manage%20Their%20Own%20Context%20%28NVIDIA%29%20%E2%9C%85%E2%AD%90/) · ⭐ [Freehand](./Agent/Harness-RSI/%5BArxiv%202612.02442%5D%20Freehand%20%28Microsoft%29%20%E2%AD%90/) · [OpenHands-SDK](./Agent/Harness-RSI/%5BMLSys%202026%5D%20OpenHands-SDK%20%28OpenHands-CMU%29/) · [Isolation-First-Class](./Agent/Harness-RSI/%5BEMNLP%202026%20Findings%5D%20Isolation-First-Class%20%28%E6%B8%AF%E7%A7%91%E5%A4%A7-NYU%29/) | arXiv 2510–2612 / MLSys / EMNLP Findings | **ByteDance Seed** / **NVIDIA** / **MSRA** / **CMU** / **HKUST** | **静态 Harness、事件运行时、上下文工程与验证缓存（13 篇）** - 主动分支折叠 / 模型自调 `collapse` + KV 复用 / 极简 Shell+Meter / 不可变 Event Stream SDK / 五边界隔离分类学（另含 [RADAR ✅](./Agent/Harness-RSI/%5BArxiv%202609.32528%5D%20RADAR%20%E2%9C%85/)、[InsightPro ✅](./Agent/Harness-RSI/%5BArxiv%202611.40962%5D%20InsightPro%20%28%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/)、⭐ [PhoneHarness](./Agent/Harness-RSI/%5BArxiv%202606.14832%5D%20PhoneHarness%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)、[Demystifying Autoresearch Harness](./Agent/Harness-RSI/%5BArxiv%202611.28244%5D%20Demystifying-Autoresearch-Harness%20%28%E6%B8%AF%E7%A7%91%E5%A4%A7-NTU-NVIDIA%29/)） |
| [Code2Anything ✅](./Agent/Harness-RSI/%5BArxiv%202612.32888%5D%20Code2Anything%20%28%E5%8C%97%E5%A4%A7-%E4%B8%AD%E7%A7%91%E9%99%A2%29%20%E2%9C%85/) | arXiv 2612.32888 | **PKU** / UCAS | **综述** - 可执行世界模型 × Harness 协同演化（193 引文 / 62 基准），预测–执行对齐归因与 $2\times 2$ 交互矩阵 $I_{WH}$ |
| ⭐ [Survey: Two Perspectives on RSI](./Agent/Harness-RSI/%5BArxiv%202610.14625%5D%20Survey-RSI-Two-Perspectives%20%28%E5%8C%97%E5%A4%A7%29%20%E2%AD%90/) | arXiv 2610.14625 | PrismShadow / PKU 等 | **综述** - 4 组 9 维统一 RSI 设计空间 + 深度学习/演化计算机制映射（附 `awesome-rsi`） |
| ⭐ [Survey: What Improves, Who Drives It](./Agent/Harness-RSI/%5BArxiv%202611.37168%5D%20Survey-RSI-Roadmap%20%E2%AD%90/) | arXiv 2611.37168 | Jilin University 等 | **综述** - 「What Improves × Who Drives Improve」双轴分类 + 7 阶段可靠 RSI 路线图 |
| [Survey: Trustworthy RSI](./Agent/Harness-RSI/%5BArxiv%202610.35193%5D%20Survey-Trustworthy-RSI%20%28%E4%BA%BA%E5%A4%A7%29/) | arXiv 2610.35193 | RUC / UCAS | **综述** - 可信 RSI 四主题 × 三视角 × S1–S4+RI 分阶段风险、退化与可控性框架 |
| [Survey: Experience Becomes Structure](./Agent/Harness-RSI/%5BOpenReview%202026%5D%20Survey-RSI-Experience-Structure%20%28%E4%B8%AD%E7%A7%91%E9%99%A2%E8%87%AA%E5%8A%A8%E5%8C%96%E6%89%80-%E7%BE%8E%E5%9B%A2%29%20%E2%9C%85/) | OpenReview 2026 | 中科院自动化所 / 美团 等 | **综述** - 冻结权重下四组件（Prompt/Memory/Skill/Harness）× 七阶段经验沉淀生命周期 |
| ⭐ [Auditing the Product, Not the Recursion](./Agent/Harness-RSI/%5BArxiv%202610.27610%5D%20Auditing-Product-Not-Recursion%20%E2%AD%90/) | arXiv 2610.27610 | Stevens Tech / UMass Boston | **元审计** - 114 篇全文编码：90 篇自称 RSI 仅 22% 重跑 ≥2 轮，26 篇宣称改进器变强仅 **4 篇**同起点等预算对比 |
| ⭐ [AlphaEvolve](./Agent/Harness-RSI/%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) / ⭐ [Google-ERA](./Agent/Harness-RSI/%5BNature%202026%5D%20Google-ERA%20%28DeepMind-Harvard-MIT%29%20%E2%9C%85%E2%AD%90/) / ⭐ [ShinkaEvolve](./Agent/Harness-RSI/%5BICLR%202026%5D%20ShinkaEvolve%20%28Sakana%20AI%29%20%E2%9C%85%E2%AD%90/) / ⭐ [ArchAgent v2](./Agent/Harness-RSI/%5BArxiv%202608.09874%5D%20ArchAgent-v2%20%28DeepMind-Berkeley%29%20%E2%9C%85%E2%AD%90/) | arXiv 2506 / Nature 2026 / ICLR 2026 / arXiv 2608 | **Google DeepMind** / **Harvard** / **MIT** / **Sakana AI** / **UC Berkeley** | **代码演化（已通读）** - 整文件演化与 2026 后续谱系：Google-ERA 跨六域科学软件（Flat UCB+两两重组）、ShinkaEvolve 150 样本破圆堆叠并附 MoE LBL、ArchAgent v2 级联分治芯片预取（DPC4 `+3.8%`） |
| ⭐ [DGM](./Agent/Harness-RSI/%5BArxiv%202505.22954%5D%20DGM%20%28Sakana%20AI%29%20%E2%AD%90/) / ⭐ [Hyperagents](./Agent/Harness-RSI/%5BArxiv%202603.19461%5D%20Hyperagents%20%28Meta%29%20%E2%AD%90/) | 2505 / 2603 | **Sakana AI** / **Meta** / UBC | **自指元改进** - Agent 改写自身源码 / 跨领域元修改器（另含 [RSI-Opt](./Agent/Harness-RSI/%5BArxiv%202610.32026%5D%20RSI-Opt/)、[SIM](./Agent/Harness-RSI/%5BArxiv%202611.18856%5D%20SIM%20%28Google%20Cloud-DeepMind%29%20%E2%9C%85%E2%AD%90/) · **Google Cloud AI**；`Skill^∞` 见 `Skills/`） |
| ⭐ [AutoHarness](./Agent/Harness-RSI/%5BArxiv%202603.03329%5D%20AutoHarness%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) / ⭐ [RRSI](./Agent/Harness-RSI/%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/) / ⭐ [Harness²](./Agent/Harness-RSI/%5BArxiv%202610.14224%5D%20Harness2%20%28Google%20Cloud%29%20%E2%9C%85%E2%AD%90/) | arXiv 2603 / 2609 / 2610 | **Google DeepMind** / **Google Cloud AI Research** | **冻结权重自改进**（已通读）- 代码护栏合成 / 七项正则化 OOD 提分降 36.3% Token / 无判分器双层递归（另含 [AHE](./Agent/Harness-RSI/%5BArxiv%202604.25850%5D%20AHE%20%28%E5%A4%8D%E6%97%A6-%E5%8C%97%E5%A4%A7%29/)、[HarnessX](./Agent/Harness-RSI/%5BArxiv%202606.14249%5D%20HarnessX/)、[TTHE](./Agent/Harness-RSI/%5BArxiv%202607.08124%5D%20TTHE%20%28%E4%B8%AD%E7%A7%91%E5%A4%A7%29/)、[RiseHarness](./Agent/Harness-RSI/%5BArxiv%202610.27435%5D%20RiseHarness%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)（**Tencent**）、[JIT-Agent](./Agent/Harness-RSI/%5BArxiv%202608.25593%5D%20JIT-Agent%20%28NUS-NTU%29%20%E2%9C%85/)、[HSAD](./Agent/Harness-RSI/%5BArxiv%202610.13000%20TR%5D%20HSAD%20%E2%9C%85/)、[RSIAgent](./Agent/Harness-RSI/%5BArxiv%202609.15364%5D%20RSIAgent%20%28UCSD%29/)、[MaD-RSI](./Agent/Harness-RSI/%5BArxiv%202610.28201%5D%20MaD-RSI%20%28%E6%B8%85%E5%8D%8E-%E4%B8%AD%E7%A7%91%E9%99%A2%29/)、[MESH](./Agent/Harness-RSI/%5BArxiv%202612.00733%5D%20MESH/)、[ASSAY](./Agent/Harness-RSI/%5BArxiv%202612.17171%5D%20ASSAY%20%28UChicago-MIT-Stanford%29/)、[NovaHarness](./Agent/Harness-RSI/%5BArxiv%202612.07186%5D%20NovaHarness/) 等 25 篇） |
| ⭐ [TTT-Discover](./Agent/Harness-RSI/%5BArxiv%202601.16175%5D%20TTT-Discover%20%28Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/) / ⭐ [Self-HPO](./Agent/Harness-RSI/%5BArxiv%202610.22791%5D%20Self-HPO%20%28Microsoft%29%20%E2%AD%90/) / [CoEvo-RSI](./Agent/Harness-RSI/%5BArxiv%202610.25078%5D%20CoEvo-RSI%20%28NUS%29/) / ⭐ [Evo²](./Agent/Harness-RSI/%5BArxiv%202610.13025%5D%20Evo2%20%28UIUC-Google%29%20%E2%AD%90/) | arXiv 2601 / 2609 / 2610 | **Stanford** / **UC Berkeley** / **Microsoft Research** / UIUC / **Google** / NUS | **权重×Harness 共演化 / 测试时 RL** - 单题测试时 LoRA RL（$J_\beta$ + `max`-`PUCT` 开源反超 AlphaEvolve）/ 交替 H/P 步联合超加性 / 双向历史继承治脑-身错配 / EvoTIDE（另含 [HarnessForge ✅](./Agent/Harness-RSI/%5BEMNLP%202026%5D%20HarnessForge%20%28%E5%8C%97%E8%88%AA-NUS-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) **EMNLP 2026 SAC Highlight**、**Tencent Hunyuan** [Environment-Evolution](./Agent/Harness-RSI/%5BArxiv%202609.04128%5D%20Environment-Evolution%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)、[Recursive-Self-Rewrite](./Agent/Harness-RSI/%5BArxiv%202610.02826%5D%20Recursive-Self-Rewrite%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)、[Terminal-RSI](./Agent/Harness-RSI/%5BArxiv%202610.22192%5D%20Terminal-RSI%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-NUS%29%20%E2%9C%85%E2%AD%90/)、**Alibaba Qwen** [HarnessRL](./Agent/Harness-RSI/%5BArxiv%202610.26426%5D%20HarnessRL%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/)、[VHD-Play](./Agent/Harness-RSI/%5BArxiv%202609.27321%5D%20VHD-Play%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/)、[Terminal-Universe](./Agent/Harness-RSI/%5BArxiv%202609.04148%5D%20Terminal-Universe%20%28%E9%98%BF%E9%87%8CQwen-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/)、[MetaExp](./Agent/Harness-RSI/%5BArxiv%202610.21492%5D%20MetaExp%20%28%E9%98%BF%E9%87%8CQwen-%E4%B8%AD%E7%A7%91%E9%99%A2%29%20%E2%AD%90/)、[BaseRSI](./Agent/Harness-RSI/%5BArxiv%202611.24578%5D%20BaseRSI%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-NUS%29%20%E2%9C%85/)、[AgentCR](./Agent/Harness-RSI/%5BArxiv%202612.11277%5D%20AgentCR%20%28%E5%B0%8F%E7%BA%A2%E4%B9%A6-%E4%BA%BA%E5%A4%A7%29/) 等 16 篇） |
| [UCoE](./Agent/Harness-RSI/%5BArxiv%202610.17609%5D%20UCoE/) / ⭐ [More-Memory-Worse-Agents](./Agent/Harness-RSI/%5BArxiv%202610.27406%5D%20More-Memory-Worse-Agents%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) / [Self-Regression-Test](./Agent/Harness-RSI/%5BArxiv%202611.36802%5D%20Self-Regression-Test%20%28%E4%B8%9C%E5%8D%97-%E5%A4%8D%E6%97%A6%29/) | arXiv 2610 / 2611 | PSU / Indiana U. × **Tencent HY** / SEU / Fudan | **验证器与组合门控** - 可执行验证器免训练共演化 / 揭示 Error Reproduction 与 Anti-Persistence / 正负行为契约回归套件（全量 80 篇列表见 [Agent/Harness-RSI/README.md](./Agent/Harness-RSI/README.md)） |
| [TVCache](./Agent/Harness-RSI/%5BICML%202026%5D%20TVCache%20%28Cornell%29/) · [SPROUT](./Agent/Harness-RSI/%5BArxiv%202610.14405%5D%20SPROUT%20%28%E4%B8%8A%E6%B5%B7%E4%BA%A4%E5%A4%A7-Amazon-%E5%8D%97%E5%A4%A7%29/) · [Sherlock](./Agent/Harness-RSI/%5BArxiv%202511.00330%5D%20Sherlock%20%28UT%20Austin-Microsoft%29/) · [Stochastic-Tool-Caches](./Agent/Harness-RSI/%5BArxiv%202609.26866%5D%20Stochastic-Tool-Caches/) | ICML 2026 / arXiv | Cornell 等 | 工具结果缓存、状态等价、检查位置和随机相关性 |

#### 🧠 Memory（外置记忆 + 参数化记忆/TTT + 隐式记忆，35 篇）
统一收录 Agent 记忆全谱系；完整分节与说明见 [Agent/Memory/README.md](./Agent/Memory/README.md)。

| 论文 | 会议 | 机构 | 类型与方法特点 |
|------|------|------|----------------|
| [ERRAND](./Agent/Memory/%5BArxiv%202609.29545%5D%20ERRAND%20%28South%20Dakota%20State%20University%29/) · [Concord](./Agent/Memory/%5BArxiv%202610.05281%5D%20Concord%20%28%E9%A6%99%E6%B8%AF%E5%A4%A7%E5%AD%A6%29/) · [Invalidation-Contracts](./Agent/Memory/%5BArxiv%202609.00243%5D%20Invalidation-Contracts%20%28South%20Dakota%20State%20University-Siemens%29/) | arXiv 2026 | 多机构 | 记忆的复查预算、文件依赖与可见版本 |
| [Learning-to-Share](./Agent/Memory/%5BICML%202026%5D%20Learning-to-Share%20%28UCF%29/) · [Grounded-Cache-Routing](./Agent/Memory/%5BArxiv%202605.27494%5D%20Grounded-Cache-Routing/) | ICML 2026 / arXiv | UCF 等 | 共享记忆准入与旧答案有效性核验 |
| [Survey: Memory in the Age of AI Agents](./Agent/Memory/%5BArxiv%202512.13564%5D%20Memory%20in%20the%20Age%20of%20AI%20Agents%20%28NUS-%E4%BA%BA%E5%A4%A7-%E5%A4%8D%E6%97%A6%29%20%E2%9C%85/) | arXiv 2512.13564 | NUS / 人大 / 复旦 / 北大 / NTU / OPPO 等 | **外置/综述** - Forms×Functions×Dynamics 三维分类框架，400+ 文献 |
| ⭐ [Coconut](./Agent/Memory/%5BICLR%202025%5D%20Coconut%20%28Meta%29%20%E2%9C%85%E2%AD%90/) | ICLR 2025 | **Meta FAIR** / UC San Diego | **隐式** - Chain of Continuous Thought，hidden state 直接反馈做 latent reasoning，涌现 BFS |
| ⭐ [MA-LMM](./Agent/Memory/%5BCVPR%202024%5D%20MA-LMM%20%28Meta%29%20%E2%9C%85%E2%AD%90/) | CVPR 2024 | UMD / **Meta** / UCF | **外置** - Dual memory bank (visual+query) + MBC 压缩，在线逐帧处理，plug-and-play |
| [G-Memory](./Agent/Memory/%5BNeurIPS%202025%20Spotlight%5D%20G-Memory%20%28NUS-%E5%90%8C%E6%B5%8E-NTU%29%20%E2%9C%85/) | NeurIPS 2025 Spotlight | NUS / 同济 / UCLA / A*STAR / NTU | **外置** - 三层图记忆 (Query→Insight→Interaction)，双向遍历 + agentic update |
| ⭐ [MemAgent](./Agent/Memory/%5BICLR%202026%20Oral%5D%20MemAgent%20%28%E5%AD%97%E8%8A%82Seed-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | ICLR 2026 Oral (`2507.02259`) | **ByteDance Seed** / 清华 AIR | **外置/工作记忆 RL**（基础收录）- 固定长度覆写槽 + Multi-Conv DAPO，8K 窗口外推至 3.5M tokens（损失 <5%），512K RULER 达 95%+ |
| [VisMem](./Agent/Memory/%5BArxiv%202511.11007%5D%20VisMem%20%28NUS-%E5%A4%8D%E6%97%A6-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) | arXiv 2511.11007 | NUS / 复旦 / 清华 / 浙大 / 中科大 / vivo | **隐式** - 短期（视觉）+ 长期（语义）latent vision memory，特殊 token 按需调用，两阶段 GRPO |
| ⭐ [Mirage](./Agent/Memory/%5BArxiv%202506.17218%5D%20Mirage%20%28MIT%29%20%E2%9C%85%E2%AD%90/) | arXiv 2506.17218 | UMass Amherst / **MIT** | **隐式** - Machine Mental Imagery，hidden state 重铸为 latent visual token，两阶段 SFT+RL |
| ⭐ [MemEvolve](./Agent/Memory/%5BArxiv%202512.18746%5D%20MemEvolve%20%28OPPO-NUS%29%20%E2%9C%85%E2%AD%90/) | ICML 2026 | OPPO AI Agent Team / LV-NUS | **外置** - EvolveLab 四组件统一记忆库（12 套系统）+ 双层元进化，Flash-Searcher 最高 +17.06 pp（完整批读） |
| ⭐ [AgeMem](./Agent/Memory/%5BArxiv%202601.01885%5D%20AgeMem%20%28%E9%98%BF%E9%87%8C-%E6%AD%A6%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) | arXiv 2601.01885 | Alibaba Group / 武汉大学 | **外置** - 统一 LTM+STM 为 tool action，三阶段渐进 RL + step-wise GRPO，5 benchmark SOTA |
| [Mem-T](./Agent/Memory/%5BArxiv%202601.23014%5D%20Mem-T%20%28%E5%8C%97%E5%A4%A7-NUS-NTU%29%20%E2%9C%85/) | arXiv 2601.23014 | PKU / NUS / NTU | **外置** - 层次化记忆数据库 + 密集化奖励训练 Memory Agent |
| [MemSkill](./Agent/Memory/%5BNeurIPS%202026%5D%20MemSkill%20%28NTU%29%20%E2%9C%85/) | NeurIPS 2026 (`2602.02474`) | NTU Singapore 等 | **外置（已精读）** - Memory 操作 → 可学习可进化 skill，Controller(RL)+Executor+Designer 闭环 |
| [AutoMem](./Agent/Memory/%5BNeurIPS%202026%5D%20AutoMem%20%28Stanford%29/) | NeurIPS 2026 (`2607.01224`) | **Stanford** | **外置（基础收录）** - 元记忆双外环进化文件系统读写原语，冻结任务策略 + LoRA 专训记忆技能 |
| [LatentMem](./Agent/Memory/%5BArxiv%202602.03036%5D%20LatentMem%20%28%E5%90%8C%E6%B5%8E-%E4%B8%8A%E6%B5%B7AI%20Lab-NUS%29%20%E2%9C%85/) | arXiv 2602.03036 | 同济 / Shanghai AI Lab / NUS / CUHK / 南大 / 上交 | **隐式** - 可学习多智能体 latent memory，Memory Composer + LMPO，角色感知 + token 高效 |
| [MemGen](./Agent/Memory/%5BICLR%202026%5D%20MemGen%20%28NUS%29%20%E2%9C%85/) | ICLR 2026 | NUS | **隐式** - 生成式隐式记忆，推理-记忆交织，超 ExpeL/AWM 38% |
| [MemoryLLM](./Agent/Memory/%5BICML%202024%5D%20MemoryLLM%20%28UCSD-Amazon%29%20%E2%9C%85/) | ICML 2024 | UCSD / Amazon / UCLA | **参数化** - Transformer 隐空间 memory pool (1B params)，免反传自更新，百万次更新无退化 |
| ⭐ [M+](./Agent/Memory/%5BICML%202025%5D%20M-Plus%20%28UCSD-MIT%29%20%E2%9C%85%E2%AD%90/) | ICML 2025 | UCSD / **MIT-IBM Watson AI Lab** / IBM / USTC / AI2 | **参数化** - MemoryLLM + CPU 端 Long-Term Memory + 联合训练检索器，知识保留 20k→160k+ |
| ⭐ [Titans](./Agent/Memory/%5BArxiv%202501.00663%5D%20Titans%20%28Google%29%20%E2%9C%85%E2%AD%90/) | arXiv 2501.00663 | **Google Research** | **参数化** - Neural long-term memory (surprise + momentum + weight decay)，MAC/MAG/MAL，2M+ context |
| ⭐ [Nested Learning](./Agent/Memory/%5BNeurIPS%202025%5D%20Nested-Learning%20%28Google%29%20%E2%9C%85%E2%AD%90/) | NeurIPS 2025 | **Google Research** | **参数化** - 嵌套优化范式，优化器 = 联想记忆，Continuum Memory System + Hope 架构 |
| ⭐ [ParamMem](./Agent/Memory/%5BArxiv%202602.23320%5D%20ParamMem%20%28CMU%29%20%E2%9C%85%E2%AD%90/) | arXiv 2602.23320 | MBZUAI / **CMU** 等 | **参数化** - 参数化 reflection 记忆，LoRA 编码跨样本反思模式，~500 样本即有效 |
| ⭐ [In-Place TTT](./Agent/Memory/%5BICLR%202026%5D%20In-Place%20TTT%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) | ICLR 2026 | **ByteDance Seed** / PKU | **参数化** - MLP $W_{\text{down}}$ 复用为 fast weights，NTP 对齐目标 + chunk-wise 更新 |
| ⭐ [LaCT (TTT Done Right)](./Agent/Memory/%5BArxiv%202505.23884%5D%20TTT-Done-Right%20%28MIT%29%20%E2%9C%85%E2%AD%90/) | arXiv 2505.23884 | **MIT** / Adobe Research | **参数化** - Large Chunk TTT (2K~1M)，GPU 利用率 <5%→70%，SwiGLU+Muon，三模态 |
| ⭐ [TTT-E2E](./Agent/Memory/%5BArxiv%202512.23675%5D%20E2E-TTT-LongContext%20%28NVIDIA-Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/) | arXiv 2512.23675 | Astera / NVIDIA / **Stanford** / **UC Berkeley** / UCSD | **参数化** - SWA Transformer + inner-loop NTP TTT + outer-loop meta-learning，128K prefill 2.7× 加速 |
| ⭐ [DMLR](./Agent/Memory/%5BArxiv%202512.12623%5D%20DMLR%20%28Stanford%29%20%E2%9C%85%E2%AD%90/) | arXiv 2512.12623 | UCSB / **Stanford** / UCSC | **隐式** - Test-time + Training-free 多模态 latent 推理，L=4 latent think tokens + Dynamic Visual Injection |
| ⭐ [Hy-Memory-30B-A3B](./Agent/Memory/%5BArxiv%202610.22196%5D%20Hy-Memory-30B-A3B%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2610.22196 | **Tencent Hunyuan** | **外置**（基础收录）- Memory OPD + Attributed RL 专训 30B-A3B MoE 记忆写入器，全胜 Mem0/MemOS/EverMemOS（`55.49%` 胜 Opus 5） |
| ⭐ [Cortex](./Agent/Memory/%5BArxiv%202610.20399%20TR%5D%20Cortex%20%28%E5%AD%97%E8%8A%82Seed-%E6%B5%99%E5%A4%A7%29%20%E2%AD%90/) | arXiv 2610.20399 | **ByteDance Seed** × 浙大 | **参数化**（基础收录）- 前瞻性查询蒸馏为结构化 FFN 更新，50 次编辑恢复 `88.9%` 增益并保留 `99.8%` 非目标能力 |
| [State-Contamination](./Agent/Memory/%5BArxiv%202605.16746%5D%20State-Contamination%20%28UIUC%29/) · [MIMPA](./Agent/Memory/%5BArxiv%202611.31307%5D%20MIMPA%20%28KoreaU%29/) | arXiv 2605 / 2611 | **UIUC** / KoreaU | **记忆污染防线**（基础收录）- 记忆摘要洗白（Memory Laundering）与内部人污染成功记忆条目（`ahnji0520/MIMPA-code`） |

#### 🖱 Tool-Use（CUA、Browser 与 GUI+CLI 混合工具接口，8 篇）
聚焦 Computer-Use Agent、影子 API 发现、极简 bash/CLI vs GUI 边界、混合动作合成、写边界事务校验与可逆投机加速；完整清单见 [Agent/Tool-Use/README.md](./Agent/Tool-Use/README.md)。

| 论文 | 发布 | 机构 | 方法特点 |
|------|------|------|----------|
| ⭐ [GUI vs. CLI](./Agent/Tool-Use/%5BArxiv%202606.24551%5D%20GUI-vs-CLI%20%28Yale%29%20%E2%AD%90/) | arXiv 2606.24551 | **Yale** 等 | **受控执行层对照** - 18 桌面应用 440 题配对：纯 GUI 上限 `59.1%`，按瓶颈补齐 Skill 封装 CLI 可高出 `10+` 个点 |
| ⭐ [Unbrowse (Shadow APIs)](./Agent/Tool-Use/%5BArxiv%202604.00694%5D%20Unbrowse-Shadow-APIs%20%28NUS%29%20%E2%AD%90/) | arXiv 2604.00694 | **NUS** | **反浏览器优先架构** - 从流量被动逆向网站第一方内部 API：本地缓存 → 共享路由图 → 浏览器兜底（中位提速 `5.4×`） |
| ⭐ [CUAWright](./Agent/Tool-Use/%5BArxiv%202610.04116%5D%20CUAWright%20%28Microsoft%29%20%E2%AD%90/) | arXiv 2610.04116 | OSU / **Microsoft Research** | **极简bash接口** - ~3,000 行代码仅以 `bash`+文件系统为接口，允许编码强模型现写 CLI 脚本操作环境 |
| ⭐ [CUA-Universe](./Agent/Tool-Use/%5BArxiv%202609.05374%5D%20CUA-Universe%20%28%E4%B8%8A%E4%BA%A4%29%20%E2%AD%90/) · [HybridSpec-CUA](./Agent/Tool-Use/%5BArxiv%202612.00870%5D%20HybridSpec-CUA%20%28%E4%B8%8A%E4%BA%A4%29/) | arXiv 2609 / 2612 | **上交** (SJTU) | **混合协同与不可逆投机** - `CUA-Universe` 合成 GUI+CLI 混合轨使 9B 步数腰斩；`HybridSpec-CUA` 按是否不可逆放行小模型连跑 |
| ⭐ [Qwen-CUA](./Agent/Tool-Use/%5BArxiv%202608.02352%20TR%5D%20Qwen-CUA%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) · [CommitJIT](./Agent/Tool-Use/%5BArxiv%202611.39728%5D%20CommitJIT/) · [CUAnything](./Agent/Tool-Use/%5BArxiv%202612.02927%5D%20CUAnything%20%28%E5%8C%97%E5%A4%A7%29/) | arXiv 2608 – 2612 | **Qwen** / Independent / **PKU** | **像素底座、写边界校验与 API-vs-GUI 差距** - 397B MoE 视觉固定块折叠 / 仅在提交边界核验防静默错 / API `56.17%` vs GUI `9.17%` |

#### 🧪 Evaluation & Benchmark（66 篇）
通用 Agent 闭环任务与模拟环境基准（42 篇）、评测协议、失败归因与基准/榜单审计（24 篇）；无工具循环的纯底座长文本/上下文学习基准归入 [Foundation-Models/Evaluation](./Foundation-Models/Evaluation/README.md)，垂直生医/自然科学（含 `Terminal-Bench-Science 0.1`）与金融专属基准归拢至 [Domain Agent](./Agent/Domain-Agent/README.md)；全部 66 篇通用基准完整索引与 **Terminal-Bench 官方家族（正代 vs 官方衍生）总表**见 [Agent/Evaluation-Benchmark/README.md](./Agent/Evaluation-Benchmark/README.md)（下表列代表性通读与核心基准）：

| 论文 | 发表 | 机构 | 方法特点 |
|------|------|------|----------|
| [SWE-Shift](./Agent/Evaluation-Benchmark/%5BArxiv%202610.32196%5D%20SWE-Shift%20%28%E6%B8%AF%E4%B8%AD%E6%96%87-%E5%A4%8D%E6%97%A6-%E6%B8%AF%E7%A7%91%E5%A4%A7-%E5%8C%97%E5%A4%A7%29/) · [MS-Eval](./Agent/Evaluation-Benchmark/%5BArxiv%202610.22869%5D%20MS-Eval%20%28%E8%A5%BF%E6%B9%96%E5%A4%A7%E5%AD%A6-%E6%B5%99%E5%A4%A7%29/) · [CoMemBench](./Agent/Evaluation-Benchmark/%5BArxiv%202609.32192%5D%20CoMemBench%20%28%E9%87%8D%E5%BA%86%E9%82%AE%E7%94%B5%29/) · [HSC-Bench](./Agent/Evaluation-Benchmark/%5BArxiv%202610.36523%5D%20HSC-Bench%20%28%E5%8C%97%E6%B5%B7%E9%81%93%E5%A4%A7%E5%AD%A6-%E4%B8%9C%E4%BA%AC%E5%A4%A7%E5%AD%A6%29/) | arXiv 2026 | 多机构 | 环境变化、派发必要性、跨任务记忆边界与证据定位 |
| ⭐ [NL2Repo-Bench](./Agent/Evaluation-Benchmark/%5BICML%202026%5D%20NL2Repo-Bench%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) | ICML 2026 (`2512.12730`) | **ByteDance Seed** / PKU / M-A-P | **Benchmark** - 单份 ~18.8K tokens 文档从零构建 104 个 Python 仓库 + 上游 `pytest` 验真；榜首 `40.2%`（`Pass@1=3`），暴露 `Qwen3-T` `49.0%` 早停与 `GPT-5` `84.5%` 未完成停摆，暴露测试集上界亦仅 `59.4%`（已通读） |
| [AgenticRL-Bench](./Agent/Evaluation-Benchmark/%5BEigentAI%202026%20TR%5D%20AgenticRL-Bench%20%E2%9C%85/) | Eigent AI 2026-11 | Eigent AI (CAMEL-AI) | **Benchmark** - 22 个真实 RL 研发栈任务（19 可验证 + 3 开放 `4×H200`）；最高 `pass@1` 仅 14%，91% 未解尝试仍报完成（已通读） |
| ⭐ [Harbor-Index](./Agent/Evaluation-Benchmark/%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/) | NeurIPS 2026 (`2609.04298`) | Cornell / PKU / NTU / **Stanford** / **CMU** / **Anthropic** 等 | **Benchmark（【官方衍生】）** - 集成 93 适配器横评 54 基准（6,627 题，模型效应 `0.451` vs Harness `0.087`）；审计精炼 82 题元数据集（已通读） |
| ⭐ [Terminal-Bench](./Agent/Evaluation-Benchmark/%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/) | ICLR 2026 | **Stanford** / Laude / **Anthropic** / **MIT** / **UC Berkeley** 等 | **Benchmark（【官方正代 · TB 2.0 含 1.0】）** - 容器化命令行终端评测框架、Harbor 与 TB 2.0 高难数据集（已通读；另立独立官方 TR 卡：[TB 3.0](./Agent/Evaluation-Benchmark/%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/) · [TB 4.0/4.1](./Agent/Evaluation-Benchmark/%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/) · [TB Challenges](./Agent/Evaluation-Benchmark/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Challenges%20%28Stanford-Laude%29%20%E2%AD%90/)） |
| [EcoGym](./Agent/Evaluation-Benchmark/%5BNeurIPS%202026%5D%20EcoGym%20%28OPPO%29%20%E2%9C%85/) | NeurIPS 2026 (`2602.09514`) | OPPO AI Agent Team | **Benchmark** - 统一 POMDP 接口 3 套 365 天（1,000+ 步）交互经济环境与 8 维诊断消融（已通读） |
| [Skill-Uptake-Audit](./Agent/Evaluation-Benchmark/%5BArxiv%202612.01715%5D%20Skill-Uptake-Audit%20%E2%9C%85/) | arXiv 2612.01715 | UNSW / Macquarie | **Evaluation** - 87 题 × 4 模型洁净 `NS/WS` 对照（`32.2% → 42.0%`）；自然仅 `43.4%` 读 `SKILL.md`，读后失败 `90.7%` 为契约错配（已通读） |
| [SkillsBench-Audit](./Agent/Evaluation-Benchmark/%5BArxiv%202611.33943%5D%20SkillsBench-Audit%20%28NUS%29%20%E2%9C%85/) | arXiv 2611.33943 | Trine U. / NUS | **Evaluation** - SkillsBench 源码级审计与噪声感知重分析（已通读） |
| [Leaderboard-Harness-Audit](./Agent/Evaluation-Benchmark/%5BArxiv%202612.00693%5D%20Leaderboard-Harness-Audit%20%28UW%29%20%E2%9C%85/) | arXiv 2612.00693 | Independent / UW | **Evaluation** - 2×2 双重差分审计 Terminal-Bench 与 SWE-bench 榜单的 Harness 模型特异性（已通读） |
| ⭐ [AgenTracer-v2](./Agent/Evaluation-Benchmark/%5BNeurIPS%202026%5D%20AgenTracer-v2%20%28NUS-NTU-%E5%AD%97%E8%8A%82%29%20%E2%9C%85%E2%AD%90/) | NeurIPS 2026 | NUS / NJU / CUHK / OPPO / NTU / **ByteDance** | **Evaluation** - `Tracer-Flywheel` 确定性回滚合成 `8,396` 轨 + `RLOO` 训 `Qwen3-4B` 三阶段主动多跳归因；`>300K` 超 `GPT-5.2` `+17.0 pp`，同工具对照稳居第一，赋能下游最高 `+21.2%` 与 `MARTI` RL `+4.28%`（已通读） |
| [AppWorld ✅](./Agent/Evaluation-Benchmark/%5BACL%202024%5D%20AppWorld%20%28StonyBrook-AI2%29%20%E2%9C%85/) · [SUPER ✅](./Agent/Evaluation-Benchmark/%5BEMNLP%202024%5D%20SUPER%20%28AI2-UW%29%20%E2%9C%85/) · [HSCodeComp ✅](./Agent/Evaluation-Benchmark/%5BACL%202026%5D%20HSCodeComp%20%28%E9%98%BF%E9%87%8C%29%20%E2%9C%85/) · [CAR-bench ✅](./Agent/Evaluation-Benchmark/%5BACL%202026%5D%20CAR-bench%20%28BMW-Augsburg%29%20%E2%9C%85/) · [D3-Gym ✅](./Agent/Evaluation-Benchmark/%5BEMNLP%202026%5D%20D3-Gym%20%28OSU%29%20%E2%9C%85/) · [Rethink-MAS ✅](./Agent/Evaluation-Benchmark/%5BEMNLP%202026%5D%20Rethink-MAS%20%28Rice%29%20%E2%9C%85/) | ACL/EMNLP 2024–2026（最佳资源/Outstanding） | Stony Brook / AI2 / Alibaba / BMW / OSU / Rice | **ACL/EMNLP 获奖全精读范本（6 篇）** - `AppWorld` 交互编程 Contrast 集 / `SUPER` 低星研究仓复现 / `HSCodeComp` 10 位分层规则 / `CAR-bench` 一致率与边界感知 / `D3-Gym` 科学发现 RFT / `Rethink-MAS` 单轴受控对照（均含红框图解） |
| *其余 41 篇* | — | **ByteDance Seed** / **Alibaba Qwen** / **Tencent Hunyuan** / **OpenAI** / **Google DeepMind** / **Microsoft** / **Stanford** / **UC Berkeley** / **CMU** / Mila 等 | Terminal-Bench 官方正代/衍生续作（[TB 3.0](./Agent/Evaluation-Benchmark/%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/)、[TB 4.0/4.1](./Agent/Evaluation-Benchmark/%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/)、[TB Challenges](./Agent/Evaluation-Benchmark/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Challenges%20%28Stanford-Laude%29%20%E2%AD%90/)）、大厂环境与 Harness 基准（[WideSearch](./Agent/Evaluation-Benchmark/%5BArxiv%202508.07999%5D%20WideSearch%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)、[EdgeBench](./Agent/Evaluation-Benchmark/%5BArxiv%202607.05155%5D%20EdgeBench%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)、[HarnessOpt-Bench](./Agent/Evaluation-Benchmark/%5BArxiv%202608.06301%5D%20HarnessOpt-Bench%20%28Scale%20AI%29/)、[HarnessDev](./Agent/Evaluation-Benchmark/%5BArxiv%202609.01437%5D%20HarnessDev%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)、[LHTB-2.0](./Agent/Evaluation-Benchmark/%5BArxiv%202610.14146%5D%20LHTB-2.0%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)、[FeatureLoop](./Agent/Evaluation-Benchmark/%5BArxiv%202610.35488%5D%20FeatureLoop%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E6%B8%AF%E4%B8%AD%E6%96%87%29%20%E2%AD%90/)、[ChainSWE](./Agent/Evaluation-Benchmark/%5BEMNLP%202026%5D%20ChainSWE%20%28NVIDIA-Gatech-Stanford%29/)、[Co-Design Bench](./Agent/Evaluation-Benchmark/%5BArxiv%202610.35138%5D%20Co-Design-Bench%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/)、[E-Commerce Bench](./Agent/Evaluation-Benchmark/%5BArxiv%202608.30730%5D%20E-Commerce-Bench%20%28%E9%98%BF%E9%87%8CQwen-%E6%B8%AF%E7%A7%91%E5%A4%A7%29%20%E2%AD%90/)）、实证研究与自进化协议审计（[FrontierEcon](./Agent/Evaluation-Benchmark/%5BArxiv%202612.12909%5D%20FrontierEcon%20%28%E4%BA%BA%E5%A4%A7%29/)、[Econometric-Decisions](./Agent/Evaluation-Benchmark/%5BArxiv%202612.16805%5D%20Econometric-Decisions%20%28Baylor-Amazon%29/)、[HarnessTax](./Agent/Evaluation-Benchmark/%5BArxiv%202612.05657%5D%20HarnessTax%20%28Berkeley%29/)、[Trace-Evolution-Bench](./Agent/Evaluation-Benchmark/%5BArxiv%202610.15055%5D%20Trace-Evolution-Bench/)、[SWE-TaskFlow](./Agent/Evaluation-Benchmark/%5BArxiv%202610.09633%5D%20SWE-TaskFlow%20%28JetBrains%29/)、[MemoryDojo](./Agent/Evaluation-Benchmark/%5BArxiv%202611.09721%5D%20MemoryDojo%20%28RPI-Microsoft%29/)）、网页/GUI+CLI 混合与脚手架审计（[WebArena-Pro](./Agent/Evaluation-Benchmark/%5BNeurIPS%202026%5D%20WebArena-Pro%20%28Mila%29%20%E2%AD%90/)、[WeaveBench](./Agent/Evaluation-Benchmark/%5BArxiv%202606.09426%5D%20WeaveBench%20%28Microsoft%29%20%E2%AD%90/)、[GUI-Harness-Tax](./Agent/Evaluation-Benchmark/%5BArxiv%202611.36377%5D%20GUI-Harness-Tax%20%28%E4%B8%8A%E6%B5%B7AI%20Lab%29%20%E2%AD%90/)）、通用办公/规划/技能基准（[APEX-Agents](./Agent/Evaluation-Benchmark/%5BArxiv%202601.14242%5D%20APEX-Agents%20%28Mercor%29/)、SkillsBench、GDPval、SWE-Lancer、TheAgentCompany、AgentIF、OdysseyBench、DeepPlanning、DeepSearchQA 等）与失败归因/审计（[MAST](./Agent/Evaluation-Benchmark/%5BNeurIPS%202025%20Spotlight%5D%20MAST%20%28Berkeley%29/)、AgenTracer v1、ReplayRCA、Who&When/Pro、Aegis、AgentAuditor、[Benchmarks-as-Software](./Agent/Evaluation-Benchmark/%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/) 等）全量列表见 [Agent/Evaluation-Benchmark/README.md](./Agent/Evaluation-Benchmark/README.md) |

#### 🧭 Domain Agent（Bio-Science 5 篇 + Finance 23 篇，共 28 篇）
垂直专业领域 Agent 系统与专属领域评测基准（拆分为 `Bio-Science/` 与 `Finance/` 两个二级目录）；目录说明与分组见 [Agent/Domain-Agent/README.md](./Agent/Domain-Agent/README.md)。

| 论文 | 发表 | 机构 | 领域与方法特点 |
|------|------|------|----------------|
| ⭐ [Biomni](./Agent/Domain-Agent/Bio-Science/%5BScience%202026%5D%20Biomni%20%28Stanford-Harvard%29%20%E2%9C%85%E2%AD%90/) | Science 2026 | **Stanford** / **Harvard** / Arc Institute 等 | **Bio-Science（系统，已通读）**- `E1`（150 工具/105 软件/59 库）+ `A1`（LLM 索引检索 + `[ ]` 清单 + `CodeAct`）；DbQA `74.4%` / SeqQA `81.9%` / HLE `17.3%`，含 `B2M` 克隆湿实验 |
| ⭐ [NatureBench](./Agent/Domain-Agent/Bio-Science/%5BArxiv%202606.24530%5D%20NatureBench%20%28%E6%B8%85%E5%8D%8E-Harvard%29%20%E2%9C%85%E2%AD%90/) | arXiv 2606.24530 | 清华 / Frontis.AI / PKU / **Harvard** | **Bio-Science（基准，已通读）**- `NatureGym` 从 *Nature* 子刊提炼 90 题（80% 为生医+分子、20% 物理/推理）；`Opus 4.7` 仅 `17.8%` Surpass / `47.8%` Match-SOTA |
| ⭐ [Terminal-Bench-Science 0.1](./Agent/Domain-Agent/Bio-Science/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Science-0.1%20%28Stanford-Laude%29%20%E2%AD%90/) | Harbor TR 2026-08 | **Stanford** / Laude / Allen Institute / Ai2 等 | **Bio-Science（【官方衍生基准】，基础收录）**- Terminal-Bench 自然科学科研工作流分支，70 题覆盖生/物/地/数/工 5 域（`Claude Opus 5` `30.0%`、开源最强 `GLM 5.3` `8.1%`） |
| [Agentic-J](./Agent/Domain-Agent/Bio-Science/%5BArxiv%202606.02080%5D%20Agentic-J/) | arXiv 2606.02080 | ISAS Dortmund (AMBIOM) 等 | **Bio-Science（基础收录）**- 面向 ImageJ/Fiji 的容器化多智能体助手 |
| [CopilotJ](./Agent/Domain-Agent/Bio-Science/%5BNature%20Methods%202026%5D%20CopilotJ%20%28%E6%B8%AF%E7%90%86%E5%B7%A5%29/) | Nature Methods 2026 | PolyU / GDIIST 等 | **Bio-Science（基础收录）**- 对话式多智能体生物图像分析系统 |
| [FinMem](./Agent/Domain-Agent/Finance/%5BarXiv%202311.13743%5D%20FinMem/) | arXiv 2311.13743 | Stevens Institute of Technology | **Finance（系统，基础收录）**- 分层记忆与角色设计的 LLM 交易 Agent |
| [FinAgent](./Agent/Domain-Agent/Finance/%5BarXiv%202402.18485%5D%20FinAgent%20%28NTU-NUS-%E6%B5%99%E5%A4%A7%29/) | arXiv 2402.18485 | NTU / NUS / ZJU / SMU | **Finance（系统，基础收录）**- 多模态、工具增强的金融交易 Agent，双层反思 + 多样化记忆检索 |
| ⭐ [Eliza](./Agent/Domain-Agent/Finance/%5BarXiv%202501.06781%5D%20Eliza%20%28MIT%29%20%E2%9C%85%E2%AD%90/) | arXiv 2501.06781 | Eliza Labs / **MIT** 等 | **Finance/Web3（系统，已批读）**- Web3 友好的 AI Agent 操作系统 |
| [Web3Agent](./Agent/Domain-Agent/Finance/%5BACM%20TWEB%202026%5D%20Web3Agent%20%E2%9C%85/) | ACM TWEB 2026 | 对外经贸 / 庆应义塾大学 | **Finance/Web3（系统，已批读）**- LLM Agent 端到端链上操作，六模块流水线 + 领域专用 RAG，94.1% Query SR / 80.3% Op SR |
| ⭐ [FinEvo-Bench](./Agent/Domain-Agent/Finance/%5BArxiv%202608.06144%5D%20FinEvo-Bench%20%28%E5%8C%97%E8%88%AA-%E9%98%BF%E9%87%8CQwen%29%20%E2%9C%85%E2%AD%90/) | arXiv 2608.06144 | 北航 / **Alibaba Qwen** DianJin | **Finance（基准，已通读）**- 6 金融领域 × 120 开放式多文件题纵向自进化基准；Skill-only (93.71) 胜无约束 Memory+Skills (89.47) |
| ⭐ [BigFinanceBench](./Agent/Domain-Agent/Finance/%5BArxiv%202606.03829%5D%20BigFinanceBench%20%28OpenAI%29%20%E2%AD%90/) | arXiv 2606.03829 | Rogo / **OpenAI** | **Finance（基准，基础收录）**- 928 道从业者金融研究题（15,656 条 Rubric）；榜首仅 `58.8%`，瓶颈在检索与口径定义 |
| [ATLAS-Finance](./Agent/Domain-Agent/Finance/%5BArxiv%202611.22085%5D%20ATLAS-Finance%20%E2%9C%85/) | arXiv 2611.22085 | Handshake AI | **Finance（基准，已通读）**- 13 模拟投行工作区 100 道长程建模题 + 14,280 条 Rubric；最强 `Pass@1` 仅 `10.7%`，Upfront 对照涨 +7.5～+11.8 分，金融逻辑错误占根因 `53.8%` |
| [FrontierFinance](./Agent/Domain-Agent/Finance/%5BArxiv%202608.11683%20TR%5D%20FrontierFinance/) | arXiv 2608.11683 | Samaya AI | **Finance（基准，基础收录）**- 220 题 / 11,543 条溯源 Rubric 的全公开开放域投研工作流基准 |
| [Finance-Last-Exam](./Agent/Domain-Agent/Finance/%5BArxiv%202612.10511%20TR%5D%20Finance-Last-Exam%20%28MiniMax%29%20%E2%9C%85/) | arXiv 2612.10511 (TR) | **MiniMax** | **Finance（基准，已通读）**- 5 垂类 28 长程污染数据室任务 + 1,346 细则（89 条 MD 级硬门禁）；Brief `49.8 → 27.6`（`0/8 ≥ 40`），Mechanical vs. Judgment 剪刀差 `+10.5 pp` |
| [BankerToolBench](./Agent/Domain-Agent/Finance/%5BArxiv%202604.11304%5D%20BankerToolBench%20%28Handshake%20AI%29/) · [BlueFin](./Agent/Domain-Agent/Finance/%5BArxiv%202605.30907%5D%20BlueFin%20%28Longitude%20Labs%29/) · [GAUGE](./Agent/Domain-Agent/Finance/%5BArxiv%202607.24889%5D%20GAUGE/) · [FrontierFinance-CU](./Agent/Domain-Agent/Finance/%5BArxiv%202604.05912%5D%20FrontierFinance-CU/) | arXiv 2604–2607 | Handshake AI / Longitude / 上交-NTU-清华 等 / Kensho-MIT | **Finance（投行与表格建模基准，4 篇基础收录）**- 多文件交付件 / 131 题电子表格活公式 / 1,001 份估值分布校准 / >18h Computer-Use |
| [Hedge-Bench](./Agent/Domain-Agent/Finance/%5BArxiv%202606.03918%5D%20Hedge-Bench%20%28Trata%29/) · [FinFIRST](./Agent/Domain-Agent/Finance/%5BArxiv%202609.25192%5D%20FinFIRST%20%28%E8%9A%82%E8%9A%81InclusionAI%29/) · [Finance-Agent-Benchmark](./Agent/Domain-Agent/Finance/%5BArxiv%202508.00828%5D%20Finance-Agent-Benchmark%20%28Vals%20AI%29/) · [FinSearchComp](./Agent/Domain-Agent/Finance/%5BICLR%202026%5D%20FinSearchComp/) · [FinGAIA](./Agent/Domain-Agent/Finance/%5BArxiv%202507.17186%5D%20FinGAIA/) · [BizFinBench-v2](./Agent/Domain-Agent/Finance/%5BArxiv%202601.06401%5D%20BizFinBench-v2/) | ICLR 2026 / arXiv 2507–2609 | Trata / **Ant Group** / Vals AI / **ByteDance Seed** / 上财 / HiThink | **Finance（深搜与中文/双语投研基准，6 篇基础收录）**- 冻结快照预测 / 138 信源溯源 / 537 题 EDGAR 基线 / 全球+大中华 635 题 / 7 子行业 / 28,860 真实用户题 |
| [LiveTradeBench](./Agent/Domain-Agent/Finance/%5BICLR%202026%5D%20LiveTradeBench/) · [QuantBench](./Agent/Domain-Agent/Finance/%5BArxiv%202504.18600%5D%20QuantBench/) · [InvestorBench](./Agent/Domain-Agent/Finance/%5BACL%202025%5D%20InvestorBench/) · [FinBen](./Agent/Domain-Agent/Finance/%5BNeurIPS%202024%5D%20FinBen/) | NeurIPS 2024 / ACL 2025 / ICLR 2026 / arXiv | UIUC / HKUST / Stevens / The FinAI | **Finance（量化/实时交易与综合基准，4 篇基础收录）**- 美股+Polymarket 实盘流 / 量化全流程平台 / 多资产交易 / 36 数据集奠基基准 |

#### 🌍 Economic World Model（经济世界模型与多智能体仿真，21 篇）
面向社会/人群、宏观政策、金融市场微观结构与制度共演化的多智能体经济世界模型；路线图与 L1–L6 能力阶梯见 [Agent/Economic-World-Model/README.md](./Agent/Economic-World-Model/README.md)，57 篇全景时间线见 [TIMELINE.md](./Agent/Economic-World-Model/TIMELINE.md)。

| 论文 | 发表 / ID | 机构 | 脉络与核心特点 |
|------|-----------|------|----------------|
| ⭐ [Generative Agents](./Agent/Economic-World-Model/%5BUIST%202023%5D%20Generative-Agents%20%28Stanford-Google%29%20%E2%AD%90/) | UIST 2023 (`2304.03442`) | **Stanford** / **Google** | 社会仿真（L3 起点）：Smallville 25 人 AI 小镇，记忆流—反思—规划奠基作（仅收录） |
| ⭐ [Concordia](./Agent/Economic-World-Model/%5BArxiv%202312.03664%5D%20Concordia%20%28DeepMind%29%20%E2%AD%90/) | arXiv 2312.03664 | **Google DeepMind** | 社会仿真：通用 GABM 开源库，首创 Game Master 仲裁物理/社会/数字规则（仅收录） |
| ⭐ [Generative-Agent-1000](./Agent/Economic-World-Model/%5BArxiv%202411.10109%5D%20Generative-Agent-1000%20%28Stanford-DeepMind%29%20%E2%AD%90/) | arXiv 2411.10109 | **Stanford** / **Google DeepMind** 等 | 社会仿真校准（Simile 前身）：1,052 真人深访降 GSS 失真 53.5%，**但未消经济博弈超理性**（仅收录） |
| ⭐ [OASIS](./Agent/Economic-World-Model/%5BArxiv%202411.11581%5D%20OASIS%20%28%E4%B8%8A%E6%B5%B7AI%20Lab%29%20%E2%AD%90/) | arXiv 2411.11581 | Shanghai AI Lab / CAMEL-AI 等 | 社会仿真：百万级开源社交网络仿真器，复现极化与羊群效应（仅收录） |
| ⭐ [AgentSociety](./Agent/Economic-World-Model/%5BArxiv%202502.08691%5D%20AgentSociety%20%28%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | arXiv 2502.08691 | 清华大学 | 社会仿真：万级主体 × 500 万交互城市社会实验平台，覆盖 UBI 与灾害冲击（仅收录） |
| ⭐ [MatrAIx](./Agent/Economic-World-Model/%5BArxiv%202608.04205%5D%20MatrAIx%20%28Harvard-MIT-Stanford%29%20%E2%9C%85%E2%AD%90/) | arXiv 2608.04205 | **Harvard** / **MIT** / **Stanford** / **UC Berkeley** 等 | 人口底座（收录 + 通读）：83 亿（开源 100 万）× 1,290 维 Persona 库，坦承跨模型结论剧烈漂移（极差 71.3 pp）且个体一致率 $\kappa \approx 0$ |
| ⭐ [AI Economist](./Agent/Economic-World-Model/%5BScience%20Advances%202022%5D%20AI-Economist%20%28Salesforce-Harvard%29%20%E2%AD%90/) | Science Advances 2022 (`2108.02755`) | Salesforce / **Harvard** | 宏观政策（L5 奠基）：双层深度 MARL 税制演化，面对避税套利仍优于 Saez 理论解（仅收录） |
| ⭐ [Homo Silicus](./Agent/Economic-World-Model/%5BArxiv%202301.07543%5D%20Homo-Silicus%20%28MIT%29%20%E2%AD%90/) | arXiv 2301.07543 | **MIT Sloan** / NBER | 宏观政策：将 LLM 作为“硅基经济人”低成本复刻行为经济学实验（仅收录） |
| ⭐ [EconAgent](./Agent/Economic-World-Model/%5BACL%202024%5D%20EconAgent%20%28%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | ACL 2024 (`2310.10436`) | 清华大学 | 宏观政策：LLM 感知与记忆驱动劳动消费决策，涌现菲利普斯曲线等宏观规律（仅收录） |
| ⭐ [EconGym](./Agent/Economic-World-Model/%5BArxiv%202506.12110%5D%20EconGym%20%28%E4%B8%AD%E7%A7%91%E9%99%A2-%E5%8C%97%E5%A4%A7-NTU%29%20%E2%AD%90/) | arXiv 2506.12110 | 中科院自动化所 / 北大 / NTU 等 | 宏观政策：11 角色 × 25+ 经济任务 × 万级主体测试床（仅收录） |
| ⭐ [LLM Economist](./Agent/Economic-World-Model/%5BArxiv%202507.15815%5D%20LLM-Economist%20%28Princeton%29%20%E2%AD%90/) | arXiv 2507.15815 | **Princeton** 等 | 宏观政策（L5）：人口普查采样工人 + 上下文 RL 规划者演化分段税率（仅收录） |
| ⭐ [ABIDES](./Agent/Economic-World-Model/%5BArxiv%201904.12066%5D%20ABIDES%20%28Georgia%20Tech%29%20%E2%AD%90/) | arXiv 1904.12066 | Georgia Tech / J.P. Morgan | 金融市场（L1/L2）：仿纳斯达克 ITCH/OUCH 的高保真 LOB 市场仿真器（仅收录） |
| [StockAgent](./Agent/Economic-World-Model/%5BACM%20TIST%202026%5D%20StockAgent%20%28%E5%8C%97%E5%A4%A7%29/) | ACM TIST 2026 (`2407.18957`) | Rutgers / 北大等 | 金融市场：去泄漏受控多智能体股市，隔离测试利率、财报与新闻对交易的影响（仅收录） |
| ⭐ [TwinMarket](./Agent/Economic-World-Model/%5BArxiv%202502.01506%5D%20TwinMarket%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1%29%20%E2%AD%90/) | arXiv 2502.01506 | 香港中文大学（深圳）等 | 金融市场：行为金融偏差与情绪传播耦合模拟股市，涌现泡沫与踩踏（仅收录） |
| ⭐ [LLM-Not-Human-Traders](./Agent/Economic-World-Model/%5BArxiv%202502.15800%5D%20LLM-Not-Human-Traders%20%28Caltech%29%20%E2%AD%90/) | arXiv 2502.15800 | Caltech（Colin Camerer 等） | 金融市场祛魅：实验金融证实 LLM 过度教科书理性、方差低、难生泡沫（仅收录） |
| [FinEvo](./Agent/Economic-World-Model/%5BArxiv%202602.00948%5D%20FinEvo/) | arXiv 2602.00948 | Mingxi Zou 等 | 金融市场（L3/L4）：规则/DL/RL/LLM 生态市场博弈，取代静态孤立回测揭示策略崩溃与结盟（仅收录） |
| ⭐ [Agentic-Economies-Blueprint](./Agent/Economic-World-Model/%5BArxiv%202608.06020%5D%20Agentic-Economies-Blueprint%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-NTU-Cornell%29%20%E2%AD%90/) | arXiv 2608.06020 | 港中深 / NTU / Cornell 等 | **EWM 总纲**：737 篇实证综述、L1–L6 能力阶梯与四层运行时蓝图（仅收录） |
| ⭐ [WonderEcon](./Agent/Economic-World-Model/%5BEMNLP%202026%5D%20WonderEcon%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1%29%20%E2%AD%90/) | EMNLP 2026 Best Demo | 港中深等 | EWM 前沿（L6 交互）：五大市场宏观闭环 + 四步报价链 + 浏览器人类接管反事实系统（仅收录） |
| ⭐ [S2-MAS](./Agent/Economic-World-Model/%5BArxiv%202610.27746%5D%20S2-MAS%20%E2%AD%90/) | arXiv 2610.27746 | Yang Li / Ye Luo 等 | EWM 规模化（L4）：5 亿家庭画像 + 显式账本 + 专训小模型策略，14 GPU 4 小时跑 2.88 亿账本态（仅收录） |
| ⭐ [JaxMARL-BC](./Agent/Economic-World-Model/%5BArxiv%202610.28907%5D%20JaxMARL-BC%20%E2%AD%90/) | arXiv 2610.28907 | Daniele Montagnani 等 | EWM 加速底座（L2/L4）：JAX 提速 75×–724× 秒级跑 20 万 MARL 家庭并校验 DSGE 极限（仅收录） |
| ⭐ [Economic-World-Model](./Agent/Economic-World-Model/%5BArxiv%202611.32663%5D%20Economic-World-Model%20%28%E4%B8%AD%E7%A7%91%E9%99%A2%29%20%E2%AD%90/) | arXiv 2611.32663 | 中科院自动化所等 | EWM 同名新作（L5/L6）：微数据学家庭策略 + 宏观校准结构转移，消费分布重合 94.9%（仅收录） |

---

### 🦾 Embodied AI（物理世界具身智能与机器人控制主线，100 篇）
原 `Robotic/` 于 `2026-12-10` 更名为 [`Embodied-AI/`](./Embodied-AI/)，集中收录具身 VLA 策略、物理世界模型、实时动作分块推理加速与具身 Agent；主线总览见 [Embodied-AI/README.md](./Embodied-AI/README.md)。

#### 🌐 VLA & World Model（37 篇）
视觉-语言-动作模型、具身物理世界模型与 RL 训练系统

| 论文 | 会议 | 机构 | 方法特点 |
|------|------|------|----------|
| [RoboBrain](./Embodied-AI/VLA-WM/%5BCVPR%202025%5D%20RoboBrain%20%28%E5%8C%97%E5%A4%A7-%E6%99%BA%E6%BA%90%29%20%E2%9C%85/) | CVPR 2025 | PKU / BAAI | LLaVA + A-LoRA/T-LoRA，ShareRobot 数据集 |
| [RoboBrain 2.0](./Embodied-AI/VLA-WM/%5BArxiv%202507.02029%5D%20RoboBrain-2.0%20%28%E5%8C%97%E5%A4%A7-%E6%99%BA%E6%BA%90%29%20%E2%9C%85/) | arXiv 2507.02029 | PKU / BAAI | Qwen2.5-VL base，统一空间 + 时间推理 |
| [RoboBrain 2.5](./Embodied-AI/VLA-WM/%5BArxiv%202601.14352%5D%20RoboBrain-2.5%20%28%E5%8C%97%E5%A4%A7-%E6%99%BA%E6%BA%90%29%20%E2%9C%85/) | arXiv 2601.14352 | PKU / BAAI | 精确 3D 空间推理 + 密集时间价值估计 |
| ⭐ [π0](./Embodied-AI/VLA-WM/%5BCoRL%202025%5D%20pi0%20%28PI%29%20%E2%9C%85%E2%AD%90/) | CoRL 2025 | **Physical Intelligence (PI)** | Flow matching policy |
| ⭐ [π0.5](./Embodied-AI/VLA-WM/%5BCoRL%202025%20Oral%5D%20pi0.5%20%28PI%29%20%E2%9C%85%E2%AD%90/) | CoRL 2025 Oral | **Physical Intelligence (PI)** | VLM-based robot policy |
| ⭐ [π0.6-RECAP](./Embodied-AI/VLA-WM/%5BICLR%202026%5D%20Pi0.6-RECAP%20%28PI%29%20%E2%9C%85%E2%AD%90/) | ICLR 2026 | **Physical Intelligence (PI)** | CoT reasoning robot policy |
| ⭐ [π0.6-MEM](./Embodied-AI/VLA-WM/%5BPI%202026%5D%20MEM%20%28PI-Stanford-Berkeley-MIT%29%20%E2%9C%85%E2%AD%90/) | PI 2026-03 | **Physical Intelligence (PI)** / **Stanford** / **UC Berkeley** / **MIT** | **多尺度具身记忆** - 短时视频记忆（ViT 空时注意力）+ 长时语言记忆，支持 15 分钟长任务，in-context 自适应 |
| ⭐ [Cosmos Policy](./Embodied-AI/VLA-WM/%5BArxiv%202601.16163%5D%20Cosmos-Policy%20%28NVIDIA-Stanford%29%20%E2%9C%85%E2%AD%90/) | arXiv 2601.16163 | NVIDIA / **Stanford** | **Video Model → Policy**，Latent Frame Injection，零架构修改，LIBERO 98.5% / RoboCasa 67.1% / ALOHA 93.6% SOTA |
| ⭐ [Ctrl-World](./Embodied-AI/VLA-WM/%5BICLR%202026%5D%20Ctrl-World%20%28Stanford-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85%E2%AD%90/) | ICLR 2026 (`2510.10125`) | **Stanford** / 清华大学 | 面向机器人操作的可控生成式世界模型 |
| ⭐ [VLAW](./Embodied-AI/VLA-WM/%5BarXiv%202602.12063%5D%20Iterative%20Co-Improvement%20of%20VLA%20Policy%20and%20World%20Model%20%28Stanford-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85%E2%AD%90/) | arXiv 2602.12063 | **Stanford** / 清华大学 | 迭代修正世界模型过度乐观偏差 + 合成数据提升 VLA，DROID 5 任务 +39.2%（另见 [VLAW 精读副本](./Embodied-AI/VLA-WM/%5BarXiv%202026%5D%20VLAW%20%28Stanford-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85%E2%AD%90/)） |
| [WoVR](./Embodied-AI/VLA-WM/%5BarXiv%202602.13977%5D%20WoVR%20World%20Models%20as%20Reliable%20Simulators%20for%20VLA%20RL%20%28%E6%B8%85%E5%8D%8E-%E4%B8%AD%E7%A7%91%E9%99%A2%29%20%E2%9C%85/) | arXiv 2602.13977 | 清华大学 / 中科院自动化所 / 无问芯穹 | Hallucination-aware RL 框架：KIR + PACE + Wan 5B World Model，LIBERO +29.3pp，真实机器人 +30pp |
| ⭐ [Robo-Dopamine](./Embodied-AI/VLA-WM/%5BCVPR%202026%5D%20Robo-Dopamine%20%28%E5%8C%97%E5%A4%A7-%E6%99%BA%E6%BA%90%29%20%E2%9C%85%E2%AD%90/) | CVPR 2026 | PKU / BAAI / USyd / CAS | **通用过程奖励模型 GRM** - hop-based 相对进度 + 多视角融合 + PBRS policy-invariant shaping，150 rollouts → 95% SR |
| ⭐ [RLinf](./Embodied-AI/VLA-WM/%5BarXiv%202509.15965%5D%20RLinf%20%28%E6%B8%85%E5%8D%8E-%E5%8C%97%E5%A4%A7-Berkeley%29%20%E2%9C%85%E2%AD%90/) | arXiv 2509.15965 | 清华 / 无问芯穹 / PKU / **UC Berkeley** | **RL 训练系统** - M2Flow 宏微流变换，弹性流水线 + 上下文切换 + 自动调度，Embodied RL 2.43× 加速 |
| ⭐ [Motus](./Embodied-AI/VLA-WM/%5BArxiv%202512.13030%5D%20Motus%20%28%E6%B8%85%E5%8D%8E-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) | arXiv 2512.13030 | 清华大学 / PKU / 地平线 | **统一 Latent Action World Model** - MoT（Wan5B+Qwen3-VL-2B+Action）三专家共享注意力，光流 latent action 跨本体 |
| [Action-Sketcher](./Embodied-AI/VLA-WM/%5BArxiv%202601.01618%5D%20Action-Sketcher%20%28%E5%8C%97%E5%A4%A7-%E6%99%BA%E6%BA%90%29%20%E2%9C%85/) | arXiv 2601.01618 | PKU / BAAI / USyd / CAS | 以视觉草图（Visual Sketches）衔接长程操作推理与动作执行 |
| [LaST0](./Embodied-AI/VLA-WM/%5BarXiv%202601.05248%5D%20LaST0%20%28%E5%8C%97%E5%A4%A7-%E5%8C%97%E8%88%AA-%E6%B8%AF%E4%B8%AD%E6%96%87%29%20%E2%9C%85/) | ICML 2026 (`2601.05248`) | PKU / 北航 / CUHK | 面向机器人 VLA 的隐空间时空思维链（Latent Spatio-Temporal CoT） |
| [Fast-WAM](./Embodied-AI/VLA-WM/%5BArxiv%202603.16666%5D%20Fast-WAM%20%28%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) | arXiv 2603.16666 | 清华 IIIS / 星海图 | 审视 World Action Models 推理时是否必须显式想象未来视频 |
| [LeWorldModel](./Embodied-AI/VLA-WM/%5BArxiv%202603.19312%5D%20LeWorldModel%20%28Mila-NYU%29%20%E2%9C%85/) | arXiv 2603.19312 | Mila / NYU（Yann LeCun 等） | 从像素稳定端到端训练的 JEPA 世界模型 |
| ⭐ [Xiaomi Robotics 1](./Embodied-AI/VLA-WM/%5BArxiv%202607.15330%20TR%5D%20Xiaomi-Robotics-1%20%28%E5%B0%8F%E7%B1%B3%29%20%E2%AD%90/) | arXiv 2607.15330 TR | **Xiaomi** | **10 万小时 UMI 真实轨迹预训练** + 场景状态转移自动语言标注，RoboCasa365 57.6% / RoboDojo 20.07 分（基础收录） |
| ⭐ [Meituan Robotics 0](./Embodied-AI/VLA-WM/%5BArxiv%202611.08577%20TR%5D%20Meituan-Robotics-0%20%28%E7%BE%8E%E5%9B%A2%29%20%E2%AD%90/) | arXiv 2611.08577 TR | **Meituan** | **VLA + 事件驱动 Agent**，Rollback 正负监督 CFG-DAgger、异步动作块合并，RoboTwin 2.0 93.6%（基础收录） |
| ⭐ [Gemini Veo Policy Eval](./Embodied-AI/VLA-WM/%5BArxiv%202512.10675%20TR%5D%20Gemini-Veo-Policy-Eval%20%28Google%20DeepMind%29%20%E2%AD%90/) | arXiv 2512.10675 TR | **Google DeepMind** | **Veo 视频模型当策略评测器**：常规 / OOD / 安全红队全谱评测，1,600+ 次真机校验（基础收录） |
| [MLA](./Embodied-AI/VLA-WM/%5BArxiv%202509.26642%5D%20MLA%20%28%E5%8C%97%E5%A4%A7-%E5%8C%97%E4%BA%AC%E4%BA%BA%E5%BD%A2%29/) · ⭐ [Physical-Words](./Embodied-AI/VLA-WM/%5BArxiv%202610.26854%5D%20Physical-Words%20%28NVIDIA-%E5%8C%97%E5%A4%A7-Berkeley%29%20%E2%AD%90/) · [Lift3D-VLA](./Embodied-AI/VLA-WM/%5BArxiv%202607.06564%5D%20Lift3D-VLA%20%28%E5%8C%97%E5%A4%A7%29/) · [TwinRL](./Embodied-AI/VLA-WM/%5BArxiv%202602.09023%5D%20TwinRL%20%28%E5%8C%97%E5%A4%A7-%E6%B8%85%E5%8D%8E%29/) · [DualVLA](./Embodied-AI/VLA-WM/%5BArxiv%202511.22134%5D%20DualVLA%20%28%E4%B8%AD%E7%A7%91%E5%A4%A7-%E5%8C%97%E5%A4%A7%29/) · [ManualVLA](./Embodied-AI/VLA-WM/%5BArxiv%202512.02013%5D%20ManualVLA%20%28%E5%8C%97%E5%A4%A7-%E6%B8%AF%E4%B8%AD%E6%96%87%29/) · [RoboMIND-2.0](./Embodied-AI/VLA-WM/%5BArxiv%202512.24653%5D%20RoboMIND-2.0%20%28%E5%8C%97%E5%A4%A7-%E5%8C%97%E4%BA%AC%E4%BA%BA%E5%BD%A2%29/) | 2509 – 2610 | **PKU** / **NVIDIA** / **UC Berkeley** / 北京人形 / USTC / CUHK | **刘卓洋 / 北大 HMI 组 VLA 与世界建模线（7 篇）**：多感官未来预测（MLA）、动作词隐空间推理（PhysWord，LIBERO-Long 99.6%）、3D 几何未来预测、数字孪生 RL、动作退化与双教师蒸馏、说明书 CoT、RoboMIND 2.0 数据（另：AW-0 三流 Agentic WAM 见 Embodied Agent） |
| ⭐ [SuperMimic](./Embodied-AI/VLA-WM/%5BArxiv%202610.28480%5D%20SuperMimic%20%28Berkeley%29%20%E2%AD%90/) · [DynaMimic](./Embodied-AI/VLA-WM/%5BArxiv%202611.32944%5D%20DynaMimic%20%28%E6%B8%AF%E7%A7%91%E5%B9%BF-%E6%99%BA%E5%85%83%29/) · [Taming-WM-Gradients](./Embodied-AI/VLA-WM/%5BArxiv%202612.05318%5D%20Taming-WM-Gradients/) · [Trust-What-Repeats](./Embodied-AI/VLA-WM/%5BArxiv%202611.27648%5D%20Trust-What-Repeats%20%28CTU%E5%B8%83%E6%8B%89%E6%A0%BC%29/) · [Muscle-Driven-WM](./Embodied-AI/VLA-WM/%5BArxiv%202611.33460%5D%20Muscle-Driven-WM%20%28%E6%B8%85%E5%8D%8E%29/) · ⭐ [Holosoma-Tracker](./Embodied-AI/VLA-WM/%5BArxiv%202611.40248%5D%20Holosoma-Tracker%20%28Amazon%20FAR%29%20%E2%AD%90/) · [BlinkMimic](./Embodied-AI/VLA-WM/%5BArxiv%202611.16422%5D%20BlinkMimic/) · [XMimic-XSoma](./Embodied-AI/VLA-WM/%5BArxiv%202611.20452%5D%20XMimic-XSoma%20%28TU%20Darmstadt%29/) | 2610 – 2612 | **UC Berkeley** / **Amazon FAR** / HKUST(GZ)-AgiBot / Tsinghua / TU Darmstadt / CTU | **可微世界模型 × 人形全身控制（SuperMimic 系，8 篇）**：世界模型给跟踪策略解析梯度，单卡 3 h 超 128 卡 7 天基线（>1000× 省算力）；后续补物理先验、梯度封顶、肌骨人体、开源统一评测与 1 分钟训练 |

#### ⚡ VLA Real-Time Chunking（4 篇）
VLA 实时推理加速 - Action Chunking 的异步执行与校正

| 论文 | 会议 | 机构 | 方法特点 |
|------|------|------|----------|
| ⭐ [RTC](./Embodied-AI/VLA-RTC/%5BNeurIPS%202025%5D%20RTC%20%28PI-Berkeley%29%20%E2%9C%85%E2%AD%90/) | NeurIPS 2025 | **Physical Intelligence (PI)** / **UC Berkeley** | **Real-Time Chunking** - 推理时 inpainting 异步执行，无需重训练，高动态任务 |
| ⭐ [Training-time RTC](./Embodied-AI/VLA-RTC/%5BArxiv%202512.05964%5D%20Training-time%20RTC%20%28PI%29%20%E2%AD%90/) | arXiv 2512.05964 | **Physical Intelligence (PI)** | 训练时模拟延迟 + action prefix conditioning，RTC 的 drop-in 替代，更低开销 |
| ⭐ [VLASH](./Embodied-AI/VLA-RTC/%5BArxiv%202512.01031%5D%20VLASH%20%28MIT-NVIDIA%29%20%E2%9C%85%E2%AD%90/) | arXiv 2512.01031 | **MIT Han Lab** / NVIDIA | Future-State-Aware 异步推理，2.03× 加速 / 17.4× 反应延迟降低 |
| [A2C2](./Embodied-AI/VLA-RTC/%5BArxiv%202509.23224%5D%20A2C2%20Leave-No-Observation-Behind%20%28UTokyo%29%20%E2%9C%85/) | arXiv 2509.23224 | The University of Tokyo | 轻量校正头，per-step correction，+23% over RTC on Kinetix，plug-in |

#### 🤖 Embodied Agent（具身 Agent：底座、Harness、RSI 与评测，59 篇）
2026-12-06 新建。具身大脑 12、具身 Harness 与 Robot-Use Agent 15、具身 RSI 11、工具调用 / 记忆与造数 5、评测基准 9、综述 5（另于 2026-12-07 增收 [HarnessVLN](./Embodied-AI/Embodied-Agent/%5BArxiv%202609.15195%5D%20HarnessVLN%20%28AgiBot%29/) 与 [RSI-Anything](./Embodied-AI/Embodied-Agent/%5BArxiv%202610.13912%5D%20RSI-Anything/)）；完整分节表、RoboDojo 官方榜快照（2026-12-05）与北大 PyRUA 系列见 [Embodied-AI/Embodied-Agent/README.md](./Embodied-AI/Embodied-Agent/README.md)（下表列代表作）：

| 论文 | 发表 | 机构 | 方法特点 |
|------|------|------|----------|
| ⭐ [Gemini Robotics 1.5](./Embodied-AI/Embodied-Agent/%5BArxiv%202510.03342%20TR%5D%20Gemini-Robotics-1.5%20%28Google%20DeepMind%29%20%E2%AD%90/) · ⭐ [Robix](./Embodied-AI/Embodied-Agent/%5BArxiv%202509.01106%20TR%5D%20Robix%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) · ⭐ [Hy-Embodied](./Embodied-AI/Embodied-Agent/%5BArxiv%202607.12894%20TR%5D%20Hy-Embodied-VLM-1.0%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) · ⭐ [RynnBrain 1.1](./Embodied-AI/Embodied-Agent/%5BArxiv%202607.17977%20TR%5D%20RynnBrain-1.1%20%28%E9%98%BF%E9%87%8C%E8%BE%BE%E6%91%A9%E9%99%A2%29%20%E2%AD%90/) · ⭐ [OmniBrain-0](./Embodied-AI/Embodied-Agent/%5BArxiv%202610.36013%20TR%5D%20OmniBrain-0%20%28%E5%B0%8F%E7%B1%B3-%E6%BE%B3%E5%A4%A7-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) · ⭐ [ME-Brain](./Embodied-AI/Embodied-Agent/%5BArxiv%202609.24271%20TR%5D%20ME-Brain-1.0%20%28%E7%90%86%E6%83%B3%E6%B1%BD%E8%BD%A6%29%20%E2%AD%90/) | 2509 – 2610 | **Google DeepMind** / **ByteDance Seed** / **Tencent** / **Alibaba DAMO** / **Xiaomi** / **Li Auto** | **大厂具身大脑**：高层具身推理编排 + VLA 执行、交互与打断处理、动作中心预训练、多教师蒸馏与 RSI 数据飞轮 |
| ⭐ [Embo-Harness](./Embodied-AI/Embodied-Agent/%5BArxiv%202611.31201%5D%20Embo-Harness%20%28NTU-%E5%95%86%E6%B1%A4%29%20%E2%AD%90/) · ⭐ [Show-Harness](./Embodied-AI/Embodied-Agent/%5BArxiv%202609.10522%5D%20Show-Harness%20%28NUS%29%20%E2%AD%90/) · ⭐ [HexaShell](./Embodied-AI/Embodied-Agent/%5BArxiv%202610.23479%5D%20HexaShell%20%28HexaFuture%29%20%E2%AD%90/) · ⭐ [PyRUA-Lean](./Embodied-AI/Embodied-Agent/%5BArxiv%202610.01939%5D%20PyRUA-Lean%20%28%E5%8C%97%E5%A4%A7-NUS-NVIDIA%29%20%E2%AD%90/) · ⭐ [SOLVE](./Embodied-AI/Embodied-Agent/%5BArxiv%202611.34750%5D%20SOLVE%20%28%E6%B8%85%E5%8D%8E-NVIDIA%29%20%E2%AD%90/) | 2609 – 2611 | **NTU** / **NUS** / HexaFuture / **PKU** / **Tsinghua**-**NVIDIA** | **前沿模型当策略（RUA）**：Harness 六条经验、语义动作单元、编码 Agent 写工具（RoboDojo 榜首 89.8%）、代码 cell 省 65% Token、稀疏关键位姿 |
| ⭐ [ENPIRE](./Embodied-AI/Embodied-Agent/%5BArxiv%202606.19980%5D%20ENPIRE%20%28NVIDIA-CMU-Berkeley%29%20%E2%AD%90/) · ⭐ [RAX](./Embodied-AI/Embodied-Agent/%5BArxiv%202610.22496%5D%20RAX%20%28%E5%93%88%E4%BD%9B-NVIDIA-Berkeley-MIT-Stanford%29%20%E2%AD%90/) · ⭐ [SHAPER](./Embodied-AI/Embodied-Agent/%5BArxiv%202608.11350%5D%20SHAPER%20%28Microsoft-%E4%B8%9C%E5%8C%97%E5%A4%A7%E5%AD%A6%29%20%E2%AD%90/) · [RSIJudge](./Embodied-AI/Embodied-Agent/%5BArxiv%202611.08318%5D%20RSIJudge-Criteria-Exposure%20%28%E5%8C%97%E5%A4%A7%29/) | 2606 – 2611 | **NVIDIA** / **Harvard** / **MIT** / **Stanford** / **UC Berkeley** / **Microsoft** / PKU | **具身 RSI**：真机「重置-执行-验证-改进」闭环、探索规模 → 泛化、Skill + Harness 自演化、判据暴露祛魅 |
| ⭐ [RoboDojo](./Embodied-AI/Embodied-Agent/%5BArxiv%202607.04434%5D%20RoboDojo%20%28%E6%B8%AF%E5%A4%A7-Berkeley-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) · ⭐ [Has GPT-6-Astra Achieved Embodied Intelligence?](./Embodied-AI/Embodied-Agent/%5BArxiv%202610.22471%20TR%5D%20Has-GPT-6-Astra-Embodied%20%28%E5%95%86%E6%B1%A4%29%20%E2%AD%90/) · ⭐ [Towards Agentic Robots](./Embodied-AI/Embodied-Agent/%5BArxiv%202610.20442%5D%20Survey-Agentic-Robots%20%28%E6%B8%AF%E4%B8%AD%E6%96%87-%E5%A4%8D%E6%97%A6-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | 2607 – 2610 | **HKU** / **SenseTime** / **CUHK** | **评测与综述**：仿真 + 真机统一榜、System 2 + System 1 闭环评测、Model / Data / Environment / Harness 四域地图 |

---

## 目录结构

```
paper-reading/
├── Foundation-Models/               # 主线 1（底层）：基础模型、架构、Infra 与底座评测（5 个子方向，91 篇）
│   ├── README.md                    # Foundation Models 主线地图与 91 篇总表
│   ├── LLM/                         # 语言/全模态/Agentic 旗舰 TR 与注意力/MoE/残差/后训练架构（22 篇）
│   ├── Video-Generation/            # 原生视频与音画交互底座（10 篇，1 篇 ✅）
│   ├── World-Model/                 # 物理世界模型与交互仿真引擎（6 篇）
│   ├── Infra/                       # 训推与压缩量化基础设施（51 篇，22 篇 ✅）
│   │   ├── Kernels-Compilation/     # GPU 算子内核、Tile/多卡 DSL、编译器与 Agent 引擎工厂（8 篇，1 篇 ✅）
│   │   ├── Serving-KV/              # 推理服务、PD/AF 分离、KV 目录与投机调度（9 篇，1 篇 ✅）
│   │   ├── Training-RL-Infra/       # MoE/MLLM 分布式训练、异步 RL 与高并发沙盒云（9 篇，1 篇 ✅）
│   │   ├── Quantization/            # 低比特权重量化、KV 压缩与 2:4 稀疏 FP4（6 篇）
│   │   └── Token-Compression/       # MLLM 视觉 Token 压缩专题（19 篇全精读 ✅）
│   └── Evaluation/                  # 纯底座原生能力与防污染评测（CL-bench / WildTrace）
│
├── Agent/                           # 主线 2（数字环境）：Agent 系统、技能与自进化（8 个子方向）
│   ├── README.md                    # Agent 主线地图：子方向怎么分、新论文放哪
│   ├── Multi-Agent/                 # 通用多智能体编排、派发、动态拓扑、异构路由与跨会话/记忆协同
│   ├── Skills/                      # Agent Skill（SKILL.md）文本优化、超图检索、子代理对照与 RL 共演化
│   ├── RSI/                         # 递归自我改进（RSI）全谱系：综述/代码演化/自指/Harness×权重共演化
│   ├── Harness/                     # 静态/运行时框架、上下文工程（含 InsightPro）与防静默错误校验
│   ├── Memory/                      # 外置记忆 + 参数化记忆/TTT + 隐式记忆（含 MemSkill / AutoMem）
│   ├── Tool-Use/                    # CUA、Browser、GUI vs CLI / Shadow API 接口选型与写边界事务控制
│   ├── Evaluation-Benchmark/        # 通用 Agent 闭环基准（Benchmark）与失败归因/Harness Tax 审计
│   ├── Domain-Agent/                # 垂直领域 Agent 及其专属评测基准
│   │   ├── Bio-Science/             # 生物医学与自然科学发现（Biomni / NatureBench / TB-Science 等）
│   │   └── Finance/                 # 金融投研与 Web3（FinMem / FinAgent / Eliza / BigFinanceBench 等）
│   └── Economic-World-Model/        # 经济世界模型与多智能体社会/宏观/市场仿真
│
├── Embodied-AI/                     # 主线 3（物理世界）：具身智能与机器人控制（原 Robotic/，3 个子方向）
│   ├── README.md                    # Embodied AI 主线地图（共 100 篇）
│   ├── VLA-WM/                      # VLA 策略 + 物理世界模型 + 具身 RL 系统（37 篇）
│   ├── VLA-RTC/                     # VLA 实时动作分块异步推理加速（4 篇）
│   └── Embodied-Agent/              # 具身大脑、Robot-Use Agent Harness、具身 RSI 与评测（59 篇）
│
├── zotero/                          # 和 Zotero 的分工、插件清单、目录↔条目对照
├── zotero-export/                   # Zotero 笔记和批注的 Markdown 镜像（zot.py export 生成，不手改）
├── docs/batch-reading-format.md     # 批读格式与 MinerU 解析参考
├── scripts/                         # check_repository.py、mark_paper.py、radar_arxiv.py、repo_status.py、verify_bibtex.sh
├── AGENTS.md                        # agent 在本仓库的工作约定（CLAUDE.md 导入它）
├── LESSONS.md                       # 读论文学到的做法，待回流到 agent-skills
├── FIGURES.md                       # 读到的好图，figure-skills 参考图库候选
└── README.md                        # 本文件
```

每个课题有多少篇、读到多深，不写在这里（手写的数字会过期），跑 `python3 scripts/repo_status.py` 现查。

---

## 论文文件夹结构

每篇论文包含：
```
[会议 年份] 论文名 ✅/   # 完成精读（sections/ 逐节批读，或新版全文大纲+原文图表/红框精讲）加 ✅；重点加 ⭐（→ ✅⭐）
├── README.md           # 论文概览 + Section 导航
├── sections/           # 批读笔记（原文 + 内嵌批注）
│   ├── 00-abstract.md
│   ├── 01-introduction.md
│   └── ...
├── full.md             # MinerU 解析的完整内容
├── images/             # 论文图片（MinerU 提取）
├── images/annotated/   # 原图副本上的编号红框标注图（有才建）
├── content_list.json   # 结构化内容
└── （PDF、layout.json、result.zip 不进仓库，在 Zotero / Dropbox `Zotero-PDF/<课题>/`）
```

---

## 命名规范

文件夹命名: `[会议 年份] 论文名 (<主流机构>)`（国内机构用中文简称、海外机构用英文，括号写在论文名后、状态标前；主流大厂或顶尖高校标 1–2 个，非主流独立/小众单位留空）
- 例: `[Arxiv 2508.07999] WideSearch (字节Seed) ⭐`
- 例: `[ICLR 2026] Terminal-Bench (Stanford-Anthropic) ✅⭐`
- 例: `[NeurIPS 2025] CDPruner (北大-字节) ✅⭐`

状态与重要度后缀（放目录末尾，使用纯单码点字符）：
- ` ✅`（`U+2705`）：已完成精读的论文目录（覆盖 `sections/` 逐节批读，以及新版全文大纲 + 原文图表/红框精讲；仅收录卡片不加）
- ` ⭐`（`U+2B50`）：Eason 指定的重点代表作；同时具备两者时固定为 ` ✅⭐`（统一通过 `scripts/mark_paper.py` 增删并自动更新全仓相对链接）

## 仓库维护

提交前运行本地结构检查，验证 Markdown 本地链接、论文目录 README 和大文件：

```bash
python3 scripts/check_repository.py
```

批量同步已精读后缀 `✅`，或为指定论文增删 `(<机构>)`、`✅` / `⭐`（自动 `git mv` 并同步相对链接）：

```bash
python3 scripts/mark_paper.py "<课题>/<论文目录>" --org "字节Seed" --star
python3 scripts/mark_paper.py --sync-read
```

验证单篇论文的 BibTeX 元数据：

```bash
scripts/verify_bibtex.sh "Agent/Memory/[ICLR 2026] MemGen (NUS) ✅"
```

不传目录时会检查仓库内所有包含 `README.md` 的目录。可通过
`REQUEST_DELAY=2` 调整 Semantic Scholar API 请求间隔。

---

## 相关资源

- 📖 [葵花宝典](https://github.com/EasonAI-5589/openclaw-baodian) - OpenClaw 配置文档

---

## 📋 待读清单

### Video Generation / World Model 基座

| 论文 | arXiv | 日期 | 关键词 | 课题 |
|------|-------|------|--------|------|
| **Wan** | [2503.20314](https://arxiv.org/abs/2503.20314) | 2025-03 | 阿里通义，1.3B/14B DiT 视频基座，开源 SOTA | Foundation-Models/Video-Generation |
| **VACE** | [2503.07598](https://arxiv.org/abs/2503.07598) | 2025-03 | All-in-One 视频创作与编辑，Video Condition Unit | Foundation-Models/Video-Generation |
| **Wan-S2V** | [2508.18621](https://arxiv.org/abs/2508.18621) | 2025-08 | 音频驱动电影级视频生成 (Wan2.2) | Foundation-Models/Video-Generation |
| **Open-Sora** | [2412.20404](https://arxiv.org/abs/2412.20404) | 2024-12 | HPC-AI Tech，STDiT 架构，15s/720p 开源 | Foundation-Models/Video-Generation |
| **Open-Sora 2.0** | [2503.09642](https://arxiv.org/abs/2503.09642) | 2025-03 | $200k 训练成本，对标 HunyuanVideo / Runway Gen-3 | Foundation-Models/Video-Generation |
| **Open-Sora Plan** | [2412.00131](https://arxiv.org/abs/2412.00131) | 2024-11 | 北大，Wavelet-Flow VAE + Skiparse Denoiser | Foundation-Models/Video-Generation |
| **LDA-1B** | [2602.12215](https://arxiv.org/abs/2602.12215) | 2026-02 | 北大 EPIC，DINO latent space 建模 dynamics+action，3万小时异构数据，跨本体 scale up | Embodied-AI/VLA-WM |
| **Interactive World Sim** | [2603.08546](https://arxiv.org/abs/2603.08546) | 2026-03 | Columbia+TRI，action-conditioned video WM，10min@15FPS 单卡4090，policy训练+评估 | Embodied-AI/VLA-WM |
| **ConRFT** | [2502.05450](https://arxiv.org/abs/2502.05450) | 2025-02 | VLA 一致性策略强化微调，8个真实任务 96.3% SR，比 SFT +144% | Embodied-AI/VLA-WM |
| **OpenVLA-OFT** | [2502.19645](https://arxiv.org/abs/2502.19645) | 2025-02 | VLA 微调最佳实践（并行解码+action chunking+L1），LIBERO 76.5%→97.1%，26x 加速 | Embodied-AI/VLA-WM |

### VLA 新方向

| 论文 | arXiv | 日期 | 关键词 | 课题 |
|------|-------|------|--------|------|
| **BagelVLA** | [2602.09849](https://arxiv.org/abs/2602.09849) | 2026-02 | Interleaved VL-Action Generation，Residual Flow Guidance，长程操作 | Embodied-AI/VLA-WM |
| **DreamZero** | [2602.15922](https://arxiv.org/abs/2602.15922) | 2026-02 | NVIDIA，14B World Action Model，Video Diffusion → Policy，零样本泛化 39.5%，7Hz 实时 | Embodied-AI/VLA-WM |
| **GigaBrain-0.5M\*** | 待确认 | 2026-02 | RAMP（World Model-conditioned RL），Laundry/Box/Espresso +30%，自进化闭环 | Embodied-AI/VLA-WM |

---

*更新: 2026-12-11 | 篇数以各课题目录和 [zotero/INDEX.md](./zotero/INDEX.md) 为准*
