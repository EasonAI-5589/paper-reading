# 本仓库和 Zotero 的关系

2026-11-29 起，**Zotero 是读论文的唯一入口**：条目、PDF、高亮批注、阅读笔记都在 Zotero 里看、在 Zotero 里写。agent 通过 Zotero 的本地 API 维护它（加条目、放 collection、打标签、写笔记、导出）。本仓库是 Zotero 的镜像和长篇批读笔记的存放处。

| 放什么 | 在哪 | 谁说了算 |
|---|---|---|
| 论文条目、元数据、collection、标签 | Zotero 个人库（账号同步，两台 Mac 一致） | Zotero |
| PDF | Dropbox `Zotero-PDF/<主题>/`，在 Zotero 里是链接附件 | Dropbox 里的文件 |
| 高亮、批注、短笔记 | Zotero | Zotero |
| 逐节批读（原文 + 批注 + 图） | 本仓库 `<主题>/<论文>/` | 本仓库；Zotero 里那条笔记带链接 |
| Zotero 笔记和批注的 Markdown 镜像 | 本仓库 `zotero-export/` | 由 Zotero 导出生成，不要手改 |

## 目录

| 路径 | 内容 |
|---|---|
| `zotero/README.md` | 本文件 |
| `zotero/PLUGINS.md` | 插件清单（从旧仓库 Zotero-for-EasonAI 并入） |
| `zotero/INDEX.md` | 仓库论文目录 ↔ Zotero 条目 key 对照表，迁移时生成 |
| `zotero-export/` | `zot.py export` 生成的镜像，按 collection 分目录 |

## 待办：Agent 与 Robotic 重整后 Zotero 还没跟上（2026-12-02 / 12-05）

仓库在 2026-12-02 将 Agent 论文迁入 `Agent/`，并于 2026-12-03 – 12-05 进一步重整为 `Agent/`（8 个子目录：`Foundation-Models`［含 `LLM/` 与 `Video-Generation/`］、`RSI`、`Harness`、`Memory`［合并原 `Parametric-Memory`/`Latent-Memory`］、`Tool-Use`、`Evaluation-Benchmark`、`Domain-Agent`［合并原 `Research-Agent`/`Bio-Agent`/`Finance-Agent`］、`Economic-World-Model`）与 `Robotic/`（`VLA-WM`、`VLA-RTC`）两大长期主线（对照表见 [Agent/README.md](../Agent/README.md) 与 [Robotic/README.md](../Robotic/README.md)）。当时 Zotero 桌面端未启动，待恢复后按顺序一次对齐，做完删掉这一节和 AGENTS.md 里指向它的那一行：

1. **改笔记里的链接。** 涉及原 `Agent-Memory`、`Parametric Memory`、`Latent Memory`、`AI Finance`（Eliza / Web3Agent）、`VLA-WM`、`VLA-RTC` 的 `from-repo` 笔记中的 `github.com/EasonAI-5589/paper-reading/tree/main/<旧路径>` 链接按迁移记录更新到最新路径（2026-12-03 起全仓已完成精读的 90 个目录末尾已统一加上 ` ✅` 后缀，更新链接时一并对齐；改前先备份原文；`zot.py` 需先补改笔记子命令，走 `update-skill` 提 PR）。
2. **调 collection。** 现在的 collection 还是 `Agent-Memory`、`Parametric Memory`、`Latent Memory`、`AI Finance`、`VLA-WM`、`VLA-RTC`。目标：建顶层 `Agent`（下设 `Foundation-Models`［含 `LLM` / `Video-Generation`］、`RSI`、`Harness`、`Memory`、`Tool-Use`、`Evaluation-Benchmark`、`Domain-Agent`、`Economic-World-Model`）与顶层 `Robotic`（下设 `VLA-WM`、`VLA-RTC`、`Embodied-Agent`），与仓库目录一一对应。动之前问 Eason 一句，这会改他在 Zotero 里看到的结构。
3. **补录。** `Agent/Harness/` 下 **5 篇**（Context-Folding `2510.11967`、PhoneHarness `2606.14832`、RADAR `2609.32528`［已通读］、Letting Models Manage Their Own Context `arXiv 2611.34147`［已通读］、Freehand `2612.02442`；注 `Demystifying-Autoresearch-Harness` `2611.28244` 同时在列）、`Agent/Foundation-Models/LLM/` 下 **22 篇**（Seed2.0 `2607.00248`、Seed1.8 `2603.20633`、DeepSeek-V4.1-Flash `2609.19969`、DeepSeek-V4 `2606.19348`、DeepSeek-V3.2 `2512.02556`、Kimi K3 `2607.24653`、Kimi K2.5 `2602.02276`、Hunyuan-A13B `2609.27284`、GLM-5 `2602.15763`、MiniMax-M2 `2605.26494`、Qwen3.8-Omni `2609.25611`、Gemma 4 `2607.02770`、Qwen3.8-Next-Arch `2608.30320`、mHC `2512.24880`、Engram `2601.07372`、DSpark `2607.05147`、AttnRes `2603.15031`、KDA+ `2611.34051`、ID Balancing `2609.39137`、FlashQLA `2611.32039`、T⁵ `2609.32791`、HiLS-Attention `2607.02980`）、`Agent/Foundation-Models/Video-Generation/` 下 **14 篇**（Seedance 2.0 `2604.14148`、Seedance 1.5 pro `2512.13507`、Cosmos 3 `2606.02800`、Cosmos Interactive Sim `2611.06627`、Lyra 2.0 `2604.13036`、Causal-rCM `2606.25473`、Qwen-RobotWorld `2606.17030`、Wan-Streamer `2606.25041`/`2607.04443`、Wan-Move `2512.08765`、Wan-Weaver `2603.25706`、VideoWorld 2 `2602.10102`、Kling-Omni `2512.16776`/`2611.04916`、Vidu S3 `2612.05429`、LTX-2 `2601.03233`）、`Agent/Tool-Use/` 下 **8 篇**（GUI vs. CLI `2606.24551`、Unbrowse-Shadow-APIs `2604.00694`、CUAWright `2610.04116`、CUA-Universe `2609.05374`、Qwen-CUA `2608.02352`、CommitJIT `2611.39728`、HybridSpec-CUA `2612.00870`、CUAnything `2612.02927`）、`Agent/Memory/` 新增 **2 篇**（Hy-Memory-30B-A3B `2610.22196`、Cortex `2610.20399`）、`Agent/Domain-Agent/` 下的 InsightPro（arXiv 2611.40962，已通读）、Biomni（Science 2026，`10.1126/science.adz4351`，已通读）与 Terminal-Bench-Science 0.1（`10.5281/zenodo.22110254`）、`Agent/Evaluation-Benchmark/` 下的 **46 篇**（NL2Repo-Bench `2512.12730`［ICML 2026，已通读］、NatureBench `2606.24530`［已通读］、Terminal-Bench `2601.11868`［ICLR 2026，已通读］、[Terminal-Bench 3.0](https://www.tbench.ai/news/terminal-bench-3-0)［Harbor TR `v3.0.0`］、[Terminal-Bench 4.0 / 4.1](https://www.tbench.ai/news/terminal-bench-4-1)［Harbor TR `v4.0`–`v4.1`］、[Terminal-Bench Challenges](https://www.tbench.ai/news/terminal-bench-challenges)［Harbor TR］、EcoGym `2602.09514`［NeurIPS 2026，已通读］、[AgenticRL-Bench](https://agenticrl-bench.env-lab.ai/blog/agentic-rl-bench)［Eigent AI Tech Report 2026-11-04，已通读］、FinEvo-Bench `2608.06144`［已通读］、Harbor-Index `2609.04298`［NeurIPS 2026，已通读］、Leaderboard-Harness-Audit `2612.00693`［已通读］、SkillsBench-Audit `2611.33943`［已通读］、Skill-Uptake-Audit `2612.01715`［已通读］、CL-bench `2602.03587`［内附 CL-bench Life `2604.27043`］、EdgeBench `2607.05155`、HarnessOpt-Bench `2608.06301`、HarnessDev `2609.01437`、LHTB-2.0 `2610.14146`、SkillsBench `2602.12670`［NeurIPS 2026］、DeepPlanning `2601.18137`、DeepSearchQA `2601.20975`、AgentIF `2505.16944`［NeurIPS 2025，内附 AgentIF-OneDay `2601.20613`］、OdysseyBench `2508.09124`、TheAgentCompany `2412.14161`［NeurIPS 2025］、SWE-Lancer `2502.12115`［ICML 2025］、GDPval `2510.04374`［ICLR 2026，内附 GDPevo `2608.03764`］、FrontierFinance `2608.11683`、ATLAS-Finance `2611.22085`、BigFinanceBench `2606.03829`、Terminal-Hardness-Audit `2609.26826`、Benchmarks-as-Software `2611.08417`、Hack-Verifiable-Terminal-Bench `2608.22103`、tau2-Evaluator-Disagreement `2611.14581`、AgenTracer `2509.03312`［ICLR 2026］、[AgenTracer-v2](https://openreview.net/forum?id=HyejvL5c6c)［NeurIPS 2026 Poster，目前仅 OpenReview 元数据待 PDF］、Aegis `2509.14295`［ICLR 2026］、AgentAuditor `2506.00641`［NeurIPS 2025］、Who&When `2505.00212`［ICML 2025］、Who&When Pro `2607.09996`［NeurIPS 2026］、ReplayRCA `2610.41025`、Co-Design-Bench `2610.35138`、WildTrace `2607.09328`、E-Commerce-Bench `2608.30730`、WebArena-Pro `2611.17955`、WeaveBench `2606.09426`、GUI-Harness-Tax `2611.36377`），以及 `Agent/RSI/` 下 **46 篇**重点卡片（JIT-Agent `2608.25593`［已通读］、FunSearch `10.1038/s41586-023-06924-6`、AlphaEvolve `2506.13131`［已通读］、Google-ERA `10.1038/s41586-026-10658-6 / 2509.06503`［已通读］、ShinkaEvolve `2509.19349`［已通读］、ArchAgent v2 `2608.09874`［已通读］、TTT-Discover `2601.16175`［已通读］、DGM `2505.22954`、GEPA `2507.19457`、ReasoningBank `2509.25140`、AutoHarness `2603.03329`［已通读］、Hyperagents `2603.19461`、Meta-Harness `2603.28052`、AHE `2604.25850`、Self-Harness `2606.09498`、HarnessX `2606.14249`、TTHE `2607.08124`、Rethinking Harness Evolution `2607.12227`、RHI `2607.15524`、Environment-Evolution `2609.04128`、Terminal-Universe `2609.04148`、RRSI `2609.24972`［已通读］、VHD-Play `2609.27321`、Recursive-Self-Rewrite `2610.02826`、MASS `2610.12176`、HSAD `2610.13000`［已通读］、Harness² `2610.14224`［已通读］、Harmony Harness `2610.15150`、MetaExp `2610.21492`、Terminal-RSI `2610.22192`［已通读］、More-Memory-Worse-Agents `2610.27406`、RiseHarness `2610.27435`、SIM `2611.18856`［已通读］、GUARD `2611.23476`、BaseRSI `2611.24578`［已通读］、Demystifying Autoresearch Harness `2611.28244`、HyperHarness `2611.29062`、Which Failure Does an Intervention Repair? `2611.29290`、AGL-SKILL `2611.31794`、Failure Broadens, Success Sharpens `2611.33612`、TransHarness `2611.33757`、When Skills Fail to Compose `2611.34398`、Self-Regression-Test `2611.36802`、MASH `2611.38998`、Where Self-Evolving Memory Loses Gains `2611.39847`、SKILLTIDE `2612.04441`），以及 `Robotic/Embodied-Agent/` 下 **34 篇**（2026-12-06 新建，均为基础收录：Gemini Robotics 1.5 `2510.03342`、Robix `2509.01106`、Hy-Embodied-VLM-1.0 `2607.12894`、RynnBrain 1.1 `2607.17977`、OmniBrain-0 `2610.36013`、ME-VLM `2609.24526`、ME-Brain-1.0 `2609.24271`、Embodied-R1.5 `2606.11324`、Embo-Harness `2611.31201`、Show-Harness `2609.10522`、HexaShell `2610.23479`、PyRUA-Lean `2610.01939`、SOLVE `2611.34750`、Auriga `2611.01112`、uni-robot-agent `2611.01560`、Envisioning Agentic Robotics `2611.18359`、CUA Are Embodied Generalists `2611.09847`、PyRUA-Dex `2611.33144`、ENPIRE `2606.19980`、RAX `2610.22496`、PyRUA-REAL `2611.06768`、RSIJudge `2611.08318`、SHAPER `2608.11350`、ART `2608.14047`、VLAs-as-Tools `2605.13119`、PyRUA-DataFarm `2611.05320`、RoboDojo `2607.04434`、Astra-on-RoboDojo `2609.24170`、Has GPT-6-Astra Achieved Embodied Intelligence? `2610.22471`、Embodied Agent Arena `2610.00854`、EmbodiedCLBench `2610.13021`、EmbodiedMemory-Bench `2609.28236`、Towards Agentic Robots `2610.20442`、MMEA/PAPAV `2610.30108`；同日补收 `Robotic/Embodied-Agent/` **21 篇**（RynnBrain `2602.14979`、PhysBrain 1.5 `2609.14973`、ACE-Brain-0.5 `2607.04426`、OpenRUA `2610.02459`、JustRUA `2611.16009`、KnowinAgent-for-RoboDojo `2612.01893`、ManipISA `2612.05002`、Fast-RUA `2612.06021`、EMHO `2610.08432`、Grounded RSI `2611.39595`、CoachSI `2611.25529`、SEEK `2611.33915`、EmbodiedEvo `2610.18867`、RoboRSI `2610.12424`、ReflexMem `2611.38435`、SkillWeaver `2609.36171`、WorldLines `2606.18847`、Galbot Astra 评测 `2609.38537`、具身进展元分析 `2611.37509`、Video Generation Meets Agent Harness `2610.40191`、EVA `2611.39809`）与 `Robotic/VLA-WM/` **3 篇**（Xiaomi-Robotics-1 `2607.15330`、Meituan-Robotics-0 `2611.08577`、Gemini Veo 策略评测 `2512.10675`））收录时 Zotero 未开，还没有条目：`add-arxiv` / `add-doi` / 网页技术报告条目、打对应阅读状态标签（已通读标 `read`，其余 `to-read`）、`add-note`，再把它们加进 [INDEX.md](INDEX.md)。
4. **重新导出。** `zot.py export --collection Agent --out zotero-export`，删掉 `zotero-export/` 下旧的 `Agent-Memory`、`Parametric-Memory`、`Latent-Memory`、`AI-Finance` 四个目录（原 `AI Finance/` 专题目录已于 2026-12-03 从仓库移除，其中 `Eliza` 与 `Web3Agent` 属 `Agent/Finance-Agent/`），把 `scripts/check_repository.py` 里 `PUBLIC_EXPORT_COLLECTIONS` 的这四项换成 `Agent`，更新 [INDEX.md](INDEX.md) 的「Zotero collection」一列和下面「库的组织」里的 collection 名单。

在这之前，新读的 Agent 论文在 Zotero 里先放进现有的 `Agent-Memory` 等 collection。

## 库的组织

- 一个个人库，顶层按研究主题建 collection：`MLLM-Token-Compression`、`VLA-WM`、`VLA-RTC`、`Agent-Memory`、`Latent Memory`、`Parametric Memory`、`RLHF`、`Video-Chaptering`、`AI Finance`、`Medical AI`。投稿用的 collection 另放，不公开，不导出到本仓库。
- 阅读状态标签只用三个：`to-read`、`reading`、`read`。从本仓库迁过去的都标了 `read` 和 `paper-reading`；元数据不全的（作者匿名、只有前几位作者）另标 `metadata-incomplete`，引用前先补全。
- 从仓库 README 生成的那条 Zotero 笔记带标签 `from-repo`。

## 每台机器要设一次

1. Zotero → Settings → Sync：登录 Zotero 账号，**取消勾选「Sync attachment files in My Library」**（PDF 走 Dropbox）。
2. Settings → Advanced → Files and Folders → **Linked Attachment Base Directory** 设成 `~/Library/CloudStorage/Dropbox/Zotero-PDF`。两台机器的家目录不同，链接附件靠这个相对路径才能在两边都打开。
3. 装 ZotMoov（见 `PLUGINS.md`），目录设成同一个 `Zotero-PDF`，模式 move。
4. 让 agent 运行一次 `zot.py auth`，在 Zotero 弹出的授权窗口点 **Always Allow**。窗口常被别的窗口挡住，没看到就把 Zotero 切到前面。

`zotero.sqlite` 不能放进 Dropbox，否则会损坏，条目同步只走 Zotero 账号。

## agent 怎么维护

用 skill `paper-reading` 里的 `scripts/zot.py`（只用 Python 标准库，Zotero 需开着）：

```sh
Z=~/.agents/skills/paper-reading/scripts/zot.py
python3 $Z status                                   # 连通性、条目数
python3 $Z find --arxiv 2412.04467                  # 先查重再加
python3 $Z add-arxiv 2412.04467 --collection VLA-WM --tag to-read
python3 $Z add-doi 10.1145/3777446 --collection "AI Finance"
python3 $Z attach-pdf <KEY> paper.pdf --dest-dir ~/Library/CloudStorage/Dropbox/Zotero-PDF/VLA-WM
python3 $Z add-note <KEY> --file notes.md
python3 $Z tag <KEY> --add read --remove reading
python3 $Z export --collection VLA-WM --out zotero-export   # 刷新镜像后提交；必须带 --collection，整库导出会带出不公开的 collection
```
