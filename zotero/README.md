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

## 待办：Agent 目录迁移后 Zotero 还没跟上（2026-12-02）

仓库里 Agent 相关的论文目录在 2026-12-02 迁到了 `Agent/` 下（对照表见 [Agent/README.md](../Agent/README.md) 的「迁移记录」）。当时 Zotero 的本地接口连不上（进程在，但连接一建立就被重置，也没有窗口），Eason 定了先只改仓库。Zotero 恢复后按顺序做，做完删掉这一节和 AGENTS.md 里指向它的那一行：

1. **改笔记里的链接。** 23 条带 `from-repo` 标签的笔记里有 181 处 `github.com/EasonAI-5589/paper-reading/tree/main/<旧路径>` 链接，现在点开是 404：`Agent-Memory` 12 条 104 处、`Parametric Memory` 8 条 49 处、`Latent Memory` 1 条 9 处、`AI Finance` 里 Eliza 和 Web3Agent 2 条 19 处。按迁移记录把旧路径前缀换成新的。改之前先把这些笔记的原文备份到本地。`zot.py` 现在只有 `add-note`，没有改笔记的命令，要先给它加一个（走 `update-skill` 给 agent-skills 提 PR）。
2. **调 collection。** 现在的 collection 还是 `Agent-Memory`、`Parametric Memory`、`Latent Memory`、`AI Finance`。目标：建顶层 `Agent`，下面放 `Memory`、`Parametric-Memory`、`Latent-Memory`、`Harness`、`Skill-Evolution`、`Research-Agent`、`Evaluation-Benchmark`、`Finance-Agent`，和仓库目录一一对应。动之前问 Eason 一句，这会改他在 Zotero 里看到的结构。
3. **补录。** `Agent/Harness/` 下 **2 篇**（Letting Models Manage Their Own Context `arXiv 2611.34147`［已通读］、RADAR `2609.32528`［已通读］）、`Agent/Research-Agent/` 下的 InsightPro（arXiv 2611.40962，已通读）、`Agent/Evaluation-Benchmark/` 下的 **8 篇**（[AgenticRL-Bench](https://agenticrl-bench.env-lab.ai/blog/agentic-rl-bench)［Eigent AI Tech Report 2026-11-04，已通读］、FinEvo-Bench `2608.06144`［已通读］、Harbor-Index `2609.04298`［NeurIPS 2026，已通读］、Skill-Uptake-Audit `2612.01715`［已通读］、ATLAS-Finance `2611.22085`、BigFinanceBench `2606.03829`、AgenTracer `2509.03312`［ICLR 2026］、ReplayRCA `2610.41025`），以及 `Agent/Skill-Evolution/` 下 **31 篇**重点卡片（JIT-Agent `2608.25593`［已通读］、FunSearch `10.1038/s41586-023-06924-6`、AlphaEvolve `2506.13131`［已通读］、ShinkaEvolve `2509.19349`、DGM `2505.22954`、GEPA `2507.19457`、ReasoningBank `2509.25140`、AutoHarness `2603.03329`［已通读］、Hyperagents `2603.19461`、Meta-Harness `2603.28052`、Self-Harness `2606.09498`、Rethinking Harness Evolution `2607.12227`、RHI `2607.15524`、RRSI `2609.24972`［已通读］、MASS `2610.12176`、HSAD `2610.13000`［已通读］、Harness² `2610.14224`［已通读］、Harmony Harness `2610.15150`、SIM `2611.18856`［已通读］、GUARD `2611.23476`、BaseRSI `2611.24578`［已通读］、Demystifying Autoresearch Harness `2611.28244`、HyperHarness `2611.29062`、Which Failure Does an Intervention Repair? `2611.29290`、AGL-SKILL `2611.31794`、Failure Broadens, Success Sharpens `2611.33612`、TransHarness `2611.33757`、When Skills Fail to Compose `2611.34398`、Self-Regression-Test `2611.36802`、MASH `2611.38998`、Where Self-Evolving Memory Loses Gains `2611.39847`）收录时 Zotero 未开，还没有条目：`add-arxiv` / `add-doi` / 网页技术报告条目、打对应阅读状态标签（已通读标 `read`，其余 `to-read`）、`add-note`，再把它们加进 [INDEX.md](INDEX.md)。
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
