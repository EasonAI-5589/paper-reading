# paper-reading · agent 须知

Eason 的论文阅读仓库（公开）。要读的论文都放进这里：在 Zotero 里读，逐节批读和课题索引写在本仓库，读出来的经验回流到技能库 `EasonAI-5589/agent-skills`。

**技能都在 agent-skills，本仓库不放技能副本。** 这里只写本仓库特有的约定。

## 用哪个技能

| 事情 | 技能 |
|---|---|
| 收录、读、批读、维护索引、操作 Zotero | `paper-reading`（Zotero 用它的 `scripts/zot.py`） |
| BibTeX、发表去向核实 | `paper-citation-bibtex` |
| 好图入参考图库、自己画图 | `figure-skills` |
| 把记下的经验写进技能并开 PR | `update-skill` |

## 命令

```sh
python3 scripts/check_repository.py            # 提交前必跑：本地链接、论文目录 README、大文件、导出范围
python3 scripts/mark_paper.py "<课题>/<论文目录>" --read   # 增删目录末尾 ✅/⭐ 并标 Oral/Spotlight/TR（--star / --tier Oral|Spotlight|TR / --sync-read）
python3 scripts/repo_status.py                 # Eason 问「仓库现在怎么样 / 写得怎么样」时跑，照输出讲，不凭印象答
scripts/verify_bibtex.sh "<课题>/<论文目录>"     # 核对单篇 BibTeX
python3 scripts/radar_arxiv.py --org google --days 30 --unread-only   # 按 WATCHLIST L1+L2 署名树扫 arXiv 新文并对账（自动标 Oral/Spotlight/TR/Code）
python3 ~/.agents/skills/paper-reading/scripts/zot.py status   # Zotero 是否连得上
```

## 新论文进来

1. **先查重再建条目**：`zot.py find`，没有再 `add-arxiv` / `add-doi`，放进课题 collection，标 `to-read` 或 `reading`。PDF 用 `attach-pdf` 放到 Zotero 的链接附件目录，不进仓库。各机器的 Zotero 设置见 [zotero/README.md](zotero/README.md)。
2. **按 Eason 说的深度读**。没说深度时：写一张收录卡片，再按 `paper-reading` 的「Ordinary reading」在聊天里讲解。
   - 「收录」「先放着」：只写卡片（`<课题>/<论文目录>/README.md`），标明仅基础收录。
   - 「批读」「继续读」：写 `<课题>/[会议 年份] 短名/`，含 `README.md`、`sections/`、`images/`，格式按 [docs/batch-reading-format.md](docs/batch-reading-format.md)（原文完整保留，批注插在段落之间）。
   - 卡片都带一节「对我们的用处」，1–3 行：哪个模块或做法，对哪个方向的哪件事有用；看不出就写「暂无」。本仓库公开，投稿中的匿名项目只写方向，不写项目名。
3. **目录命名**：已确认发表用 `[CVPR 2025] 短名`，预印本用 `[Arxiv 2507.20198] 短名`；顶会 **Oral / Spotlight** 直接标在方括号内末尾（如 `[ICLR 2026 Oral] MemAgent (字节Seed-清华) ⭐`、`[NeurIPS 2025 Spotlight] G-Memory (NUS-同济-NTU) ✅`），技术报告（Technical Report / Model Card）加 `TR`（如 `[Arxiv 2607.00248 TR] Seed2.0 (字节Seed) ⭐`、`[EigentAI 2026 TR] AgenticRL-Bench ✅`）。状态与重要度后缀放在目录末尾（纯单码点 `✅` `U+2705` / `⭐` `U+2B50`，禁用变体选择符 `U+FE0F`）：凡完成精读（包括 `sections/` 逐节批读，或新版全文大纲 + 原文图表/红框精讲）的目录末尾加 ` ✅`，仅基础收录卡片不加 `✅`；Eason 确认的重要论文加 ` ⭐`（同时具备时固定为 ` ✅⭐`）。统一用 `scripts/mark_paper.py`（`--read` / `--star` / `--org` / `--tier Oral|Spotlight|TR`）增删并自动修全仓链接，不要手动 `mv`。课题目录不够用时先问 Eason 再新建。
4. **三大主线布局（Foundation-Models + Agent + Embodied-AI）**：底层基模、算子/压缩基础设施与纯底座能力评测放在顶层 `Foundation-Models/<子方向>/`（5 个子方向：`LLM/`、`Video-Generation/`、`World-Model/`、`Infra/`、`Evaluation/`，按 [Foundation-Models/README.md](Foundation-Models/README.md) 判断）；数字环境 Agent 系统与方法论文进 `Agent/<子方向>/`（8 个子方向：`Skills`、`Harness-RSI`、`Memory`、`Multi-Agent`、`Tool-Use`、`Evaluation-Benchmark`、`Domain-Agent`、`Economic-World-Model`，按 [Agent/README.md](Agent/README.md) 判断）；物理世界具身智能与动作世界模型进 `Embodied-AI/<子方向>/`（`VLA-WM`、`VLA-RTC`、`Embodied-Agent`，见 [Embodied-AI/README.md](Embodied-AI/README.md)）。现有子方向都不合适时先问 Eason 再新建。
5. **原文和图**来自 MinerU 解析（`full.md`、`images/`、`content_list.json`）。本机没有 `MINERU_TOKEN` 时停下告诉 Eason，不自己找替代来源冒充原文。

## 读图

- 讲架构图、方法图、实验图时，在原图**副本**上打编号红框再逐框讲（做法见 `paper-reading` 的「Visual figures & red-box walkthrough」）。标注图存成 `images/annotated/<原文件名>-boxes.png`，在对应 section 的原图下面引用。不覆盖原图。
- 读到画得好的图，往 [FIGURES.md](FIGURES.md) 记一行。是否进 `figure-skills` 的参考图库由 Eason 看图后定，按该技能 `references/user-preferences.md` 的流程入库，不自己直接加。

## 读完一篇之后

1. 若已完成精读（`sections/` 逐节批读，或全文结构化大纲 + 原文图表/红框精讲），先跑 `python3 scripts/mark_paper.py "<课题>/<论文目录>" --read`（或 `python3 scripts/mark_paper.py --sync-read`）给目录末尾加上 ` ✅` 并同步全仓链接。
2. 更新课题 `README.md` 和根 `README.md` 的表格，篇数和实际目录一致。
3. Zotero：标签改成 `read`，把仓库 README 用 `add-note` 写成一条笔记（带 `from-repo` 标签）。
4. 刷新镜像：`zot.py export --collection "<课题>" --out zotero-export`。**必须带 `--collection`**，见禁区第 1 条。
5. 往 [LESSONS.md](LESSONS.md) 记 0–3 条这篇论文教会我们的做法（读法、写法、画图、表格），没有就不记。
6. 跑 `python3 scripts/check_repository.py`，报的错误修完（警告里新增的也看一眼）。
7. **提交并直接推到 `main`**（Eason 2026-11-30 定的长期授权，不用再问）。提交信息：`feat: [短名] 批读完成` 或 `docs: [短名] 收录`。只提交这篇论文和它带来的索引改动。

## 课题会话

同一课题的论文在同一个会话里接着读。读完单篇照上面提交推送，但不做收尾复检、不提归档；Eason 说「这个课题啃透了」再收尾。

## 经验回流

- `LESSONS.md` 是账本，不是技能。平时细碎经验先记账，不打断阅读。
- **主动提待审 PR（2026-12-03 Eason 定）**：聊天或读论文时发现对 `paper-reading` 等相关技能有明确、可复用的优化点，可以直接主动推荐并调 `update-skill` 提待审 PR（不合并），把 PR 链接放进回复交由 Eason 审计，不必等攒满 5 条或反复确认。
- Eason 说「沉淀一下」，或某个目标技能下攒到 5 条未回流的，也调 `update-skill` 开待审 PR（不合并），然后把这些条目的状态改成 PR 链接。
- 只回流做法。论文的结论、数字、领域知识留在批读笔记里，不写进技能。

## 禁区

1. **投稿相关的 collection 不导出、不提交。** 这是公开仓库：`zot.py export` 不带 `--collection` 会把整个库导出来，包括匿名投稿用的资料。`zotero-export/` 下只允许检查脚本里列出的课题目录。
2. PDF、`result.zip`、`layout.json`、MinerU token 不进仓库。
3. `zotero-export/` 是生成物，不手改；要改内容去改 Zotero 里的笔记再导出。
4. 不删、不挪已有的论文目录（Zotero 笔记和 [zotero/INDEX.md](zotero/INDEX.md) 里有指向它们的链接）；确实要动先问 Eason。
   - 2026-12-02 / 12-03 仓库已重整为 `Agent/` 与 `Robotic/`（2026-12-10 已理顺为 `Foundation-Models/` + `Agent/` + `Embodied-AI/` 三大主线），Zotero 那边还没跟上。Zotero 连得上时，先做完 [zotero/README.md](zotero/README.md) 的「待办」，再读新论文；做完后删掉这一行。
5. 不重写 git 历史。

## 完成标准

检查脚本 0 个错误；索引篇数对得上；Zotero 条目读回了标签和笔记；`git status` 干净且已推送；回复里给出 GitHub 上该论文目录的链接。
