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
