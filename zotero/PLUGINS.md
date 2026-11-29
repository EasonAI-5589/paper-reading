# Zotero 插件清单

从旧仓库 `EasonAI-5589/Zotero-for-EasonAI`（2025-06 起不再更新，已归档）并入。旧仓库存的是当时的 `.xpi` 安装包，版本早已过时，这里只记插件名和官方来源，装的时候到官方 Releases 下载最新版。

Zotero 版本：10.0.9（2026-11-29，NTU Mac mini 和 MacBook Pro 都是这个版本）。安装方法：Zotero → Tools → Plugins → 齿轮 → Install Plugin From File。

| 插件 | 用途 | 官方仓库 | 许可证 | 状态 |
|---|---|---|---|---|
| ZotMoov | 新导入的 PDF 自动移到 Dropbox 的 `Zotero-PDF/` 下，转成链接附件 | [wileyyugioh/zotmoov](https://github.com/wileyyugioh/zotmoov) | GPL-3.0 | 新方案需要；1.2.34 声明支持 Zotero 7–10 |
| Better BibTeX | 稳定的引用键、导出 `.bib` | [retorquere/zotero-better-bibtex](https://github.com/retorquere/zotero-better-bibtex) | MIT | 旧仓库有 |
| Translate for Zotero | 划词与全文翻译 | [windingwind/zotero-pdf-translate](https://github.com/windingwind/zotero-pdf-translate) | AGPL-3.0 | 旧仓库有 |
| Jasminum（茉莉花） | 中文文献元数据（知网等） | [l0o0/jasminum](https://github.com/l0o0/jasminum) | AGPL-3.0 | 旧仓库有 |
| Zotero Style | 条目列表样式、阅读进度 | [MuiseDestiny/zotero-style](https://github.com/MuiseDestiny/zotero-style) | AGPL-3.0 | 旧仓库有 |
| Zotero Reference | 侧栏显示参考文献 | [MuiseDestiny/zotero-reference](https://github.com/MuiseDestiny/zotero-reference) | AGPL-3.0 | 旧仓库有；2026-03 后没再更新，装前确认兼容 Zotero 10 |

星数和最近提交日期在 2026-11-29 用 GitHub API 核对过，会变，装前再看一眼。

旧仓库里的 `Git Push Tutorial.md` 讲的是用 PAT 推送 GitHub，和 Zotero 无关，没有并入；现在推送用 `gh` 登录。
