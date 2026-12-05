# WebArena-Pro: A Heterogeneous, Multimodal, Reproducible Benchmark for Web Agents

- **论文**: WebArena-Pro: A Heterogeneous, Multimodal, Reproducible Benchmark for Web Agents
- **作者**: Imene Kerboua, Fatemeh Pesaran Zadeh, Xing Han Lù 等（含 Gunhee Kim, Siva Reddy，共 22 位）
- **机构**: Mila
- **发表**: NeurIPS 2026 E&D Track（`arXiv:2611.17955`, `2026-11-13`）
- **arXiv / DOI**: [arXiv:2611.17955](https://arxiv.org/abs/2611.17955)
- **代码**: 项目主页：[webarena-pro.github.io](https://webarena-pro.github.io)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.17955`，见 [zotero/README.md](../../../zotero/README.md)）

Mila 等机构发表于 NeurIPS 2026 的新一代网页 Agent 统一可复现基准 `WebArena-Pro`：横跨 6 大领域 **20 个自托管异构 Web 应用共 300 道任务**，首次将网页内嵌的**音频与视频**升为一等核心观测模态并提供专门提取动作，单题隔离并发执行且全人工验证。标志性评测结果揭示领域拐点：**`Codex (GPT-6.1 Sol)` 与 `Claude Code (Opus 5.5)` 以 `62.3%` 并列第一**、`OpenCode (Kimi 3.1 Pro)` 达 `60.7%`，而传统通用 `GenericAgent`（`Gemini 3.1 Pro omni` / `Gemma4 31B`）最高仅 **`30.3%`**。

**与主题的关系**: 定量印证了 2026 年浏览器 Agent 领域的核心趋势：通用编码 Agent Harness 挂工具已甩开传统专用 WebAgent 两倍有余；可直接与 [Agent/Tool-Use](../../Tool-Use/) 中的 [Unbrowse](../../Tool-Use/%5BArxiv%202604.00694%5D%20Unbrowse-Shadow-APIs%20%28NUS%29%20%E2%AD%90/) 与 [CUAWright](../../Tool-Use/%5BArxiv%202610.04116%5D%20CUAWright%20%28Microsoft%29%20%E2%AD%90/) 对读。

## 对我们的用处

- **Coding Agent（62.3%）碾压传统 WebAgent（30.3%）的权威基准依据**，同时提醒 Web 任务评测需要把页内音视频理解纳入测试面。

## BibTeX

```bibtex
@inproceedings{kerboua2026webarenapro,
  title={WebArena-Pro: A Heterogeneous, Multimodal, Reproducible Benchmark for Web Agents},
  author={Kerboua, Imene and Zadeh, Fatemeh Pesaran and L{\`u}, Xing Han and others},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026},
  eprint={2611.17955},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
