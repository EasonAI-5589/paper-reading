# Internal APIs Are All You Need: Shadow APIs, Shared Discovery, and the Case Against Browser-First Agent Architectures

- **论文**: Internal APIs Are All You Need: Shadow APIs, Shared Discovery, and the Case Against Browser-First Agent Architectures
- **作者**: Lewis Tham, Nicholas Mac Gregor Garcia, Jungpil Hahn
- **机构**: NUS
- **发表**: arXiv 预印本（2026-04-01，NUS）
- **arXiv / DOI**: [arXiv:2604.00694](https://arxiv.org/abs/2604.00694)
- **代码**: 暂未在 arXiv 摘要披露代码仓库（NUS `Unbrowse`）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2604.00694`，见 [zotero/README.md](../../../zotero/README.md)）

NUS 团队正面论证「浏览器优先架构（Browser-First）正在过时」的系统论文：**现代网页自身已经通过第一方内部接口（Shadow APIs）驱动业务功能**，让 Agent 每次都打开浏览器、扒 DOM、逆向接口既慢又脆弱且重复劳动。作者提出 **Unbrowse** 共享接口路由图：从真实浏览流量中被动发现并索引网站第一方 API，采用**本地缓存 → 共享路由图 → 浏览器兜底**的三级执行策略（并设计基于 `x402` 协议的经济理性采用条件）。在 **94 个域名**的真实跨站对比中，热缓存平均耗时 **`950 ms`** 对比 Playwright 浏览器自动化的 **`3,404 ms`**（平均提速 `3.6×`、**中位提速 `5.4×`**，高命中接口 `<100 ms`）。

**与主题的关系**: 从学术体系与实证速度完整论证了 `opencli`（网站适配器）+ `agent-browser derive-client`（HAR 逆向转接口）路线的先进性，与 [GUI vs. CLI](../%5BArxiv%202606.24551%5D%20GUI-vs-CLI%20%28Yale%29%20%E2%AD%90/) 形成网页端与桌面端的双壁理论支撑。

## 对我们的用处

- **本地缓存 → 共享 API 路由 → 浏览器兜底（中位提速 5.4×）**：完美映射本地 `opencli` 已适配站点直调与陌生站点走 `agent-browser` / `chrome-devtools` 逆向沉淀的工作流。

## BibTeX

```bibtex
@article{tham2026unbrowse,
  title={Internal APIs Are All You Need: Shadow APIs, Shared Discovery, and the Case Against Browser-First Agent Architectures},
  author={Tham, Lewis and Garcia, Nicholas Mac Gregor and Hahn, Jungpil},
  journal={arXiv preprint arXiv:2604.00694},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
