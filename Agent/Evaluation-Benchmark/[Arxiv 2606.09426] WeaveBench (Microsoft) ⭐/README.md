# WeaveBench: A Long-Horizon, Real-World Benchmark for Computer-Use Agents with Hybrid Interfaces

- **论文**: WeaveBench: A Long-Horizon, Real-World Benchmark for Computer-Use Agents with Hybrid Interfaces
- **作者**: Wanli Li, Bowen Zhou, Yunyao Yu, Zhou Xu, Yifan Yang 等（含 Dongsheng Li, Caihua Shan）
- **机构**: Microsoft
- **发表**: arXiv 预印本（2026-06-08，Microsoft Research）
- **arXiv / DOI**: [arXiv:2606.09426](https://arxiv.org/abs/2606.09426)
- **代码**: 暂未在 arXiv 摘要披露代码链接（Microsoft Research）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.09426`，见 [zotero/README.md](../../../zotero/README.md)）

微软研究院发布的专注「跨接口长程编排」的真实办公基准 `WeaveBench`（`2026-06`）：覆盖 8 个真实工作域共 **114 道长程任务**，每道题都要求在真实 Ubuntu 桌面（CLI Agent 运行时 + 轻量桌面控制插件）**同一条轨迹内交织视觉 GUI、CLI 命令行、代码编辑与浏览器操作**。配套提出的**轨迹感知裁判（trajectory-aware judge）**同时核查最终产物、文件、截图、日志与动作迹，专门揪出伪造视觉证据或硬编码指标的走捷径作弊。即便最强模型×运行时组合，总通过率也仅 **`41.2%`**，远未饱和且揭示仅看终局结果的判分会严重高估 Agent 能力。

**与主题的关系**: 与 [CUA-Universe](../../Tool-Use/%5BArxiv%202609.05374%5D%20CUA-Universe%20%28%E4%B8%8A%E4%BA%A4%29%20%E2%AD%90/)、[HybridSpec-CUA](../../Tool-Use/%5BArxiv%202612.00870%5D%20HybridSpec-CUA%20%28%E4%B8%8A%E4%BA%A4%29/) 构成混合接口 CUA 的标准评测靶场，也是 [Harbor-Index](../%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/) 与 [LHTB-2.0](../%5BArxiv%202610.14146%5D%20LHTB-2.0%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) 在桌面混合界面下的重要延展。

## 对我们的用处

- **同一轨混调 GUI+CLI+Code 与轨迹防伪造裁判**：做桌面复杂任务评测和防奖励黑客时的标准标尺。

## BibTeX

```bibtex
@article{li2026weavebench,
  title={WeaveBench: A Long-Horizon, Real-World Benchmark for Computer-Use Agents with Hybrid Interfaces},
  author={Li, Wanli and Zhou, Bowen and Yu, Yunyao and others},
  journal={arXiv preprint arXiv:2606.09426},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
