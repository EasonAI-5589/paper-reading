# HybridSpec-CUA: Accelerating Long-Horizon Computer-Use Agents with Hybrid Interfaces via Irreversibility-Aware Speculation

- **论文**: HybridSpec-CUA: Accelerating Long-Horizon Computer-Use Agents with Hybrid Interfaces via Irreversibility-Aware Speculation
- **作者**: Le Zhou, Xichong Zhang, Zirui Tang, Linyun Liu 等（含 Xuanhe Zhou, Fan Wu）
- **机构**: 上交
- **发表**: arXiv 预印本（2026-12-01）
- **arXiv / DOI**: [arXiv:2612.00870](https://arxiv.org/abs/2612.00870)
- **代码**: 暂未在 arXiv 摘要披露代码链接（上海交通大学）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2612.00870`，见 [zotero/README.md](../../../zotero/README.md)）

解决共享真实环境下无法随便开快照回滚时如何用大小模型投机加速混合接口 CUA 的系统工作：`HybridSpec-CUA`（`2026-12`）。针对「只允许只读动作投机几乎每步都卡死」的僵局，团队提出**按“是否不可逆”而非“是否改状态”划定审查边界**——弱模型先往前连续执行 GUI 与 CLI 动作（包括可逆的状态变更），预检仅拦截带明确不可逆风险标记的调用，大模型只需定期巡检轨迹成果并在不可逆边界与最终交付时集中拍板/纠偏。相比全程跑大模型，在 `OSWorld 2.0` 削减 **`87.8%` 大模型 Token 并提速 `1.27×`**，在 `WeaveBench` 削减 **`84.7%`** 大模型 Token（分数仅微降 `1.69–2.24`）。

**与主题的关系**: 与 [CommitJIT](../%5BArxiv%202611.39728%5D%20CommitJIT/) 共同构成「写边界门控 + 不可逆投机调度」双引擎，与大厂 LLM 侧投机解码（[DSpark](../../../Foundation-Models/Infra/Serving-KV/%5BArxiv%202607.05147%5D%20DSpark%20%28DeepSeek-%E5%8C%97%E5%A4%A7%29/)）从 Token 层上升到动作轨层呼应。

## 对我们的用处

- **可逆操作小模型连跑、不可逆边界大模型审批**：极其贴合真实 Mac 上用轻量模型跑探测、碰删除/提交/付款再停下把关的实操模式（省 85%+ 旗舰 Token）。

## BibTeX

```bibtex
@article{zhou2026hybridspec,
  title={HybridSpec-CUA: Accelerating Long-Horizon Computer-Use Agents with Hybrid Interfaces via Irreversibility-Aware Speculation},
  author={Zhou, Le and Zhang, Xichong and Tang, Zirui and others},
  journal={arXiv preprint arXiv:2612.00870},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
