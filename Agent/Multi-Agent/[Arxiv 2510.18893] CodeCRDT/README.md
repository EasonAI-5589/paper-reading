# CodeCRDT: Observation-Driven Coordination for Multi-Agent LLM Code Generation

- **论文**: CodeCRDT: Observation-Driven Coordination for Multi-Agent LLM Code Generation
- **作者**: Sergey Pugachev
- **机构**: Independent
- **发表**: arXiv 预印本（2025-10-18，11 页 3 图）
- **arXiv / DOI**: [arXiv:2510.18893](https://arxiv.org/abs/2510.18893)
- **代码**: 暂未见官方开源代码
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2510.18893`）

针对传统显式消息传递和串行流水线导致并行编码代理难以实现加速的问题，CodeCRDT 提出一种**观测驱动协同（Observation-Driven Coordination）**机制：各智能体不靠频繁显式发消息协调，而是直接观测基于无冲突复制数据类型（CRDTs）维护的共享代码状态——借由强最终一致性（Strong Eventual Consistency, SEC）无锁并发写入、跳过他人已完工模块并吸收上下文。在基于 Claude Sonnet 4.5 的 600 次对照试验（6 任务 × 50 轮/模式）中，CRDT 实现了 `100%` 收敛与 `0%` 语法合并失败，在部分任务上最高加速 `21.1%`，但在复杂强耦合任务上却因代码生成量膨胀（`82%–189%`）与观测开销反而拖慢最高 `39.4%`（$p<0.001$），同时仍遗留 `5%–10%` 语义冲突及代码质量下降（`-7.7%`, $d=-0.71$）。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，是将 CRDT 最终一致性引入多智能体并发代码生成并定量揭示语义冲突瓶颈的实证研究。

## 对我们的用处

- 明确证明「仅靠语法级无冲突数据结构（CRDT）无法消除语义级编辑冲突（仍余 5%–10% 语义冲突且触发代码膨胀）」，为采用派前足迹分区、Worktree 隔离与契约预锁提供关键反面证据。

## BibTeX

```bibtex
@article{pugachev2025codecrdt,
  title={CodeCRDT: Observation-Driven Coordination for Multi-Agent LLM Code Generation},
  author={Pugachev, Sergey},
  journal={arXiv preprint arXiv:2510.18893},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
