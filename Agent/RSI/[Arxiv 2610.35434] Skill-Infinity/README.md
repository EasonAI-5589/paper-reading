# Skill^∞: Recursive Self-Improvement for Agent Skill Optimization

| 元信息 | |
|---|---|
| **标题** | Skill^∞: Recursive Self-Improvement for Agent Skill Optimization |
| **作者** | Wangcheng Tao, Zhanglu Yan, Han Wu, Weng-Fai Wong |
| **机构** | National University of Singapore (NUS) |
| **发表** | arXiv 预印本（2026-10-26） |
| **arXiv** | [arXiv:2610.35434](https://arxiv.org/abs/2610.35434) |
| **代码 / 资源** | 原文摘要未列代码仓 |
| **类型** | 自指型元改进（Meta-Skill 递归优化自身） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-03 基于 arXiv 官方元数据与完整摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

指出 Skill 优化天然适合实现字面意义的 RSI，因为“优化 Skill 的流程本身”也可以写成一条 **Meta-Skill**。现有方法要么靠手工写死优化流程，要么在固定流水线里逐任务重学；本文提出 **Skill^∞**，让元 Agent 遵循同一套 Meta-Skill 既优化下游任务 Skill，又用完全相同的流程递归改写 Meta-Skill 自身，实现由 Agent 主导的双层自指优化。

## 对我们的用处

- **个人 Skill 库自进化的直接对照**：对应把 `update-skill` / `skill-distillation` 本身也纳入可迭代元技能的思路，可重点看它如何防元技能改坏。

## BibTeX

```bibtex
@article{tao2026skill_infinity,
  title={Skill^∞: Recursive Self-Improvement for Agent Skill Optimization},
  author={Wangcheng Tao and Zhanglu Yan and Han Wu and Weng-Fai Wong},
  journal={arXiv preprint arXiv:2610.35434},
  year={2026},
  url={https://arxiv.org/abs/2610.35434}
}
```
