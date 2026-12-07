# Harness-Delta Attribution: Dissecting Gains From Harness Evolution

| 元信息 | |
|---|---|
| **标题** | Harness-Delta Attribution: Dissecting Gains From Harness Evolution |
| **作者** | Wenxuan Ding, Qin Lu, Changlong Yu, Sha Li, Shuowei Jin, Xin Liu, Zhenyu Shi, Greg Durrett |
| **机构** | Amazon, NYU 等 |
| **发表** | arXiv 预印本（2026-10-15） |
| **arXiv** | [arXiv:2610.22466](https://arxiv.org/abs/2610.22466) |
| **代码 / 资源** | 原文摘要未列代码仓 |
| **类型** | Harness 演化归因与防过拟合审计 |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-07 基于 arXiv 官方元数据与摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

系统拆解固定权重下 Harness 迭代演化（prompts、skills、tools、编排代码）带来的性能增益，将其归因于**基准过拟合（overfitting）**、**测试时算力扩展（test-time scaling）**与**真实泛化（generalization）**三部分，揭示平均约 54% 的涨点来自过拟合。

## 对我们的用处

- **Harness 演化祛魅与归因基线**：为评估自进化 Skill/Harness 改动提供严格的归因框架，防止把刷榜过拟合或堆 Token 算成能力提升。

## BibTeX

```bibtex
@article{ding2026harnessdelta,
  title={Harness-Delta Attribution: Dissecting Gains From Harness Evolution},
  author={Wenxuan Ding and Qin Lu and Changlong Yu and Sha Li and Shuowei Jin and Xin Liu and Zhenyu Shi and Greg Durrett},
  journal={arXiv preprint arXiv:2610.22466},
  year={2026},
  url={https://arxiv.org/abs/2610.22466}
}
```
