# MESH: Co-Evolving Beliefs and Solutions for Recursively Self-Improving Discovery

| 元信息 | |
|---|---|
| **标题** | MESH: Co-Evolving Beliefs and Solutions for Recursively Self-Improving Discovery |
| **作者** | Sizhe Tang, Tian Lan |
| **机构** | George Washington University (GWU) |
| **发表** | arXiv 预印本（2026-12-01） |
| **arXiv** | [arXiv:2612.00733](https://arxiv.org/abs/2612.00733) |
| **代码 / 资源** | 原文摘要未列代码仓 |
| **类型** | 信念 × 解空间共演化 RSI（自主科学/工程发现） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-03 基于 arXiv 官方元数据与完整摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

指出传统树搜索发现 Agent 只盯候选分数而忽视结果对底层假设的证伪/支持信号。**MESH** 让候选解与显式全局假设信念（**Beliefs**：含目标候选、证据支撑机制、干预手段与预期结果）双层共演化：信念按已实现的真实进展竞争执行预算，每个选中信念驱动有界微调序列避免好想法死于粗糙初版，高层定期基于全量历史联合修订信念（失败尝试也能修正或替换假设）。在 MLGym 与 MLE-bench 共 **19 项任务中拿下 17 项第一**（同模型同预算击败线性/树/图控制器）。

## 对我们的用处

- **让失败也产出结构化知识**：把每次实验分数回写到显式「假设–机制–干预–预期」信念表并按真实进展分配预算，非常适合自主实验/量化因子发现循环。

## BibTeX

```bibtex
@article{tang2026mesh,
  title={MESH: Co-Evolving Beliefs and Solutions for Recursively Self-Improving Discovery},
  author={Sizhe Tang and Tian Lan},
  journal={arXiv preprint arXiv:2612.00733},
  year={2026},
  url={https://arxiv.org/abs/2612.00733}
}
```
