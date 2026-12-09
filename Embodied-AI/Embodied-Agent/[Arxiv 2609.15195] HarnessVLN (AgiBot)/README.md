# HarnessVLN: Unifying Training-Free Embodied Navigation through an Agent Harness

| 元信息 | |
|---|---|
| **标题** | HarnessVLN: Unifying Training-Free Embodied Navigation through an Agent Harness |
| **作者** | Yang Chen, Lirong Che, Zhenyu Huang, Wenbo Fu, Chuang Wang, Xu Cao, Daqi Liu, Yuzhe Yang, Jian Su, Lan-Zhe Guo |
| **机构** | AgiBot（智元机器人）、南京大学等 |
| **发表** | arXiv 预印本（2026-09-14） |
| **arXiv** | [arXiv:2609.15195](https://arxiv.org/abs/2609.15195) |
| **代码 / 资源** | 原文摘要未列代码仓 |
| **类型** | 具身 Agent Harness（免训练导航） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-07 基于 arXiv 官方元数据与摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

针对 MLLM 语义推理强但无法直接保证物理可执行性的问题，提出统一具身导航 Agent Harness（部署于 AgiBot A3 人形机器人）：在认知规划层与底层控制器之间引入**统一工具接口**、**提案校验层**（检查证据支持、几何可行性与子目标一致性）以及**分层事件记忆 + 持久时空图**（记录空间证据与失败标注）。

## 对我们的用处

- **具身 Agent Harness 参考架构**：清晰展示了「大模型大脑 + 物理可行性护栏 + 时空图记忆」的工业界落地范式。

## BibTeX

```bibtex
@article{chen2026harnessvln,
  title={HarnessVLN: Unifying Training-Free Embodied Navigation through an Agent Harness},
  author={Yang Chen and Lirong Che and Zhenyu Huang and Wenbo Fu and Chuang Wang and Xu Cao and Daqi Liu and Yuzhe Yang and Jian Su and Lan-Zhe Guo},
  journal={arXiv preprint arXiv:2609.15195},
  year={2026},
  url={https://arxiv.org/abs/2609.15195}
}
```
