# EmbodiedCLBench: Evaluating Continual Learning for Self-Evolving Embodied Agents

- **论文**: EmbodiedCLBench: Evaluating Continual Learning for Self-Evolving Embodied Agents
- **作者**: Jie Huang、Yanan Chen、Ruixun Liu、Kaichen He 等
- **机构**: PKU 智能学院 / BIGAI（北京通用人工智能研究院）/ HKU
- **发表**: arXiv 预印本（2026-10-09）
- **arXiv / DOI**: [arXiv:2610.13021](https://arxiv.org/abs/2610.13021)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.13021`，见 [zotero/README.md](../../../zotero/README.md)）

北大智能学院与北京通用人工智能研究院提出首个在具身仿真中评测自演化 Agent **持续学习能力**的基准：以组合泛化为核心原则，考察 Agent 能否先从基础任务中学习，再把学到的技能重新组合，解决未见过的复杂进阶任务。在多种 Agent Harness 与学习方法上的实验显示：进阶任务零样本几乎无解，基础任务的经验能带来稳定提升，且任务越复杂提升依然保持；但提升**不随学习样本数相应增长**，当前 Agent 无法从更多经验中提取有用信息。

**与主题的关系**: 具身 RSI / 自演化方法的标准化评测，是 [Agent/RSI](../../../Agent/Harness-RSI/) 与 [Agent/Memory](../../../Agent/Memory/) 主题的具身版本。

## 对我们的用处

- **经验收益不随样本数增长**：提示做 Skill / 经验沉淀时，要先解决「从更多经验中提取信息」的问题，而不是一味堆轨迹。

## BibTeX

```bibtex
@article{huang2026embodiedclbench,
  title={EmbodiedCLBench: Evaluating Continual Learning for Self-Evolving Embodied Agents},
  author={Huang, Jie and Chen, Yanan and Liu, Ruixun and others},
  journal={arXiv preprint arXiv:2610.13021},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
