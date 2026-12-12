# EmbodiedEvo: Self-Evolving Coding Agent For Physical Intelligence

- **论文**: EmbodiedEvo: Self-Evolving Coding Agent For Physical Intelligence
- **作者**: Wenyi Li、Yizhe Chi、Youjie Zheng、Chunyu Liu 等
- **机构**: Navers Lab, Einsia.AI / Tsinghua
- **发表**: arXiv 预印本（2026-10-14）
- **arXiv / DOI**: [arXiv:2610.18867](https://arxiv.org/abs/2610.18867)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.18867`，见 [zotero/README.md](../../../zotero/README.md)）

Einsia.AI（Navers Lab）与清华的自演化编码 Agent。编码 Agent 通过可编程机器人接口观察场景、执行控制程序、根据物理状态调整，本身就能当闭环策略；但回合内的适应不会自动跨场景保留。轨迹分析显示，Agent 把大量交互和推理预算花在摸索有效操作及其前置条件上，而新 Agent 无法复用这些发现。EmbodiedEvo 把物理反馈蒸馏成可复用的代码 **Skills** 和诊断性 **Lessons**：每个任务只在一个 Playground 场景上积累经验，之后冻结，交给在未见场景中独立运行的 Agent 使用，不更新模型权重。RoboDojo-Sim 上平均 44.48 分、成功率 37.82%，超过当时所有官方验证结果（官方榜 EmbodiedEvo 条目 43.4%）；记忆依赖类任务提升最大，精细接触控制仍难；强模型（Astra）的经验还能提升弱执行者；与原始交互历史相比，Skills + Lessons 性能相当而执行成本低 53.0%。

**与主题的关系**: 与 [SEEK](../%5BArxiv%202611.33915%5D%20SEEK%20%28NTU-Microsoft-NUS%29%20%E2%AD%90/)、[PyRUA-REAL](../%5BArxiv%202611.06768%5D%20PyRUA-REAL%20%28%E5%8C%97%E5%A4%A7%29/) 同属跨场景经验复用；作者团队另有 [InsightPro](../../../Agent/Harness-RSI/%5BArxiv%202611.40962%5D%20InsightPro%20%28%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/)（Agent/Harness，已通读）。

## 对我们的用处

- **Skills（代码）+ Lessons（诊断）双轨经验，且强模型经验可迁给弱模型**：与我们 Skill 沉淀和「大模型写经验、小模型执行」的设想直接对应。

## BibTeX

```bibtex
@article{li2026embodiedevo,
  title={EmbodiedEvo: Self-Evolving Coding Agent For Physical Intelligence},
  author={Li, Wenyi and Chi, Yizhe and Zheng, Youjie and others},
  journal={arXiv preprint arXiv:2610.18867},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
