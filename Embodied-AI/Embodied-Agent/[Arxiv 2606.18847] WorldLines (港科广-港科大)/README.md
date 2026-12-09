# WorldLines: Benchmarking and Modeling Long-Horizon Stateful Embodied Agents

- **论文**: WorldLines: Benchmarking and Modeling Long-Horizon Stateful Embodied Agents
- **作者**: Yehang Zhang、Jianchong Su、Haojian Huang、Yifan Chang 等
- **机构**: HKUST (GZ) / HKUST / Knowin
- **发表**: arXiv 预印本（2026-06-17）
- **arXiv / DOI**: [arXiv:2606.18847](https://arxiv.org/abs/2606.18847)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.18847`，见 [zotero/README.md](../../../zotero/README.md)）

港科大（广州）等提出面向长期家庭协助的项目驱动基准 **WorldLines**：构建时间跨度长的家庭轨迹，包含对话、动作、执行反馈、物体与设备状态变化，再转成带证据链接的样本，用于记忆问答（Memory QA）和具身任务规划两类评测。已有长期记忆基准多测以语言为中心的检索与问答，具身基准又多是短程任务、不测动态环境中的长期记忆使用，这个基准补上中间地带。作者还提出 `ObsMem`：以观察者为基础的记忆框架，维护可见性感知的记忆和动作原生的状态轨迹，支持状态感知的决策。实验显示部分可观测、世界状态被覆盖、把长期记忆转成具身计划三方面仍是难点，ObsMem 是更强的参考架构。

**与主题的关系**: 与 [EmbodiedMemory-Bench](../%5BArxiv%202609.28236%5D%20EmbodiedMemory-Bench%20%28%E6%B5%99%E5%A4%A7%29/) 互补（家庭长期协助 vs 交互回合记忆）；同团队还有 [Embodied-Agent-Arena](../%5BArxiv%202610.00854%5D%20Embodied-Agent-Arena%20%28%E6%B8%AF%E7%A7%91%E5%B9%BF-%E6%B8%AF%E4%B8%AD%E6%96%87%29/)。

## 对我们的用处

- **可见性感知记忆 + 动作原生状态轨迹**：给具身记忆加「谁看见了什么」的维度，是我们设计记忆评测时容易漏掉的一项。

## BibTeX

```bibtex
@article{zhang2026worldlines,
  title={WorldLines: Benchmarking and Modeling Long-Horizon Stateful Embodied Agents},
  author={Zhang, Yehang and Su, Jianchong and Huang, Haojian and others},
  journal={arXiv preprint arXiv:2606.18847},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
