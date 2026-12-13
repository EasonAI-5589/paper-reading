# State Contamination in Memory-Augmented LLM Agents

- **论文**: State Contamination in Memory-Augmented LLM Agents
- **作者**: Yian Wang, Agam Goyal, Yuen Chen, Hari Sundaram
- **机构**: University of Illinois Urbana-Champaign (UIUC)
- **发表**: arXiv 预印本（2026-05-16）
- **arXiv / DOI**: [arXiv:2605.16746](https://arxiv.org/abs/2605.16746)
- **代码**: 暂未见官方开源代码
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2605.16746`，见 [zotero/README.md](../../../zotero/README.md)）

针对记忆增强型智能体在长程交互中普遍将上下文压缩为持久摘要却极少检查「状态内部隐性污染」的问题，UIUC 首次系统刻画了 **Memory Laundering（记忆洗白）** 失效模式：有毒或对抗性交互上下文在压缩成记忆摘要后，能轻松逃过常规安全/毒性检测阈值，却在潜移默化中保留冲突框架或敌对立场，持续毒化后续多智能体生成轨迹。本文通过配对反事实多智能体 rollout 与新指标 **亚阈值传播缺口（Sub-threshold Propagation Gap, SPG）** 证实：原始转录复用导致显性污染，而压缩记忆携带隐蔽的亚阈值危害传播；更关键的是，**必须在写入摘要压缩之前就对状态做清洗过滤**，仅对已压缩摘要事后清洗难以消除已洗白的隐患。

**与主题的关系**: 归属 [Agent/Memory](../) 方向 1「外置与架构记忆」，揭示持久化摘要过程中的「记忆洗白（Memory Laundering）」污染机制与拦截时机。

## 对我们的用处

- 明确警示「父子/跨会话摘要压缩本身不能充当安全或防错滤网，反而可能把错误和有害偏置洗白固化」；验证与清洗门控必须前置在持久化写库之前执行。

## BibTeX

```bibtex
@article{wang2026statecontamination,
  title={State Contamination in Memory-Augmented LLM Agents},
  author={Wang, Yian and Goyal, Agam and Chen, Yuen and Sundaram, Hari},
  journal={arXiv preprint arXiv:2605.16746},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
