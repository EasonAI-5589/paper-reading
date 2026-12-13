# Handover of In-Context Learning State Across Session Boundaries

- **论文**: Handover of In-Context Learning State Across Session Boundaries
- **作者**: Masahiro Kato, Taka Kato
- **机构**: Mizuho-DL Financial Technology、东京大学、RIKEN AIP、大阪公立大学、NP-hard
- **发表**: arXiv 预印本（2026-08-14）
- **arXiv / DOI**: [arXiv:2608.14528](https://arxiv.org/abs/2608.14528)
- **代码**: 暂未见官方开源代码
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2608.14528`）

针对长任务触及上下文上限、重启或转交另一智能体时「跨会话交接究竟应当保留什么信息」的理论空白，本文首次将跨会话与跨代理交接形式化为**任务相对上下文学习（ICL）状态转移**，区分「历史原文精确复原」与「目标预测分布等价保留」。在外生性条件下，证明预测等价性刻画了最粗粒度的确定性充分交接结构与固定比特复杂度下界，并提出**三元组最优交接结构**：1）**精确存储既往决策与约束**（防信息坍缩丢失）；2）**面向重复证据的任务充分统计量**；3）**未被统计量覆盖的原始观测样本**，在高斯线性回归与非参数回归中给出有限维精确交接与记忆–预测误差上下界。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，提供了目前罕见的「跨会话与跨代理上下文交接充分统计量」严格数学理论基础。

## 对我们的用处

- 其三元组理论结构可直接算法化落地为多智能体父子边界上下文投影与跨会话 Handover 契约：`(1) 不可变硬约束与决策` + `(2) 充分状态摘要` + `(3) 未被吸收的原始观测/报错指针`。
- 原文仅在回归数学仿真设定中验证理论界，尚未在工具调用、软件工程或闭环多智能体控制面中完成系统实现与实证检验。

## BibTeX

```bibtex
@article{kato2026handover,
  title={Handover of In-Context Learning State Across Session Boundaries},
  author={Kato, Masahiro and Kato, Taka},
  journal={arXiv preprint arXiv:2608.14528},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
