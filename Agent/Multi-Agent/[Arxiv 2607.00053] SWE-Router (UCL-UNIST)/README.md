# SWE-Router: Routing in Multi-turn Agentic Software Engineering Tasks

- **作者**　Seongho Son, Sangwoong Yoon, Jiahua Tang, Shuhan Wang, Lorenz Wolf, Ilija Bogunovic
- **主要机构**　UCL、UNIST
- **版本**　arXiv 预印本
- **原文**　[arXiv 2607.00053v1](https://arxiv.org/abs/2607.00053v1) · [PDF](https://arxiv.org/pdf/2607.00053v1)

在软件工程任务里，先让较便宜的模型探索几步，再根据轨迹与初始问题选择继续或交给更强模型重新开始。第 2 节的决策推导依赖指定损失与条件期望。表 2 比较多轮路由结果，重开意味着前期探索并不自动成为后继的有效进展。

**与主题的关系**　[Multi-Agent](../README.md) · 观察早期轨迹后再决定继续还是换用另一模型重开。

## 对我们的用处

把派发时机、后继能力与状态传递拆成三个因素。若将探路开销排除在总成本之外，就会偏向先探路再换人的策略。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。
