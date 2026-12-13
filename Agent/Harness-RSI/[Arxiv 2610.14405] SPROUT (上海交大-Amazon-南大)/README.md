# SPROUT: Scaling Agentic Reinforcement Learning for Long-Horizon Software Engineering

- **作者**　Mengyang Liu, Weiming Wang, Haixin Nan, Yu Wu, Peize Li, Shihong Huang, Xuning He, Xue Jiang, Yihong Dong
- **主要机构**　上海交大、Amazon、南大
- **版本**　arXiv 预印本
- **原文**　[arXiv 2610.14405v1](https://arxiv.org/abs/2610.14405v1) · [预印本 PDF](https://arxiv.org/pdf/2610.14405v1)

这篇软件工程强化学习预印本讨论长任务的重复采样。附录 D 表 7 用代码轨迹对比几种状态识别方案，展示命中机会与构造键所需时间之间的取舍。比较只适用于该批轨迹和作者使用的等价判据。

**与主题的关系**　[Harness-RSI](../README.md) · 比较调用历史、工作区哈希与轻量状态表示对断点重用的影响。

## 对我们的用处

工作区哈希可以比逐条匹配调用历史发现更多候选。要报告计算哈希、收集文件和保存快照的代价，另用独立重放检查同键是否真的同结果。

> 基础收录。结论来自所列论文及公开材料，未独立重跑模型。
