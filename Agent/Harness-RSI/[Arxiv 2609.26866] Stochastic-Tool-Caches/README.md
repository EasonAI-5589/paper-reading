# Marginally Correct Tool Caches Can Reverse Group-Normalized Policy Updates

- **作者**　Shivam Gupta
- **主要机构**　独立研究者
- **版本**　arXiv 预印本
- **原文**　[arXiv 2609.26866v1](https://arxiv.org/abs/2609.26866v1) · [预印本 PDF](https://arxiv.org/pdf/2609.26866v1)

作者给出两动作模型中的反例。单次工具调用的边际分布可以保持正确，但同一组采样共用一次随机结果会改变组内的联合分布，甚至改变归一化策略更新的期望方向。这是关于指定训练估计量的结论。

**与主题的关系**　[Harness-RSI](../README.md) · 分析共用随机工具输出对组内相关性和策略更新的影响。

## 对我们的用处

把可确定重放的工具和随机裁判分开。既要匹配消费者数量，也要另做独立采样次数相同的对照，不能把一次共用判断计作多个独立投票。

> 基础收录。结论来自所列论文及公开材料，未独立重跑模型。
