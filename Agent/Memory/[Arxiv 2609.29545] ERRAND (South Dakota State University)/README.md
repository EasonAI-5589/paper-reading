# ERRAND: Budgeted Maintenance of Agent Memory

- **作者**　Beining Wu, Zihao Ding, Jun Huang
- **主要机构**　South Dakota State University
- **版本**　arXiv 预印本
- **原文**　[arXiv 2609.29545v1](https://arxiv.org/abs/2609.29545v1) · [PDF](https://arxiv.org/pdf/2609.29545v1)

ERRAND 面向交接时正确、随后逐渐过时的简报。它根据变化概率、信息更新后的预期作用及代价安排复查，允许主动停止。论文考察两种变化的工具环境。表 1 中 8B 模型、中等难度、每百步最多 12 个维护动作时，覆盖全部相关步骤的成功率为 71.9%，积极复查为 61.9%。

**与主题的关系**　[Memory](../README.md) · 在固定动作额度中选择最值得复查的旧知识。

## 对我们的用处

比较从不复查、全部复查、随机复查与预算内按价值复查。复查占用正常的工具调用或动作机会，不能在评测器后台免费提供给一种方法。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。
