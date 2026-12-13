# When Facts Change, Which Decisions Break? Dependency-Aware Context Graphs for Agents

- **作者**　Paul Deepakraj Retinraj
- **主要机构**　Scale AI
- **版本**　arXiv 预印本
- **原文**　[arXiv 2611.19859v1](https://arxiv.org/abs/2611.19859v1) · [PDF](https://arxiv.org/pdf/2611.19859v1)

作者在三个可执行工作流领域连续更改输入，从代理读取轨迹提取字段级依赖。初始 120 个工作流之外又用 60 个新工作流考察增强图。节约计算与保持正确性对受测模型敏感，缩小重算范围也会引入建图与维护费用。

**与主题的关系**　[Memory](../README.md) · 依赖图定位受变化影响的输出，再判断哪些决定真的需要重算。

## 对我们的用处

分别统计依赖可达、结论实际改变和正确修复三件事。强对照应是读取完整上下文后重算，并同时收取图抽取及更新的代价。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。
