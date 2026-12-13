# The Handoff Tax: Continuing Non-Native Trajectories in LLM Agents

- **作者**　Roy Ganz, Mor Shpigel Nacson, Adi Kalyanpur, Ron Litman
- **主要机构**　AWS
- **版本**　arXiv 预印本
- **原文**　[arXiv 2608.24358v1](https://arxiv.org/abs/2608.24358v1) · [PDF](https://arxiv.org/pdf/2608.24358v1)

研究在 SWE-bench Verified 上切换编码模型。在保留代码修改的条件下，作者比较完整轨迹、交出方压缩、接手方压缩与不传轨迹（图 2、表 1）。从较弱模型升级时，原始历史可能让后继沿用错误路线。反向交接的结果不同。

**与主题的关系**　[Multi-Agent](../README.md) · 比较升级和降档时，保留、压缩或舍弃推理历史的不同后果。

## 对我们的用处

把丢弃轨迹与恢复到干净仓库分开实现。先报告整套策略在全部任务上的表现，再描述实际发生切换的子集，避免在困难样本上直接下总体结论。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。
