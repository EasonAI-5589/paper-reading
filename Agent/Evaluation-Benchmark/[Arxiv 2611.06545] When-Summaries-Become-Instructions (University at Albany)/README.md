# When Do Summaries Become Instructions? Unsupported Policy in LLM Agents' Self-Written Handoff Summaries

- **作者**　Wenhui Chu
- **主要机构**　University at Albany
- **版本**　arXiv 预印本
- **原文**　[arXiv 2611.06545v1](https://arxiv.org/abs/2611.06545v1) · [PDF](https://arxiv.org/pdf/2611.06545v1)
- **资料**　[代码与数据](https://github.com/Chuw1/handoff-audit)

模型写的交接摘要有时加入原请求不支持的许可或限制。作者分别核查摘要中的陈述，再固定接手时的环境比较不同笔记下的行为。对许可与限制两类变化，正文报告的证据强度不同。

**与主题的关系**　[Evaluation-Benchmark](../README.md) · 在同一快照重放，判断摘要里新增的规则是否改变后续行为。

## 对我们的用处

把多写了一条规则和造成下游错误分开统计。用同一状态的成对重放评估行为变化，注明哪些分析预先指定，哪些来自事后观察。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。
