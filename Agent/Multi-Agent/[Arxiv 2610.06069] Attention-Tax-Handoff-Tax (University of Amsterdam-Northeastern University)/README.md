# Attention Tax, Handoff Tax: A Stylised Model of When Multi-Agent LLM Systems Help

- **作者**　Akshit Anchan, Nayonika Sen
- **主要机构**　University of Amsterdam、Northeastern University
- **版本**　arXiv 预印本
- **原文**　[arXiv 2610.06069v1](https://arxiv.org/abs/2610.06069v1) · [PDF](https://arxiv.org/pdf/2610.06069v1)
- **资料**　[代码与数据](https://github.com/akshitanchan/attention-handoff-tax)

作者建模单个代理随任务加深而增长的错误与每次交接损失，利用单代理和交接测量预测拆分任务开始占优的深度。在论文的记账任务上交叉点约为 10 步。该数值依赖任务设定与模型。

**与主题的关系**　[Multi-Agent](../README.md) · 用简化模型比较长上下文负担和交接损失。

## 对我们的用处

先独立估计两种代价，再到新深度检验预测。换模型、换任务或允许回查时都要重新校准，不能把 10 步直接写为路由阈值。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。
