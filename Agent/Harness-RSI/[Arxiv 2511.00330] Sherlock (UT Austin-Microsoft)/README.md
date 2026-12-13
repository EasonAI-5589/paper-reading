# Sherlock: Reliable and Efficient Agentic Workflow Execution

- **作者**　Yeonju Ro, Haoran Qiu, Íñigo Goiri, Rodrigo Fonseca, Ricardo Bianchini, Aditya Akella, Zhangyang Wang, Mattan Erez, Esha Choukse
- **主要机构**　UT Austin、Microsoft
- **版本**　arXiv 预印本
- **原文**　[arXiv 2511.00330v1](https://arxiv.org/abs/2511.00330v1) · [预印本 PDF](https://arxiv.org/pdf/2511.00330v1)

第 5 节讨论如何选择需要验证的节点，第 7 节讨论验证与后续执行重叠时的恢复。第 8 节在固定验证预算下设置随机和间隔放置等对照。阅读时可分别比较验证位置、验证次数和回滚范围。

**与主题的关系**　[Harness-RSI](../README.md) · 选择检查位置，让后续工作与验证重叠执行，并在失败时回滚。

## 对我们的用处

记录验证任务使用的算力和回滚时丢弃的工作。仅有更短的完成时间无法区分验证次数减少和等待被并行掩盖。

> 基础收录。结论来自所列论文及公开材料，未独立重跑模型。
