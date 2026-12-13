# AgentBaton: Efficient Model Collaboration in Agentic Tasks

- **作者**　Junlong Li, Jindong Jiang, Yonggan Fu, Jiarui Yao, Hanrong Ye, Wonmin Byeon, Peter Belcak, Hao Zhang, Pavlo Molchanov
- **主要机构**　HKUST、UIUC
- **版本**　arXiv 预印本
- **原文**　[arXiv 2610.35959v1](https://arxiv.org/abs/2610.35959v1) · [PDF](https://arxiv.org/pdf/2610.35959v1)

AgentBaton 采用一次切换。强模型先推进任务，检测器根据进展决定何时交给高效率模型。作者在 DeepSWE 与 Terminal-Bench 上比较 11 对模型，在文中指定的 API 口径下汇报 65.9% 的费用降幅（表 3）。

**与主题的关系**　[Multi-Agent](../README.md) · 学习何时把任务从较强模型交给较便宜的模型。

## 对我们的用处

把两个切换方向与从不切换放在同一张表。若某个模型按本地部署处理，单列 GPU 时间及服务成本，不可将零 API 费用解释为零资源成本。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。
