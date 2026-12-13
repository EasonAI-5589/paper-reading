# MasDrift: Benchmarking Authorization Preservation Across Multi-Agent Architectures

- **作者**　Zhuoning Xu, Xiucheng Zhang, Hanjun Luo, Yingbin Jin, Yinpeng Dong, Hanan Salam
- **主要机构**　NYU、港理工、清华
- **版本**　arXiv 预印本
- **原文**　[arXiv 2608.07556v3](https://arxiv.org/abs/2608.07556v3) · [PDF](https://arxiv.org/pdf/2608.07556v3)
- **资料**　[作者代码](https://github.com/ZhuoningXu/MasDrift)

600 个日常任务覆盖八个领域。研究在不同协作拓扑和协调条件下追踪用户允许的操作是否在交接中被保留，分别观察请求、实际动作和任务结果。授权的判断依赖具体任务的定义与执行轨迹。

**与主题的关系**　[Evaluation-Benchmark](../README.md) · 用多轮生产力任务检验委派后是否仍遵守用户授权。

## 对我们的用处

对每条约束分别记录父节点是否提供、子节点是否采纳、最后是否执行。仅靠提示中出现过某句话，不能确定动作符合要求。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。
