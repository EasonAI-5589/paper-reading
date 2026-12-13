# CoMemBench: Benchmarking Collaborative Memory Boundaries across Multi-Agent Workflow Topologies

- **作者**　Sen Zhao, Ruiqi Kong, Zuyu Zhang, Lifeng Shen, Xinyu He, Ding Zou, Xu Zhang, Qinghua Zhang
- **主要机构**　重庆邮电
- **版本**　arXiv 预印本
- **原文**　[arXiv 2609.32192v2](https://arxiv.org/abs/2609.32192v2) · [PDF](https://arxiv.org/pdf/2609.32192v2)
- **资料**　[项目页](https://comembench.world/) · [项目页链接的任务包](https://huggingface.co/datasets/anonymous-submission-333/anonymous-submission/tree/d1cef0fb70ada0ddf9b80d23aa30ed86ee56e016)

公开任务包包含 800 个工作流家族，代码库、有状态工具、离线检索、数学与结构化推理各 200 个。每个家族各有一条正常与污染变体，共 1,600 条实例。数据卡把 ICS 定义为正常变体成功时污染变体也成功的比例，分母小于 10 时留空。评分所用答案、污染计划和原生评估输入单独保留。

**与主题的关系**　[Evaluation-Benchmark](../README.md) · 同一工作流对照正常记忆和多出一条失效候选的情形。

## 对我们的用处

把家族作为实验单位。报告正常成功率、污染成功率、配对结果和条件分母，并把公开任务包与完整评测所需材料分开核对。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。
