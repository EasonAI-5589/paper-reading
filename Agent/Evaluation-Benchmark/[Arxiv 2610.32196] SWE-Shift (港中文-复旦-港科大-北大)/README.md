# SWE-Shift: Evaluating Coding Agents in Evolving Workspaces

- **作者**　Victor Shea-Jay Huang, Rongqing Li, Zhangyue Yin, Kelong Mao, Yaqi Zhao, Xinyuan Wang, Yao Yin, Lirui Luo, Renrui Zhang, Hongsheng Li
- **主要机构**　港中文、复旦、港科大、北大
- **版本**　arXiv 预印本
- **原文**　[arXiv 2610.32196v1](https://arxiv.org/abs/2610.32196v1) · [PDF](https://arxiv.org/pdf/2610.32196v1)
- **资料**　[论文代码](https://github.com/JeixHuang/SWE-Shift/tree/2f3e555b8db8ed42bb1a4f4da6a83bc13ee6e1b7) · [运行条件](https://github.com/JeixHuang/SWE-Shift/blob/2f3e555b8db8ed42bb1a4f4da6a83bc13ee6e1b7/docs/RUNTIME.md)

原文和发布清单包含 120 个场景、12 类变化及九个干预位置，共 1,080 个配对单元。场景复用 17 个仓库的 23 个任务根。第 3 节分别统计 Clean、Shifted、配对成功率 PSR 与条件保留率 CRR。PSR 还认可经验证的提前完成。CRR 的分子只记两支同时成功。运行文档区分演示计分与需要 Linux x86_64、任务镜像和模型的完整评测。

**与主题的关系**　[Evaluation-Benchmark](../README.md) · 同一任务快照分出正常续做和中途变更两支，检验既有工作能否保留。

## 对我们的用处

多代理改动、工具会话切换和旧证据有不同的失败来源。按任务根控制划分，按官方权重保留原指标。额外指定接手人的变体应单独命名。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。
