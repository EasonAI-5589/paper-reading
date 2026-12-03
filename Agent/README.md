# Agent 主线地图

Agent 是这个仓库的长期主线：凡是和 Agent 相关的论文都收在这里，按子方向分目录。每篇论文的一句话介绍在[首页的 Agent 一节](../README.md#-agent长期主线)，各子方向的篇数和批读深度跑 `python3 scripts/repo_status.py` 现查。

## 子方向

| 子方向 | 收什么 | 不收什么 |
|---|---|---|
| [Memory](./Memory/) | Agent 的记忆系统：记什么、怎么存取和更新、记忆架构怎么演化，包括多模态记忆 | 记忆落在模型参数里的进 Parametric-Memory；纯 latent 推理进 Latent-Memory |
| [Parametric-Memory](./Parametric-Memory/) | 把知识或经验写进模型参数：记忆池、fast weights、test-time training | 不改参数的外部记忆 |
| [Latent-Memory](./Latent-Memory/) | 在 latent 空间里做隐式记忆或推理，不落成文本 | — |
| [Harness](./Harness/) | Agent 的运行框架和上下文工程：上下文怎么压缩和管理、框架和模型怎么分工、推理引擎怎么配合 | 单讲记忆内容和检索的进 Memory |
| [Skill-Evolution](./Skill-Evolution/) | 技能库、经验沉淀、Agent/Harness 递归自改进（RSI）与 LLM 驱动代码/算法演化（AlphaEvolve 谱系） | 纯上下文压缩进 Harness；纯记忆读写进 Memory |
| [Research-Agent](./Research-Agent/) | 自主科研与科学发现 Agent：科研构想、领域文献知识压缩、假说生成与端到端科研闭环 | 纯科研/RL 栈评测与基准进 Evaluation-Benchmark；纯自进化 Harness 进 Skill-Evolution |
| [Bio-Agent](./Bio-Agent/) | 面向生物医学研究的 Agent：通用生物医学 Agent 及其工具、数据库和软件环境，生物图像分析等专用 Agent，和湿实验协同的 Agent | 跨学科的科研构想与科学发现进 Research-Agent；纯生物医学评测基准进 Evaluation-Benchmark |
| [Evaluation-Benchmark](./Evaluation-Benchmark/) | Agent 任务与模拟环境基准（Benchmark）、评测协议、失败归因与技能转化审计（Evaluation） | 纯上下文与运行时框架进 Harness；纯技能/顾问生成与自改进进 Skill-Evolution |
| [Finance-Agent](./Finance-Agent/) | 做金融决策和交易的 Agent，包括链上操作 | 金融长程工作流评测基准见 [Evaluation-Benchmark](./Evaluation-Benchmark/)；多智能体市场仿真见 [Economic-World-Model](../Economic-World-Model/) |

一篇论文跨两个子方向时，放进它主要贡献所在的那个，在另一个子方向相关论文的笔记里互相链接。现在 Memory 里有几篇做 latent 记忆的（MemGen、LatentMem、VisMem、Mirage、Coconut），是迁移前就放在那的，没有重新归类。

## 还没建的子方向

有了第一篇论文再建目录，建之前先问 Eason：

| 预留名字 | 收什么 |
|---|---|
| `Tool-Use/` | 工具调用、函数调用、计算机操作 |
| `Multi-Agent/` | 多智能体协作、分工和通信（面向社会/宏观/金融市场仿真的经济世界模型见顶级目录 [Economic-World-Model](../Economic-World-Model/)） |

## 迁移记录

2026-12-02 从四个目录迁入，论文目录名没变：

| 原路径 | 现路径 |
|---|---|
| `Agent-Memory/` | `Agent/Memory/` |
| `Agent-Memory/[Arxiv 2611.34147] Letting Models Manage Their Own Context/` | `Agent/Harness/` 下同名目录 |
| `Parametric Memory/` | `Agent/Parametric-Memory/` |
| `Latent Memory/` | `Agent/Latent-Memory/` |
| `AI Finance/[arXiv 2311.13743] FinMem/`、`[arXiv 2402.18485] FinAgent/`、`[arXiv 2501.06781] Eliza/` | `Agent/Finance-Agent/` 下同名目录 |
| `AI Finance/LLM-Web3-Agent/[ACM TWEB 2026] Web3Agent/` | `Agent/Finance-Agent/[ACM TWEB 2026] Web3Agent/` |

Zotero 那边还没跟着改，待办见 [zotero/README.md](../zotero/README.md)。
