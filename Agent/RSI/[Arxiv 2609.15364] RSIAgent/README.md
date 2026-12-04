# RSIAgent: Autonomous Exploration for Recursive Self-improvement in New Environments

| 元信息 | |
|---|---|
| **标题** | RSIAgent: Autonomous Exploration for Recursive Self-improvement in New Environments |
| **作者** | Sibo Zhu, Shicheng Fan, Xinyue Wang, Wenyi Wu, Kun Zhou, Biwei Huang |
| **机构** | UC San Diego (UCSD) 等 |
| **发表** | arXiv 预印本（v2 2026-09-14） |
| **arXiv** | [arXiv:2609.15364](https://arxiv.org/abs/2609.15364) |
| **代码 / 资源** | 原文摘要未列代码仓 |
| **类型** | 免训练自主探索 RSI（Curriculum-Actor-Verifier） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-03 基于 arXiv 官方元数据与完整摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

针对 Agent 进入陌生数字环境缺乏先验的问题，提出免参数更新的多智能体 RSI 框架 **RSIAgent**：协调 **Curriculum（课程）+ Actor（执行）+ Verifier（验证）** 三角色持续自主探索环境，沉淀「动作–条件–后果」可复用因果记忆；采用 **broad-then-deep（先广后深）** 探索——先并行广度探索摸清环境结构，再聚焦深度挖掘隐含约束与边界条件，随后冻结记忆直接复用于下游。在 OSWorld-v2 与 Agent's Last Exam 上让开源 `Kimi-K3` 与 `GLM-5.3` 反超闭源前沿（含 `GPT-6`）。

## 对我们的用处

- **新环境冷启动范式**：「先广度并行摸地形、再深度撞边界」+ 沉淀因果三元组后冻结测试，天然适合评估与提升计算机操作/金融沙盒等新环境适配。

## BibTeX

```bibtex
@article{zhu2026rsiagent,
  title={RSIAgent: Autonomous Exploration for Recursive Self-improvement in New Environments},
  author={Sibo Zhu and Shicheng Fan and Xinyue Wang and Wenyi Wu and Kun Zhou and Biwei Huang},
  journal={arXiv preprint arXiv:2609.15364},
  year={2026},
  url={https://arxiv.org/abs/2609.15364}
}
```
