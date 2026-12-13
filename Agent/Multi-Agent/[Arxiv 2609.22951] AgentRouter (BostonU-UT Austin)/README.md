# AgentRouter: Heterogeneous Model Routing for Cost-Optimal Multi-Step Agentic Workflows

- **论文**: AgentRouter: Heterogeneous Model Routing for Cost-Optimal Multi-Step Agentic Workflows
- **作者**: Rudrendu Kumar Paul, Sourav Nandy
- **机构**: Boston University、University of Texas at Austin
- **发表**: arXiv 2609.22951（ICML 2026 Workshop on Statistical Frameworks for Uncertainty in Agentic Systems [AgenticUQ], non-archival, Submission #8；arXiv 提交于 2026-09-19）
- **arXiv / DOI**: [arXiv:2609.22951](https://arxiv.org/abs/2609.22951)
- **代码**: 暂未见官方开源代码
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.22951`）

针对全流程一律调用旗舰模型导致 `60%–80%` 推理预算浪费在简单子步骤（如格式整理）、而传统单轮查询路由器忽略轨迹内部子步骤复杂度差异与依赖关系的问题，AgentRouter 将多步智能体工作流中的异构模型路由形式化为轨迹上的序列分配问题，并提出一个仅 `12M` 参数的轻量级步级分类器（A100 上每步推理开销 `<5ms`），依据路由时刻可提取的 5 项特征将每个步骤路由到 4 个模型档位之一。在跨越规划、编码、研究与数据分析的 `50,000` 个标注步骤上训练并在 `2,400` 条轨迹评测，AgentRouter 相比全旗舰基线降低 `72%` 成本同时保留 `97.3%` 端到端任务质量（低于 `3%` 降幅），大幅领先直接按步套用的单轮路由器 `RouteLLM`（`31%` 降本）与 `FrugalGPT`（`44%` 降本）。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，聚焦多步 Agent 轨迹内部的超轻量步级异构模型档位路由降本。

## 对我们的用处

- 量化验证了「同一长程轨迹中规划步骤用旗舰模型、执行/格式化步骤下放轻量档位」的巨大成本帕累托空间（降本 `72%` 且保质 `97.3%`）。
- 仅在单条轨迹内部按步挑选模型档位，尚未处理子代理派生门控、Git Worktree 并发写隔离与多轮失败退回重规划协议。

## BibTeX

```bibtex
@article{paul2026agentrouter,
  title={AgentRouter: Heterogeneous Model Routing for Cost-Optimal Multi-Step Agentic Workflows},
  author={Paul, Rudrendu Kumar and Nandy, Sourav},
  journal={arXiv preprint arXiv:2609.22951},
  year={2026},
  note={ICML 2026 Workshop on Statistical Frameworks for Uncertainty in Agentic Systems (AgenticUQ, non-archival)}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
