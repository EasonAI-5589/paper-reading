# Scaling Long-Horizon LLM Agent via Context-Folding

- **论文**: Scaling Long-Horizon LLM Agent via Context-Folding
- **作者**: Weiwei Sun, Miao Lu, Zhan Ling, Kang Liu, Xuesong Yao, Yiming Yang, Jiecao Chen
- **机构**: ByteDance Seed 等
- **发表**: arXiv 预印本（2025-10-13）
- **arXiv / DOI**: [arXiv:2510.11967](https://arxiv.org/abs/2510.11967)
- **代码**: [sunnweiwei/FoldAgent](https://github.com/sunnweiwei/FoldAgent)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2510.11967`，见 [zotero/README.md](../../../zotero/README.md)）

LLM Agent 在长程任务上的核心瓶颈之一是不断膨胀的历史轨迹受制于上下文窗口上限。ByteDance Seed 团队提出 **Context-Folding（FoldAgent）** 框架，赋予 Agent 主动管理工作上下文的程序化控制权：Agent 可以在遇到独立子任务时 **branch** 派生一条子轨迹去执行细节探测，子任务结束后再通过 **fold** 将冗长的中间过程步骤折叠丢弃、仅把简明结果摘要写回主上下文流。为了让这一动作真正可学习而非依赖脆弱启发式规则，本文提出端到端强化学习框架 **FoldGRPO**，利用专门设计的**过程奖励（process rewards）**引导策略学会高质量的任务拆解与折叠时机选择。在 Deep Research 与 SWE 等复杂长程任务上，Context-Folding 在**活跃上下文缩小 10×** 的条件下达到或超越常规 ReAct 基线，并显著击败依赖被动滚动摘要的上下文管理方法。

**与主题的关系**: 在 [Agent/Harness](../) 中与 [Demystifying Autoresearch Harness](../%5BArxiv%202611.28244%5D%20Demystifying-Autoresearch-Harness%20%28%E6%B8%AF%E7%A7%91%E5%A4%A7-NTU-NVIDIA%29/)（消融发现独立记录 + Context Folding 胜过滚动摘要）及 [Letting Models Manage Their Own Context](../%5BArxiv%202611.34147%20TR%5D%20Letting%20Models%20Manage%20Their%20Own%20Context%20%28NVIDIA%29%20%E2%9C%85%E2%AD%90/)（实证不同底座主控 `collapse` 差异）构成长程上下文折叠的三部曲。

## 对我们的用处

- **「显式分支—折叠」替代「被动整窗摘要」**：多步工具探索与子任务调试的中间噪音不应直接堆进主对话窗或事后硬摘要，可在框架层提供显式的子轨迹 `branch/fold` 原语隔离试错垃圾上下文。
- **过程奖励监督折叠边界**：若要在开源小模型内化长程规划与主动压缩习惯，`FoldGRPO` 证明需要专门的过程奖励对齐拆解与回收时机，不能只靠弱模型零样本自觉调用 API。

## BibTeX

```bibtex
@article{sun2025scaling,
  title={Scaling Long-Horizon LLM Agent via Context-Folding},
  author={Sun, Weiwei and Lu, Miao and Ling, Zhan and Liu, Kang and Yao, Xuesong and Yang, Yiming and Chen, Jiecao},
  journal={arXiv preprint arXiv:2510.11967},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
