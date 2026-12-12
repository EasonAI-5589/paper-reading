# Kimi K2.5: Visual Agentic Intelligence

- **论文**: Kimi K2.5: Visual Agentic Intelligence
- **作者**: Kimi Team
- **机构**: Moonshot AI (Kimi)
- **发表**: arXiv 预印本 / 技术报告（2026-02-02）
- **arXiv / DOI**: [arXiv:2602.02276](https://arxiv.org/abs/2602.02276)
- **代码**: 暂未在 arXiv 摘要披露代码仓库链接（摘要明确已开源 Kimi K2.5 后训练模型权重）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2602.02276`，见 [zotero/README.md](../../../zotero/README.md)）

月之暗面于 `2026-02` 发布的开源多模态 Agentic 底座模型 `Kimi K2.5` 技术报告，核心理念是让**文本与视觉能力双向联合增强**而非单向拼接。训练端包含联合图文预训练（joint text-vision pre-training）、零视觉监督微调（zero-vision SFT）与联合图文强化学习；在多智能体运行时范式上，创新性提出 **Agent Swarm**——一种由模型自主导向的并行 Agent 编排框架，将复杂任务动态拆解为异构子问题并发执行，在代码、视觉、推理与 Agentic 任务取得 SOTA 的同时，相比单 Agent 基线最高可降低 **4.5×** 端到端延迟。

**与主题的关系**: 处于 Kimi 从纯文本走向全模态并行 Agent 的承上启下代次（后接 [Kimi K3](../%5BArxiv%202607.24653%20TR%5D%20Kimi-K3%20%28Kimi%29%20%E2%AD%90/)），其核心 **Agent Swarm** 并行调度思路与 [Context-Folding](../../../Agent/Harness-RSI/%5BArxiv%202510.11967%5D%20Context-Folding%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) 的派生子轨迹思想高度相关。

## 对我们的用处

- **模型内化的 Agent Swarm（降 4.5× 延迟）**：相比纯靠外层 Prompt 写死工作流，用多模态 RL 直接训出自主动态拆解与并发子代理调度是长程任务提速的关键路线。

## BibTeX

```bibtex
@article{kimi2026k25,
  title={Kimi K2.5: Visual Agentic Intelligence},
  author={{Kimi Team}},
  journal={arXiv preprint arXiv:2602.02276},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
