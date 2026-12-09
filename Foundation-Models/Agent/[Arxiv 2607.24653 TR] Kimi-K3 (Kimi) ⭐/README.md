# Kimi K3: Open Frontier Intelligence

- **论文**: Kimi K3: Open Frontier Intelligence
- **作者**: Kimi Team
- **机构**: Moonshot AI (Kimi)
- **发表**: arXiv 预印本 / 技术报告（2026-07-27）
- **arXiv / DOI**: [arXiv:2607.24653](https://arxiv.org/abs/2607.24653)
- **代码**: 暂未在 arXiv 摘要披露代码仓库链接（摘要明确已开源 Kimi K3 完整模型权重）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.24653`，见 [zotero/README.md](../../../zotero/README.md)）

月之暗面（Kimi）于 `2026-07` 发布的超大规模开源前沿旗舰技术报告：**2.8T 总参数 / 104B 激活参数 MoE**，具备原生视觉能力与 **1M 上下文窗口**，并已完整开源模型权重。架构上系统集成了三大自研组件：**Kimi Delta Attention（KDA）** 沿序列维优化长程线性状态传播、**Attention Residuals（AttnRes）** 沿深度维缓解层间特征稀释、以及 **Stable LatentMoE**（每 token 稳定激活 896 专家中的 16 个），叠加精细化训练与数据配方，整体缩放效率相对 `Kimi K2` 提升约 **2.5×**。后训练核心聚焦通用、Agentic 与 Coding 领域的多推理强度强化学习，配套百万 token 级持久 rollout 与沙盒状态基础设施，在长程编码、Agentic 与多模态推理上全面刷新开源表现。

**与主题的关系**: 全面整合了 Kimi 同期底层研究 [Attention Residuals](../../LLM/%5BArxiv%202603.15031%20TR%5D%20Attention-Residuals%20%28Kimi%29%20%E2%AD%90/) 与 [KDA+](../../LLM/%5BArxiv%202611.34051%5D%20KDA-Plus%20%28Kimi%29%20%E2%AD%90/)（前置 KDA）的 2.8T 旗舰集大成之作；在极限稀疏 MoE 负载均衡方面也被阿里 [ID Balancing](../../LLM/%5BArxiv%202609.39137%5D%20ID-Balancing%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 纳入核心基线对照（Quantile Balancing）。

## 对我们的用处

- **2.5× 缩放效率来源拆解**：把 KDA（序列维）、AttnRes（深度维）与 Stable LatentMoE（专家并行均衡）拧成一整套算法-系统协同配方。
- **百万 token 持久沙盒 Agentic RL**：展示大厂在 1M 上下文跨轮状态与多档 reasoning effort 下训练开源 Agent 底座的工程标准。

## BibTeX

```bibtex
@article{kimi2026k3,
  title={Kimi K3: Open Frontier Intelligence},
  author={{Kimi Team}},
  journal={arXiv preprint arXiv:2607.24653},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
