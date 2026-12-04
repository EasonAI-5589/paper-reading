# More Memory, Worse Agents: Error Reproduction and Anti-Persistence in LLM Agents

- **论文**: More Memory, Worse Agents: Error Reproduction and Anti-Persistence in LLM Agents
- **作者**: Ruhan Wang, Kishan Panaganti, Dongruo Zhou
- **机构**: Indiana University × Tencent HY
- **发表**: arXiv 预印本（2026-10-19，31 页 12 图 7 表含附录）
- **arXiv / DOI**: [arXiv:2610.27406](https://arxiv.org/abs/2610.27406)
- **代码**: 暂未在 arXiv 摘要披露官方仓库链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.27406`，见 [zotero/README.md](../../../zotero/README.md)）

在不更新模型参数前提下，外置自改进 Agent 通常从过往执行中提炼规则、摘要与技能并存进持久记忆库，以便复用策略而免于每次重头阅读原始轨迹；但实践中常遭遇「记忆存得越多、后续表现反而越差」的反常现象。本文揭示了背后的闭环病理机制——**Error Reproduction（错误复现）**：一旦错误假设或有偏总结混入持久化的抽象条目中，它会在后续决策时被检索激活并主导新轨迹生成，而被误导的新轨迹随后又成为下一轮「再抽象」的原料，把原始错误跨周期复制并无限延长寿命。为此提出 **Anti-Persistence（反持久化）** 记忆设计：**持久库只累积保存原始轨迹与真实执行结果，彻底禁止把推理规则/摘要等抽象物作为持久对象写库**；到了测试执行当前任务时，由一个自适应选择器根据先验结果判断是否需要指导，并**按需即时现成合成（synthesize on demand）任务专用提示，任务结束即刻丢弃**。跨多基准与多底座评测显示，Anti-Persistence 在留出集取得最高整体成功率的同时，反而拥有最低的平均 LLM 调用成本。

**与主题的关系**: 归属 [Agent/RSI](../) 方向 5「RSI 祛魅与防退化门控」，直指经验抽象记忆最致命的正反馈毒化链条，与 [Demystifying Autoresearch Harness](../../Harness/%5BArxiv%202611.28244%5D%20Demystifying-Autoresearch-Harness%20%28%E6%B8%AF%E7%A7%91%E5%A4%A7-NTU-NVIDIA%29/)（独立原始记录胜过滚动摘要，删旧胜过合并）、[Where Self-Evolving Memory Loses Gains](../%5BArxiv%202611.39847%5D%20Where-Self-Evolving-Memory-Loses-Gains%20%28%E4%B8%AD%E7%A7%91%E9%99%A2%29/) 共同确立「原始证据持久 + 抽象用后即焚 / 严格门控」的记忆铁律。

## 对我们的用处

- **分离「原始经验沉淀」与「抽象指导持久化」**：当没有绝对可靠的客观验证器把关时，不要把 Agent 自我归纳出的高层规则直接写死进全局常驻经验库/Prompt，否则错误抽象会持续污染未来轨迹；保留原始成败案例与验证结果，按需动态合成当前任务提示并在完成后释放。

## BibTeX

```bibtex
@article{wang2026more,
  title={More Memory, Worse Agents: Error Reproduction and Anti-Persistence in LLM Agents},
  author={Wang, Ruhan and Panaganti, Kishan and Zhou, Dongruo},
  journal={arXiv preprint arXiv:2610.27406},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
