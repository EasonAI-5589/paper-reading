# LLM Agents Do Not Replicate Human Market Traders: Evidence From Experimental Finance

- **论文**: LLM Agents Do Not Replicate Human Market Traders: Evidence From Experimental Finance
- **作者**: Thomas Henning, Siddhartha M. Ojha, Ross Spoon, Jiatong Han, Colin F. Camerer
- **机构**: California Institute of Technology (Caltech) 等
- **发表**: arXiv 预印本（2025-02-18）
- **arXiv / DOI**: [arXiv:2502.15800](https://arxiv.org/abs/2502.15800)
- **代码**: —
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2502.15800`）

行为经济学权威 Colin Camerer 团队基于经典实验金融资产市场范式（已知基本面价值、在人类被试中稳定诱发泡沫与崩盘），系统评测单模型同质市场（mono-agent）与多模型混战市场（battle royale）中的 LLM 交易行为。实证发现：**LLM 交易者普遍表现出高度「教科书理性（textbook-rational）」**，资产报价紧贴基本面、泡沫形成倾向极弱，且交易策略方差显著低于人类。作者据此警示，不能轻信纯 LLM 多智能体可直接替代人类复现金融市场动力学。

**与主题的关系**: EWM 领域极具分量的**负面实证与祛魅基准论文**，与 Park 等（`2411.10109`）“访谈仍消不掉经济博弈超理性”互为印证，直击当前 L3 LLM 市场仿真的头号硬伤。

## 对我们的用处

- 做任何金融/经济 EWM 论文时必引的强反例：用来界定问题动机（为什么不能只靠 Prompt 套壳 LLM 做市场仿真，而需要数据校准、非理性异质性或混合学习）。
- 其单模型 vs 混合模型“大逃杀”实验设计与策略方差度量，可直接纳入我们的市场仿真真实性验收测试。

## BibTeX

```bibtex
@article{henning2025llmtraders,
  title={LLM Agents Do Not Replicate Human Market Traders: Evidence From Experimental Finance},
  author={Henning, Thomas and Ojha, Siddhartha M. and Spoon, Ross and Han, Jiatong and Camerer, Colin F.},
  journal={arXiv preprint arXiv:2502.15800},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
