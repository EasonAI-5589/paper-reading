# The AI Economist: Optimal Economic Policy Design via Two-level Deep RL

- **论文**: The AI Economist: Taxation policy design via two-level deep multiagent reinforcement learning
- **作者**: Stephan Zheng, Alexander Trott, Sunil Srinivasa, David C. Parkes, Richard Socher
- **机构**: Salesforce Research、Harvard University
- **发表**: Science Advances 2022（arXiv:2004.13332 / 扩展版 arXiv:2108.02755）
- **arXiv / DOI**: [DOI:10.1126/sciadv.abk2607](https://doi.org/10.1126/sciadv.abk2607) | [arXiv:2108.02755](https://arxiv.org/abs/2108.02755)
- **代码**: [salesforce/ai-economist](https://github.com/salesforce/ai-economist)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2108.02755`）

提出**双层多智能体深度强化学习（Two-level Deep MARL）**经济政策设计框架：内层为在采集-交易-建造经济体中追求自身效用的理性工人智能体，外层为通过调节税率优化社会福利（效率与公平权衡）的社会规划者智能体，双方在动态非平稳环境中协同适应。在单步理论经济体中可复现经典最优税收解；在复杂动态经济体中，即便工人自发涌现出**避税套利（tax-gaming）策略**，AI 规划者学出的非线性税制仍在功利福利与平等-生产率前沿上显著优于自由市场、Saez 理论公式与美国联邦税率基线。

**与主题的关系**: EWM 能力阶梯中 **L5（内生制度/机制与智能体双层共演化）** 的里程碑奠基作，首次证明了「规则设计者与被监管主体共同演化」的可计算路径。

## 对我们的用处

- “底层套利者 + 顶层规则制定者”的双层 Stackelberg 博弈范式，是设计协议风控、财政政策或平台机制演化 EWM 的核心理论蓝本。
- 论文对内层涌现避税套利（tax-gaming）的分析，说明必须把“策略性钻规则空子”纳入 EWM 的压力测试指标。

## BibTeX

```bibtex
@article{zheng2022ai,
  title={The AI Economist: Taxation policy design via two-level deep multiagent reinforcement learning},
  author={Zheng, Stephan and Trott, Alexander and Srinivasa, Sunil and Parkes, David C. and Socher, Richard},
  journal={Science Advances},
  volume={8},
  number={18},
  pages={eabk2607},
  year={2022},
  doi={10.1126/sciadv.abk2607}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
