# FinEvo: Ecological Market Games for Multi-Agent Financial Strategy Evolution

- **论文**: FinEvo: From Isolated Backtests to Ecological Market Games for Multi-Agent Financial Strategy Evolution
- **作者**: Mingxi Zou, Jiaxiang Chen, Aotian Luo, Jingyi Dai, Chi Zhang, Dongning Sun, Zenglin Xu
- **机构**: 复旦大学、鹏城实验室等（待通读核实精确署名单位）
- **发表**: arXiv 预印本（2026-02-01）
- **arXiv / DOI**: [arXiv:2602.00948](https://arxiv.org/abs/2602.00948)
- **代码**: —
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2602.00948`）

批判传统金融策略只在静态历史数据上做孤立回测、忽略策略间博弈与拥挤效应的缺陷，提出**生态市场博弈（Ecological Market Games）**框架 FinEvo。微观层整合规则、深度学习、RL 与 LLM 四类异质交易主体在共享市场中依据历史价格与实时新闻持续适应；群体层通过**选择（selection）、创新（innovation）与环境扰动（environmental perturbation）**三机制演化策略分布。实验在真实新闻流与外生冲击下表明，同一策略的主导、崩溃或结盟高度依赖对手盘生态——这些模式在静态回测中完全不可见。

**与主题的关系**: 连接金融策略评测与 **EWM L3/L4（有对手盘反击的生态化市场博弈）** 的 2026 前沿工作，与「策略必须在会反击的经济世界里评测」理念高度共振。

## 对我们的用处

- 提供“规则 + DL + RL + LLM 混合异质生态”的实验架构，避免纯 LLM 同质市场偏差，是金融交易 EWM 基准评测的强相关基线。
- “孤立回测 vs 生态博弈”的对比叙事，可直接用于论证金融/协议策略评测为何需要动态 EWM 沙盒。

## BibTeX

```bibtex
@article{zou2026finevo,
  title={FinEvo: From Isolated Backtests to Ecological Market Games for Multi-Agent Financial Strategy Evolution},
  author={Zou, Mingxi and Chen, Jiaxiang and Luo, Aotian and Dai, Jingyi and Zhang, Chi and Sun, Dongning and Xu, Zenglin},
  journal={arXiv preprint arXiv:2602.00948},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
