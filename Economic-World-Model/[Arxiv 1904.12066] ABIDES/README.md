# ABIDES: Towards High-Fidelity Market Simulation for AI Research

- **论文**: ABIDES: Towards High-Fidelity Market Simulation for AI Research
- **作者**: David Byrd, Maria Hybinette, Tucker Hybinette Balch
- **机构**: Georgia Institute of Technology、J.P. Morgan AI Research
- **发表**: arXiv 预印本（2019-04-26）
- **arXiv / DOI**: [arXiv:1904.12066](https://arxiv.org/abs/1904.12066)
- **代码**: [jpmorganchase/abides-jpmc-public](https://github.com/jpmorganchase/abides-jpmc-public)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 1904.12066`）

提出面向金融 AI 研究的**离散事件市场仿真器（Agent-Based Interactive Discrete Event Simulation）**。系统仿照纳斯达克公开协议 ITCH 与 OUCH 构建消息驱动的限价订单簿（LOB）交易所，支持数万交易主体并行交互以及可配置的主体间与主体-交易所点对点网络延迟，并通过价格冲击建模实验验证其作为量化与做市 RL 训练环境的高保真度。

**与主题的关系**: 金融市场微观结构仿真（EWM **L1/L2 基础设施标杆**）的经典底座，确立了“真实撮合簿 + 延迟 + 价格冲击”的硬约束标准。

## 对我们的用处

- 为金融 EWM 提供“真实市场反作用力（market impact & order-book clearing）”的工程参考标准，避免 LLM 金融仿真退化成无撮合、无滑点的文字过家家。
- 离散事件异步调度机制可与高频/链上流动性池（AMM / 借贷清算）环境互补借鉴。

## BibTeX

```bibtex
@article{byrd2019abides,
  title={ABIDES: Towards High-Fidelity Market Simulation for AI Research},
  author={Byrd, David and Hybinette, Maria and Balch, Tucker Hybinette},
  journal={arXiv preprint arXiv:1904.12066},
  year={2019}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
