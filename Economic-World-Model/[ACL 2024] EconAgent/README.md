# EconAgent: LLM-Empowered Agents for Simulating Macroeconomic Activities

- **论文**: EconAgent: Large Language Model-Empowered Agents for Simulating Macroeconomic Activities
- **作者**: Nian Li, Chen Gao, Mingyu Li, Yong Li, Qingmin Liao
- **机构**: 清华大学
- **发表**: ACL 2024 Main Conference（arXiv 2023-10-16）
- **arXiv / DOI**: [arXiv:2310.10436](https://arxiv.org/abs/2310.10436)
- **代码**: [tsinghua-fib-lab/ACL24-EconAgent](https://github.com/tsinghua-fib-lab/ACL24-EconAgent)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2310.10436`）

将 LLM 智能体引入宏观经济基于主体建模（ABM），围绕劳动供给与消费决策构建多周期宏观经济仿真环境。通过**感知模块**刻画异质性主体的不同决策特征，并借助**记忆模块**让主体反思个人历史与宏观通胀/失业趋势。实验表明，相比传统固定规则或纯学习型主体，EconAgent 做出的微观工作与消费决策更贴近现实，并能在宏观层面自发涌现出更合理的经济规律（如菲利普斯曲线、奥肯定律等宏观特征）。

**与主题的关系**: LLM 驱动宏观经济仿真（EWM **L3**）的标志性顶会作，打通了“异质自然语言个体决策 → 多周期宏观统计规律涌现”的实验范式。

## 对我们的用处

- 提供一套简洁、开源、可复现的宏观经济 LLM-ABM 基线环境（劳动 + 消费 + 价格 + 税收闭环），非常适合做新算法对比基线。
- 可检验宏观指标涌现（通胀-失业权衡、产出-就业关系）作为 EWM 宏观一致性评测维度。

## BibTeX

```bibtex
@inproceedings{li2024econagent,
  title={EconAgent: Large Language Model-Empowered Agents for Simulating Macroeconomic Activities},
  author={Li, Nian and Gao, Chen and Li, Mingyu and Li, Yong and Liao, Qingmin},
  booktitle={Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024)},
  year={2024},
  url={https://arxiv.org/abs/2310.10436}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
