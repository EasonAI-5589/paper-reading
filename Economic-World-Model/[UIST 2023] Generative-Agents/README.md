# Generative Agents: Interactive Simulacra of Human Behavior

- **论文**: Generative Agents: Interactive Simulacra of Human Behavior
- **作者**: Joon Sung Park, Joseph C. O'Brien, Carrie J. Cai, Meredith Ringel Morris, Percy Liang, Michael S. Bernstein
- **机构**: Stanford University、Google Research
- **发表**: ACM UIST 2023（arXiv 2023-04-07）
- **arXiv / DOI**: [arXiv:2304.03442](https://arxiv.org/abs/2304.03442) | [DOI:10.1145/3586183.3606763](https://doi.org/10.1145/3586183.3606763)
- **代码**: [joonspk-research/generative_agents](https://github.com/joonspk-research/generative_agents)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2304.03442`）

提出「生成式智能体（Generative Agents）」架构，通过**记忆流（Memory Stream）—动态检索—高层反思（Reflection）—分层规划（Planning）**扩展大语言模型，在仿 *The Sims* 的 25 人小镇（Smallville）沙盒中模拟可信的日常作息与社会交互。仅注入“一位居民想办情人节派对”的单一初始设定，25 个智能体便能在两天内自发扩散邀请、结交新友并协调赴约；消融实验证实观察、规划与反思三模块均对行为可信度至关重要。

**与主题的关系**: LLM 多智能体社会仿真（「AI 小镇」）的开山奠基作；对应 EWM 能力阶梯的 **L3 起点**（具备自然语言记忆与推理的自治主体，环境规则静态固定、尚未引入硬预算与市场出清）。

## 对我们的用处

- 提供「记忆流 + 反思 + 规划」的经典个体认知骨架，是构建异质性经济主体时最常复用的起点模块。
- 对比对照价值明确：Smallville 缺少预算约束、会计清算和价格反馈，在 EWM 论文中适合作为说明“语言可信不等于经济机制闭合”的经典参照。

## BibTeX

```bibtex
@inproceedings{park2023generative,
  title={Generative Agents: Interactive Simulacra of Human Behavior},
  author={Park, Joon Sung and O'Brien, Joseph C. and Cai, Carrie J. and Morris, Meredith Ringel and Liang, Percy and Bernstein, Michael S.},
  booktitle={Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology (UIST '23)},
  year={2023},
  doi={10.1145/3586183.3606763}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
