# LLM Economist: Large Population Models and Mechanism Design in Multi-Agent Generative Simulacra

- **论文**: LLM Economist: Large Population Models and Mechanism Design in Multi-Agent Generative Simulacra
- **作者**: Seth Karten, Wenzhe Li, Zihan Ding, Samuel Kleiner, Yu Bai, Chi Jin
- **机构**: Princeton University 等
- **发表**: arXiv 预印本（2025-07-21）
- **arXiv / DOI**: [arXiv:2507.15815](https://arxiv.org/abs/2507.15815)
- **代码**: [sethkarten/LLM-Economist](https://github.com/sethkarten/LLM-Economist)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2507.15815`）

将 `AI Economist` 的双层机制设计完整升级为**纯自然语言驱动的层级生成式经济体**：底层为基于美国人口普查收入与人口分布采样构造的有限理性工人智能体（最多 100 名），通过上下文学习优化文本化效用函数以决定劳动供给；顶层规划者智能体采用**上下文强化学习（in-context RL）**提出锚定美国联邦税阶的分段线性边际税率表。实验表明，规划者能够收敛至接近 Stackelberg 均衡且社会总福利超越经典 Saez 解析解，引入周期性人格投票机制后在去中心化治理下进一步提升福利。

**与主题的关系**: 连接 `AI Economist`（双层 MARL）与 LLM 时代 **L5 内生制度设计**的代表作，把人群采样、效用优化与税制演化全部放进 LLM 闭环。

## 对我们的用处

- 展示了用上下文 RL（in-context RL）替代高成本双层梯度 MARL 做制度/政策搜索的可行路径，非常适合快速原型化制度演化实验。
- 其“人口普查分布采样 + 分段线性政策参数 + 周期投票治理”组合，适合迁移到数字城市或 DAO 协议治理机制设计。

## BibTeX

```bibtex
@article{karten2025llmeconomist,
  title={LLM Economist: Large Population Models and Mechanism Design in Multi-Agent Generative Simulacra},
  author={Karten, Seth and Li, Wenzhe and Ding, Zihan and Kleiner, Samuel and Bai, Yu and Jin, Chi},
  journal={arXiv preprint arXiv:2507.15815},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
