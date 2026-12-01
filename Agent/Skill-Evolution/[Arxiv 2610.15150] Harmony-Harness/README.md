# Harmony Harness: Multi-Objective Self-Evolution of Agent Harnesses

- **论文**: Harmony Harness: Multi-Objective Self-Evolution of Agent Harnesses
- **作者**: Weichen Yu, Lesly Miculicich, Bhavana Dalvi Mishra, Jiefeng Chen, Shuo Li, Matt Fredrikson, Tomas Pfister, Long T. Le
- **机构**: Google Cloud AI Research、Google DeepMind 等
- **发表**: arXiv 预印本（2026-10-10）
- **arXiv / DOI**: [arXiv:2610.15150](https://arxiv.org/abs/2610.15150)
- **代码**: 未见公开官方仓库
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.15150`）

针对现有 Harness 自进化大多只优化单标量目标且把整套 Harness 当作单一整体演化的问题，Harmony Harness 将 Harness 演化建模为多目标分解演化问题，在无需手工设计仓库级结构多样性指标的情况下沿帕累托前沿维护多解；同时提出因子化演化算子，分别独立精炼「通用 Harness 机制」与「环境/基准特定适配」，在推理期再通过动态组合工作流拼装执行。在 SecRepoBench 与 BaxBench 上均一致超过强基线，绝对/相对增益均超 10%。

**与主题的关系**: Google 团队在 `RRSI` / `Harness²` 同系脉络下把 Harness 解耦为「通用机制 × 领域适配」并引入多目标帕累托分解的重要演进。

## 对我们的用处

- 「通用 Harness 机制 vs 环境特定适配」因子化分离演化 + 推理期动态组合，直接对应解决「演化出来的经验/补丁只粘在单个基准上、换环境就失效」的痛点。
- 多目标分解维护帕累托前沿的做法，无需复杂的手工代码多样性度量即可天然兼容正确率与 Token/延迟权衡。

## BibTeX

```bibtex
@article{yu2026harmony,
  title={Harmony Harness: Multi-Objective Self-Evolution of Agent Harnesses},
  author={Yu, Weichen and Miculicich, Lesly and Mishra, Bhavana Dalvi and Chen, Jiefeng and Li, Shuo and Fredrikson, Matt and Pfister, Tomas and Le, Long T.},
  journal={arXiv preprint arXiv:2610.15150},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
