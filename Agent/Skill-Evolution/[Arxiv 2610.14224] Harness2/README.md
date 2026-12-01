# Harness²: Recursive Agent Harnessing for an Open World

- **论文**: Harness^2: Recursive Agent Harnessing for an Open World
- **作者**: Ruiyao Xu, Yanfei Chen, Zhongying CuiZhu, Bhavana Dalvi Mishra, Yifei Ming, Han Yu, Rujun Han, Chen-Yu Lee, Tomas Pfister
- **发表**: arXiv 预印本（2026-10-09，Northwestern University、Google Cloud AI Research）
- **arXiv / DOI**: [arXiv:2610.14224](https://arxiv.org/abs/2610.14224)
- **代码**: 待核实官方仓库链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.14224`）

Harness² 面向「开放世界专业交付任务上线后没有判分器、评分细则在评测方手里」的场景，提出无判分器的在线逐题自进化闭环：每道题先执行一次参照运行，再由提议者并行产出通用流程候选与领域知识候选各试跑一遍，合成者对照行为差异逐处合并新 Harness 重做交付，反思者将采纳的 Harness 与经验写入经验库供后续题目及跨基准复用（全程屏蔽外部真实分数与细则）。在三个专业交付基准上，k=1 时四种配置全线提升（最高 +11.5 分 / +11.8 个百分点），并在多数配置下超过 ReasoningBank 与 Meta-Harness。

**与主题的关系**: 「无判分器 + 在线测试题流边做边改」路线的代表作，与 `Meta-Harness` / `RRSI` 等离线有评分器进化形成鲜明互补。

## 对我们的用处

- 「通用流程候选 vs 领域知识候选」双轨提议 + 跨题经验库复用思路，适合迁移到缺乏即时自动判分器的复杂专业交付与科研分析工作流。
- 需警惕其已知缺陷：行为对比只能看出行为变了、不能保证交付物更对（论文列出 9 个改完反而掉分的案例），且主表缺少同等算力的 Best-of-k 对照。

## BibTeX

```bibtex
@article{xu2026harness2,
  title={Harness$^2$: Recursive Agent Harnessing for an Open World},
  author={Xu, Ruiyao and Chen, Yanfei and CuiZhu, Zhongying and Mishra, Bhavana Dalvi and Ming, Yifei and Yu, Han and Han, Rujun and Lee, Chen-Yu and Pfister, Tomas},
  journal={arXiv preprint arXiv:2610.14224},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
