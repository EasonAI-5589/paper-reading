# PyRUA-Dex: Learning Programmatic Policies for Dexterous Bimanual Manipulation with Coding Agents

- **论文**: PyRUA-Dex: Learning Programmatic Policies for Dexterous Bimanual Manipulation with Coding Agents
- **作者**: Feixiang Ruan、Guodong Lv、Kewei Zhang、Wenbo Huang 等
- **机构**: PKU DAGroup（周大权组）等
- **发表**: arXiv 预印本（2026-11-24）
- **arXiv / DOI**: [arXiv:2611.33144](https://arxiv.org/abs/2611.33144)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.33144`，见 [zotero/README.md](../../../zotero/README.md)）

PyRUA 系列的灵巧手分支：让编码 Agent 在**没有演示数据**的情况下，以程序化策略学会灵巧双手操作。分两个阶段：探索阶段多个 Agent 并行探索任务技能及其组合方式，由一个蒸馏 Agent 把成功尝试浓缩成任务库和一段程序；细化阶段在随机布局下迭代，提升鲁棒性与执行效率。仿真中 Bench2Dex 得分 `72.9`（SOTA），DexJoCo 全随机化下成功率 `81.0%`，两个基准都领先所有训练型策略；真机双 22-DoF 灵巧手学会弹钢琴、写书法等，从乐谱学一首新曲最快只要 30 分钟。

**与主题的关系**: 系列入口见 [PyRUA-Lean](../%5BArxiv%202610.01939%5D%20PyRUA-Lean%20%28%E5%8C%97%E5%A4%A7-NUS-NVIDIA%29%20%E2%AD%90/)。

## 对我们的用处

- **多 Agent 并行探索 + 蒸馏 Agent 收敛成单一程序**：可借鉴为「探索 → 蒸馏」两阶段的技能沉淀流程。

## BibTeX

```bibtex
@article{ruan2026pyruadex,
  title={PyRUA-Dex: Learning Programmatic Policies for Dexterous Bimanual Manipulation with Coding Agents},
  author={Ruan, Feixiang and Lv, Guodong and Zhang, Kewei and others},
  journal={arXiv preprint arXiv:2611.33144},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
