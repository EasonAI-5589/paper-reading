# SIM: Self-Improvement Memory Enables Continual Recursive Self-Improvement

- **论文**: Self-Improvement Memory Enables Continual Recursive Self-Improvement
- **作者**: Xin Yu, Fei Xia, Jiaqi Pan, Youbao Tang, Chengzhi Liu, Adams Yu, Sicong Jiang, Yanfei Chen, Lingzhou Xue, Ting Yu
- **发表**: arXiv 预印本（v1 2026-11-13，v2 2026-11-29，Google Cloud AI、Google DeepMind 等）
- **arXiv / DOI**: [arXiv:2611.18856](https://arxiv.org/abs/2611.18856)
- **代码**: 待核实官方仓库链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.18856`）

SIM 指出固定设置下进化出来的 Harness 在换基座模型或换基准后往往出现负迁移（直接搬用可能比初始 Harness 低 0.60–5.48 分）。论文提出维护一份按根因组织的结构化「自改进记忆（Self-Improvement Memory, SIM）」，记录每次被选中改动的具体修改、理由、预期、实测修好与未修好的题及证据出处；当模型或任务切换后，带着旧 Harness 和完整 SIM 继续演化（允许保留、修改或删去继承改动）。在跨数据集 6 组与跨模型 4 组实验中，完整 SIM 全部取得最高最终分，比只带 Harness 高 2.43–11.33 分。

**与主题的关系**: 解决「基座模型迭代或跨任务迁移时如何延续自进化成果」的最新代表作，把单纯保存最终产物升级为保存「按根因归档的演化因果账本」。

## 对我们的用处

- 强烈印证了「跨模型换代时旧 Harness/Skill 可能失效甚至负优化」的规律；把每次 Skill 迭代的**根因、修改理由、预期与实测证据**结构化沉淀下来，远比只留一份最终版指令更具迁移价值。
- 值得结合 `RRSI` 进一步补充「被拒绝的失败候选记录」（SIM 原版只记录被选中的改动）。

## BibTeX

```bibtex
@article{yu2026sim,
  title={Self-Improvement Memory Enables Continual Recursive Self-Improvement},
  author={Yu, Xin and Xia, Fei and Pan, Jiaqi and Tang, Youbao and Liu, Chengzhi and Yu, Adams and Jiang, Sicong and Chen, Yanfei and Xue, Lingzhou and Yu, Ting},
  journal={arXiv preprint arXiv:2611.18856},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
