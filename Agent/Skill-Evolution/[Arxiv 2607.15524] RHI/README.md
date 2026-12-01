# RHI: Recursive Harness Self-Improvement

- **论文**: Recursive Harness Self-Improvement
- **作者**: Hyunin Lee, Jinglue Xu, Jeffrey Seely, Donghyun Lee, Matei Zaharia, Yujin Tang
- **机构**: Sakana AI、UC Berkeley
- **发表**: arXiv 预印本（2026-07-17）
- **arXiv / DOI**: [arXiv:2607.15524](https://arxiv.org/abs/2607.15524)
- **代码**: 待核实官方仓库链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.15524`）

在「模型—Harness 协同进化」范式下，Harness 不仅是推理期脚手架，更是决定未来训练轨迹质量的数据生成器。RHI 将用户构建的 Harness 表示为 Prompt 级的 Agent 循环规范，利用其自身修订历史上的成对反馈进行轻量级迭代精炼（仅需很少轮更新）。在覆盖量化金融、机器人与药学的 30 个合成机器学习研究任务上，几轮 RHI 即可让低推理强度（low-reasoning-effort）Agent 的性能上限反超满推理强度（maximum-reasoning-effort）设置，同时将推理成本最高降低 60%。消融表明增益主要源于更高效的智能体间信息流与任务定制上下文管理，而非更长的推理链。

**与主题的关系**: Sakana AI 与 UC Berkeley 联合提出的轻量级「低推理强度模型 + 递归 Harness 自改进」范式，兼顾效果上限与推理成本。

## 对我们的用处

- 实证了「优化任务定制的上下文流与多角色信息交接」往往比单纯拉高模型 `reasoning_effort` 更划算（省 60% 推理成本且上限更高）。
- 提出了与后续 `MASS` 呼应的核心视角：把 Harness 优化后的高质量轨迹视作模型协同进化的数据飞轮前半程。

## BibTeX

```bibtex
@article{lee2026rhi,
  title={Recursive Harness Self-Improvement},
  author={Lee, Hyunin and Xu, Jinglue and Seely, Jeffrey and Lee, Donghyun and Zaharia, Matei and Tang, Yujin},
  journal={arXiv preprint arXiv:2607.15524},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
