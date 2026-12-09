# SOLVE: Sparse, Ordered Keyposes Make LLM Agents Versatile and Efficient Robot Manipulator

- **论文**: SOLVE: Sparse, Ordered Keyposes Make LLM Agents Versatile and Efficient Robot Manipulator
- **作者**: Xiang Li、Hongyu Zhou、Ya-Li Li、Tao Li 等
- **机构**: Tsinghua EE / NVIDIA
- **发表**: arXiv 预印本（2026-11-25）
- **arXiv / DOI**: [arXiv:2611.34750](https://arxiv.org/abs/2611.34750)
- **代码 / 项目页**: [https://serenos.github.io/solve-website](https://serenos.github.io/solve-website)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.34750`，见 [zotero/README.md](../../../zotero/README.md)）

清华电子系与 NVIDIA 的免训练 Agent 策略：多模态 LLM 每次调用写出一段**稀疏、有序的 6-DoF 末端关键位姿**，观察结果后再写下一段，中间由运动规划器插值；关键位姿的数量和间距由 Agent 自己决定，兼顾快速长程移动与精细操作（DROID 的大部分演示都能压成少数几个关键位姿）。关键位姿靠多视角三角化、双目或单目深度这类含噪的稀疏深度查询来落地，并从执行反馈中反思、每个任务蒸馏几条规则。RoboDojo `74.5%`、RoboLab `84.5%`，平均每回合只花 `$1.7`，比稠密控制的 Agent 策略便宜 12 倍；真机 16 个零样本任务成功率 `88%`（75/85）。官方榜 SOLVE 条目为 `79.5%`（第 4）。

**与主题的关系**: 从「动作粒度」切入的 RUA 设计，可与 [HexaShell](../%5BArxiv%202610.23479%5D%20HexaShell%20%28HexaFuture%29%20%E2%AD%90/)（写工具）、[PyRUA-Lean](../%5BArxiv%202610.01939%5D%20PyRUA-Lean%20%28%E5%8C%97%E5%A4%A7-NUS-NVIDIA%29%20%E2%AD%90/)（写代码 cell）对照。

## 对我们的用处

- **稀疏关键位姿 + 运动规划插值**：给 VLA 方向的动作分块与动作表示设计提供「少而准」的参照，可与 [VLA-RTC](../../VLA-RTC/) 主题对读。

## BibTeX

```bibtex
@article{li2026solve,
  title={SOLVE: Sparse, Ordered Keyposes Make LLM Agents Versatile and Efficient Robot Manipulator},
  author={Li, Xiang and Zhou, Hongyu and Li, Ya-Li and others},
  journal={arXiv preprint arXiv:2611.34750},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
