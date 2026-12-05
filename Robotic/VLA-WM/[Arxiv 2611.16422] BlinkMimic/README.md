# BlinkMimic: Training a Humanoid Motion Tracker in Minutes on a Single GPU

- **论文**: BlinkMimic: Training a Humanoid Motion Tracker in Minutes on a Single GPU
- **作者**: Fuyi Chen
- **机构**: 独立作者（Fuyi Chen），论文首页未列机构
- **发表**: arXiv 预印本（2026-11-12）
- **arXiv / DOI**: [arXiv:2611.16422](https://arxiv.org/abs/2611.16422)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.16422`，见 [zotero/README.md](../../../zotero/README.md)）

**BlinkMimic** 训练配方：在 SuperMimic（通过并行仿真学到的世界模型反传训练策略）与 InstantTrack（Muon 更新、围绕参考动作的残差策略、平均化的部署策略）的基础上进一步提速。仿真 Unitree G1 上，单张 RTX 4090 用 **3.4 分钟**为全部 40 段 LAFAN1 片段训出一个策略（以连续三个检查点归一化回报 ≥0.82 且无失败片段为准，三种子平均）。作者把训练时间拆成每次迭代的代价、拟合动作所需迭代数、消除最后失败所需迭代数三项，并把每个组件（继承的或新增的）归到其中一项。新增组件包括：训练推进后下降的步长、由部署条件下部署策略的失败来引导的重置、整轮迭代的 GPU graph capture；三种子的逐项留一消融说明了各组件影响哪一项。

**与主题的关系**: [SuperMimic](../%5BArxiv%202610.28480%5D%20SuperMimic%20%28Berkeley%29%20%E2%AD%90/) 系的工程提速线，后续 [XMimic-XSoma](../%5BArxiv%202611.20452%5D%20XMimic-XSoma%20%28TU%20Darmstadt%29/) 再快 3.7 倍。

## 对我们的用处

- **把训练时间拆成「单步代价 × 拟合步数 × 收尾步数」再逐项归因**：做训练提速类工作时清晰的分析框架。

## BibTeX

```bibtex
@article{chen2026blinkmimic,
  title={BlinkMimic: Training a Humanoid Motion Tracker in Minutes on a Single GPU},
  author={Chen, Fuyi and others},
  journal={arXiv preprint arXiv:2611.16422},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
