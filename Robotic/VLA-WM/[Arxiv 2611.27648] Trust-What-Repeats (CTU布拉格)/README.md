# Trust What Repeats: Capped World-Model Policy Gradients for Humanoid Motion Tracking

- **论文**: Trust What Repeats: Capped World-Model Policy Gradients for Humanoid Motion Tracking
- **作者**: Xuzhe Dang、Stefan Edelkamp
- **机构**: Czech Technical University in Prague 等（Stefan Edelkamp）
- **发表**: arXiv 预印本（2026-11-20）
- **arXiv / DOI**: [arXiv:2611.27648](https://arxiv.org/abs/2611.27648)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.27648`，见 [zotero/README.md](../../../zotero/README.md)）

通过学到的世界模型反传想象回报来训人形动作跟踪器很快，因为模型直接给出一阶策略梯度；作者追问这些梯度在仿真器里有多少是真的。在 Unitree G1 的 SuperMimic 跟踪器上：梯度最大的 0.5% 想象 rollout 贡献了 22% 的梯度范数总和，但同状态的第二次 rollout 和仿真器都不能证实它们；沿模型梯度移动动作时，梯度范数低于批中位数处仿真器兑现 96% 的预测回报变化，3–10 倍中位数处兑现 45%，30 倍以上只有 1%。因此作者**把每条 rollout 的动作梯度范数封顶在批中位数的 10 倍**，按预测梯度范数比例抽取想象起点以减少被裁掉的部分，并重置世界模型与 critic 预测回报最低的回合。在 223 小时动作上训练、在 353 段训练中无人表演过的动作上测试，归一化回报从 SuperMimic 的 0.948 升到 0.960，最差 1% 片段从 0.64 升到 0.75，失败片段减少。

**与主题的关系**: 与 [Taming-WM-Gradients](../%5BArxiv%202612.05318%5D%20Taming-WM-Gradients/) 同为 [SuperMimic](../%5BArxiv%202610.28480%5D%20SuperMimic%20%28Berkeley%29%20%E2%AD%90/) 梯度可信度研究，这篇给出了「大梯度不可信」的定量证据。

## 对我们的用处

- **世界模型给出的大梯度大多不能被真实仿真兑现**：任何用模型梯度做优化的方法都该加这种按批中位数封顶的保护。

## BibTeX

```bibtex
@article{dang2026trustwhatrepeats,
  title={Trust What Repeats: Capped World-Model Policy Gradients for Humanoid Motion Tracking},
  author={Dang, Xuzhe and Edelkamp, Stefan and others},
  journal={arXiv preprint arXiv:2611.27648},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
