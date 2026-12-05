# Muscle-Driven-WM: Fast Muscle-Driven Whole-Body Motion Tracking with a Differentiable World Model

- **论文**: Fast Muscle-Driven Whole-Body Motion Tracking with a Differentiable World Model
- **作者**: Kaibo He、Maciej Bakowicz、Shihe Zhou、Yusen Feng 等
- **机构**: Tsinghua（Yanan Sui）/ PKU 等
- **发表**: arXiv 预印本（2026-11-24）
- **arXiv / DOI**: [arXiv:2611.33460](https://arxiv.org/abs/2611.33460)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.33460`，见 [zotero/README.md](../../../zotero/README.md)）

用全身肌骨模型跟踪动作捕捉，意味着要在接触下协调数百块肌肉，现有控制器训练需要数小时到数天 GPU 时间，每次调参都很贵。作者把 SuperMimic 扩展到 MS-Human-700（700 块肌肉）和 MyoFullBody（354 块肌肉），并把 MuJoCo 的肌肉激活动力学放进世界模型。训练配方沿用为 Unitree G1 开发的加速手段，替换其中三项在肌肉上失效的设置，并新增四项：观测不含肌肉几何、数据采集与更新并发、让每个激励保持在 [0,1] 的 Beta 探索噪声、50 Hz 控制。单张 RTX 5090 上，MS-Human-700 用 6.3 分钟达到 SuperMimic 公开超参训 3.9 小时的留出回报（快 37 倍），20 分钟后跟踪误差低于对方训 10 小时的结果；MyoFullBody 无需重调快 34 倍。消融显示：策略学习率调高会让一半的运行停滞；截断高斯噪声会引入持续的肌肉共收缩，而 Beta 噪声能避免。

**与主题的关系**: [SuperMimic](../%5BArxiv%202610.28480%5D%20SuperMimic%20%28Berkeley%29%20%E2%AD%90/) 从机器人到肌骨人体的迁移。

## 对我们的用处

- **有界动作空间用 Beta 噪声替代截断高斯**：任何动作被限制在区间内的策略学习都适用的小技巧。

## BibTeX

```bibtex
@article{he2026muscledrivenwm,
  title={Fast Muscle-Driven Whole-Body Motion Tracking with a Differentiable World Model},
  author={He, Kaibo and Bakowicz, Maciej and Zhou, Shihe and others},
  journal={arXiv preprint arXiv:2611.33460},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
