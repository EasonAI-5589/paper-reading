# XMimic-XSoma: XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute

- **论文**: XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute
- **作者**: Nico Bohlinger、Jan Peters
- **机构**: TU Darmstadt / Hessian.AI / DFKI（Jan Peters）
- **发表**: arXiv 预印本（2026-11-16）
- **arXiv / DOI**: [arXiv:2611.20452](https://arxiv.org/abs/2611.20452)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.20452`，见 [zotero/README.md](../../../zotero/README.md)）

TU Darmstadt（Jan Peters 组）的 **XMimic** 与 **XSoma**：在一分钟内学会人形动作跟踪和崎岖地形行走。两者都沿用 SuperMimic（学机器人世界模型，用短想象 rollout 的解析梯度优化策略）。已有实现用不上更大的 GPU，因为每次训练迭代都是一长串串行的小 GPU 操作；作者缩短这条链，并让每次迭代的各步在最多 4 张 GPU 上同时运行，用 JAX 编译整个训练循环（包括 MuJoCo Warp 仿真器）。行走任务中，XSoma 只把机器人动力学交给世界模型，其余（包括脚下地形高度）都精确计算，用 1 秒时域且不用 critic。4 张 H100 上，XMimic 用 0.86 分钟学会用 Unitree G1 跟踪全部 40 段 LAFAN1 片段，比单卡 BlinkMimic 快 3.7 倍；XSoma 用 0.77 分钟达到 Holosoma 测试为 FastSAC 设定的跟踪目标，比单卡 FastSAC 快 12.3 倍，环境步数只需其 1/8。

**与主题的关系**: [SuperMimic](../%5BArxiv%202610.28480%5D%20SuperMimic%20%28Berkeley%29%20%E2%AD%90/) 系目前最快的实现，对比基线见 [BlinkMimic](../%5BArxiv%202611.16422%5D%20BlinkMimic/)、[Holosoma-Tracker](../%5BArxiv%202611.40248%5D%20Holosoma-Tracker%20%28Amazon%20FAR%29%20%E2%AD%90/)。

## 对我们的用处

- **世界模型只学「学不会算的部分」（机器人动力学），其余精确计算**：混合解析 + 学习的世界模型设计原则，与我们给世界模型加物理先验的方向一致。

## BibTeX

```bibtex
@article{bohlinger2026xmimicxsoma,
  title={XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute},
  author={Bohlinger, Nico and Peters, Jan and others},
  journal={arXiv preprint arXiv:2611.20452},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
