# Holosoma-Tracker: Open, Reproducible, and Deployable Humanoid Whole-body Tracking

- **论文**: Holosoma-Tracker: Open, Reproducible, and Deployable Humanoid Whole-body Tracking
- **作者**: Jinkun Cao、Shibo Zhao、Adam Setapen、Guanya Shi 等
- **机构**: Amazon FAR（Frontier AI & Robotics；Pieter Abbeel、Rocky Duan、Guanya Shi、Karen Liu、Carmelo Sferrazza）
- **发表**: arXiv 预印本（2026-11-30）
- **arXiv / DOI**: [arXiv:2611.40248](https://arxiv.org/abs/2611.40248)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.40248`，见 [zotero/README.md](../../../zotero/README.md)）

Amazon FAR 发布的 **Holosoma-Tracker**：面向 Unitree G1 的开放、可复现、可部署的全身动作跟踪器（跟踪器把人体动作转成人形机器人指令，已是遥操作和数据采集的核心工具）。**开放**：只用公开动作数据训练（5 个数据集约 850 小时），代码、检查点与评测协议全部发布；**可复现**：用一个固定协议在相同条件下评测自己的跟踪器和 9 个已发布基线；**可部署**：在真机上评测，包括动作捕捉下和跨操作者、跨任务的遥操作研究。本地版 `Holosoma-Local` 支持高吞吐遥操作，在测试任务上成功率高；全局版 `Holosoma-Global` 额外观测机器人的世界位姿，在真机上把本地跟踪器的根节点漂移在动捕下降低约 10 倍、在激光-惯性里程计下降低约 5 倍。训练配方通用：既能用 PPO，也能用离策略的 FastSAC 和基于世界模型的 SuperMimic。

**与主题的关系**: 人形跟踪的开源统一评测基线，并把 [SuperMimic](../%5BArxiv%202610.28480%5D%20SuperMimic%20%28Berkeley%29%20%E2%AD%90/) 纳入同一训练配方比较。

## 对我们的用处

- **一个固定协议评测 9 个基线 + 全开源**：给人形 / 动作控制方向做公平对比的现成基线与协议。

## BibTeX

```bibtex
@article{cao2026holosomatracker,
  title={Holosoma-Tracker: Open, Reproducible, and Deployable Humanoid Whole-body Tracking},
  author={Cao, Jinkun and Zhao, Shibo and Setapen, Adam and others},
  journal={arXiv preprint arXiv:2611.40248},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
