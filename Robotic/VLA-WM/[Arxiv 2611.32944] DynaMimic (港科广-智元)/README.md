# DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking

- **论文**: DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking
- **作者**: Chaoyue Xing、Linyi Huang、Yiting He、Yixuan Yin 等
- **机构**: HKUST (GZ) / AgiBot（智元）/ BIT 等
- **发表**: arXiv 预印本（2026-11-24）
- **arXiv / DOI**: [arXiv:2611.32944](https://arxiv.org/abs/2611.32944)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.32944`，见 [zotero/README.md](../../../zotero/README.md)）

**DynaMimic**：SuperMimic 的世界模型只隐式地从「当前状态 + 动作 → 下一状态」学习共享物理，可能没完全刻画底层物理过程，支撑切换附近的误差会在想象 rollout 中累积。DynaMimic 把共享物理**显式**写进状态预测：网络为每个候选支撑连杆预测接触力旋量和残差广义力，再用闭式的拉格朗日正向动力学算出下一状态。在 60 段完整 LAFAN1 动作上，平均关节位置误差（MPJPE）比 SuperMimic 低 18.6%；地形跟踪任务中给两者相同的局部高度图，也优于地形条件版本。

**与主题的关系**: [SuperMimic](../%5BArxiv%202610.28480%5D%20SuperMimic%20%28Berkeley%29%20%E2%AD%90/) 的物理先验增强版。

## 对我们的用处

- **神经网络只预测接触力与残差力，下一状态交给解析动力学**：给世界模型加物理结构、减少长 rollout 误差累积的做法，可迁移到我们的动作条件世界模型。

## BibTeX

```bibtex
@article{xing2026dynamimic,
  title={DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking},
  author={Xing, Chaoyue and Huang, Linyi and He, Yiting and others},
  journal={arXiv preprint arXiv:2611.32944},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
