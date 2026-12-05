# Taming-WM-Gradients: Taming First-Order Gradients in Differentiable World Models for Agile Humanoid Control

- **论文**: Taming First-Order Gradients in Differentiable World Models for Agile Humanoid Control
- **作者**: Han Yu、Yubiao Ma
- **机构**: 未在论文首页披露（Han Yu、Yubiao Ma）
- **发表**: arXiv 预印本（2026-12-03）
- **arXiv / DOI**: [arXiv:2612.05318](https://arxiv.org/abs/2612.05318)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2612.05318`，见 [zotero/README.md](../../../zotero/README.md)）

可微世界模型控制只靠穿过想象动力学的一阶路径梯度学习。SuperMimic 能快速做全身跟踪，但扩展到敏捷技能时暴露出三类相互耦合的梯度失真：① 路径 rollout 梯度被短时域截断、被接触尖峰污染；② 终端价值导数只受标量回归约束，生存与跟踪两种时间尺度混在一起，且偏离刚体物理；③ 梯度支撑与硬切换和模型误差错位。作者提出统一的梯度保真算法同时处理三者：**中位数封顶的长时域反传 + 余弦退火**、基于真实轨迹并做单次 Sobolev 导数对齐的**分解式生存-跟踪 critic**、以及由逐渐消失的残差逆动力学先验引导的**误差感知优先 rollout**。在 29 自由度 Unitree G1（440 个动作）上三个种子：在广义坐标和最大坐标下分别以少 2.7 倍和 3.1 倍的 GPU 小时达到 SuperMimic 的收敛精度，无需重调，最终运动学误差降低 23–34%。

**与主题的关系**: 与 [Trust-What-Repeats](../%5BArxiv%202611.27648%5D%20Trust-What-Repeats%20%28CTU%E5%B8%83%E6%8B%89%E6%A0%BC%29/) 都在处理 [SuperMimic](../%5BArxiv%202610.28480%5D%20SuperMimic%20%28Berkeley%29%20%E2%AD%90/) 的梯度可信度问题。

## 对我们的用处

- **一阶梯度的三类失真诊断清单**：我们若用世界模型的可微 rollout 训策略，可直接按这三项排查梯度问题。

## BibTeX

```bibtex
@article{yu2026tamingwmgradient,
  title={Taming First-Order Gradients in Differentiable World Models for Agile Humanoid Control},
  author={Yu, Han and Ma, Yubiao and others},
  journal={arXiv preprint arXiv:2612.05318},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
