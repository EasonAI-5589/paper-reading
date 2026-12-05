# SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model

- **论文**: SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model
- **作者**: Qiayuan Liao、Yiyang Shao、Junfeng Long、Kevin Zakka 等
- **机构**: UC Berkeley（Koushil Sreenath、Pieter Abbeel、Roberto Horowitz）
- **发表**: arXiv 预印本（2026-10-20）
- **arXiv / DOI**: [arXiv:2610.28480](https://arxiv.org/abs/2610.28480)
- **代码 / 项目页**: [https://supermimic.github.io](https://supermimic.github.io)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.28480`，见 [zotero/README.md](../../../zotero/README.md)）

UC Berkeley 的 **SuperMimic**：跟踪大规模人体动作数据集已成为通用、富表现力的人形全身控制的主流路线，但扩展到大量动作代价很高——现有管线用无模型 RL，要么把逐动作专家有损蒸馏合并，要么靠集群级算力硬训单一策略。SuperMimic 用**一个可微世界模型**学习所有动作共享的动力学（从标准刚体仿真器的转移日志中拟合），世界模型与跟踪策略在同一循环里共同训练，策略通过在**短的想象 rollout 上做时间反向传播（BPTT）**拿到解析梯度。单卡 3 小时就超过 SOTA 动作跟踪基线（128 卡训 7 天）的回报，GPU 小时减少 1000 倍以上；129,514 个基准动作中只失败 25 个（基线 179 个）；两卡 9.8 小时后零失败。动作数据从 1 小时扩到 264 小时，世界模型预测误差保持稳定，达到目标回报所需 GPU 小时增长缓慢；策略可迁移到真机 Unitree G1，完成多样的杂技动作。

**与主题的关系**: 引发「可微世界模型训人形控制」一波后续：[DynaMimic](../%5BArxiv%202611.32944%5D%20DynaMimic%20%28%E6%B8%AF%E7%A7%91%E5%B9%BF-%E6%99%BA%E5%85%83%29/)、[Taming-WM-Gradients](../%5BArxiv%202612.05318%5D%20Taming-WM-Gradients/)、[Trust-What-Repeats](../%5BArxiv%202611.27648%5D%20Trust-What-Repeats%20%28CTU%E5%B8%83%E6%8B%89%E6%A0%BC%29/)、[Muscle-Driven-WM](../%5BArxiv%202611.33460%5D%20Muscle-Driven-WM%20%28%E6%B8%85%E5%8D%8E%29/)、[BlinkMimic](../%5BArxiv%202611.16422%5D%20BlinkMimic/)、[XMimic-XSoma](../%5BArxiv%202611.20452%5D%20XMimic-XSoma%20%28TU%20Darmstadt%29/)、[Holosoma-Tracker](../%5BArxiv%202611.40248%5D%20Holosoma-Tracker%20%28Amazon%20FAR%29%20%E2%AD%90/)。

## 对我们的用处

- **世界模型不只用来「想象数据」，而是直接提供解析策略梯度**：给世界模型方向提供「WM 当可微仿真器训策略」的强证据（1000× 省算力），与我们「WM 生成视频供策略用」的路线形成对照。

## BibTeX

```bibtex
@article{liao2026supermimic,
  title={SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author={Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and others},
  journal={arXiv preprint arXiv:2610.28480},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
