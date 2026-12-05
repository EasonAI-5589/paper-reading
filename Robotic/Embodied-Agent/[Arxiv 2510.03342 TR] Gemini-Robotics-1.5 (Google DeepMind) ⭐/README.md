# Gemini Robotics 1.5: Pushing the Frontier of Generalist Robots with Advanced Embodied Reasoning, Thinking, and Motion Transfer

- **论文**: Gemini Robotics 1.5: Pushing the Frontier of Generalist Robots with Advanced Embodied Reasoning, Thinking, and Motion Transfer
- **作者**: Gemini Robotics Team、Abbas Abdolmaleki、Saminda Abeyruwan、Joshua Ainslie 等
- **机构**: Google DeepMind
- **发表**: 技术报告（TR）（2025-10-02）
- **arXiv / DOI**: [arXiv:2510.03342](https://arxiv.org/abs/2510.03342)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2510.03342`，见 [zotero/README.md](../../../zotero/README.md)）

Google DeepMind 新一代机器人模型家族的技术报告：多本体 VLA `Gemini Robotics 1.5` 与具身推理模型 `Gemini Robotics-ER 1.5`。三点创新：① 新架构 + **Motion Transfer（MT）**，让 VLA 从异构多本体数据中学习并跨本体迁移动作；② VLA **把多层级自然语言内部推理与动作交错输出**（先想再动），显著提升多步任务分解能力与可解释性；③ ER 1.5 在视觉/空间理解、任务规划与**进度估计**等具身推理能力上刷新 SOTA。两者组合成「**ER 编排 + VLA 执行**」的物理 Agent 雏形。

**与主题的关系**: 本目录「具身 Agent 底座」的参照系：[Embodied-R1.5](../%5BArxiv%202606.11324%5D%20Embodied-R1.5%20%28%E5%A4%A9%E5%A4%A7-%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)、[Robix](../%5BArxiv%202509.01106%20TR%5D%20Robix%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) 等后续工作都把 Gemini Robotics-ER 1.5 当对比基线。

## 对我们的用处

- **高层具身推理模型编排 + 低层 VLA 执行的双层分工**：给 VLA + 世界模型策略方向设计「规划 / 进度估计 → 动作执行」接口时的标准参照。

## BibTeX

```bibtex
@article{gemini2025geminirobotics15,
  title={Gemini Robotics 1.5: Pushing the Frontier of Generalist Robots with Advanced Embodied Reasoning, Thinking, and Motion Transfer},
  author={{Gemini Robotics Team}},
  journal={arXiv preprint arXiv:2510.03342},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
