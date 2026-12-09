# Meituan-Robotics-0: A Vision-Language-Action Foundation Model for Desktop Manipulation

- **论文**: Meituan-Robotics-0: A Vision-Language-Action Foundation Model for Desktop Manipulation
- **作者**: Meituan Robotics Team、Caicheng Wang、Chen Zhao、Chengpeng Jin 等
- **机构**: Meituan Robotics
- **发表**: 技术报告（TR）（2026-11-05）
- **arXiv / DOI**: [arXiv:2611.08577](https://arxiv.org/abs/2611.08577)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.08577`，见 [zotero/README.md](../../../zotero/README.md)）

美团的桌面操作 VLA 基础模型兼具身 Agent 系统 **MR0**：数据为 1.47 亿条视觉-语言样本加 15,060 小时、覆盖 12 种本体的精选机器人轨迹。三阶段训练：离散动作 token 预训练对齐多模态表示与机器人行为 → flow matching 中训练把先验迁到连续跨本体控制 → 真实世界后训练。提出 **Rollback**：把被替换的策略片段与人类纠正配对，为 CFG-DAgger 同时提供正负监督，不需要价值学习或优势标注。统一末端接口支持异构本体，异步动作块合并在推理延迟波动时保持执行平滑；**事件驱动的 Agent** 维护持久任务事件，在进度或可行性变化时重新评估计划，支持跨任务检索和有条件的任务恢复。RoboTwin 2.0 成功率 93.6%，RoboDojo VLA 赛道第 5（官方榜 21.7%）；同等 HG-DAgger 后训练下三个真机任务平均优于 π0.5，网线插入任务 70% 成功。

**与主题的关系**: VLA + 事件驱动 Agent 的工业系统；异步动作块合并与 [VLA-RTC](../../VLA-RTC/) 主题相关。

## 对我们的用处

- **Rollback 正负监督的 CFG-DAgger + RoboTwin 2.0 93.6%**：VLA 后训练里利用人类纠正数据的新做法，RoboTwin 数字可直接对照我们的闭环评测。

## BibTeX

```bibtex
@article{meituan2026meituanrobotics0,
  title={Meituan-Robotics-0: A Vision-Language-Action Foundation Model for Desktop Manipulation},
  author={{Meituan Robotics Team}},
  journal={arXiv preprint arXiv:2611.08577},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
