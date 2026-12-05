# Xiaomi-Robotics-1: Scaling Vision-Language-Action Models with over 100K Hours of Real-World Trajectories

- **论文**: Xiaomi-Robotics-1: Scaling Vision-Language-Action Models with over 100K Hours of Real-World Trajectories
- **作者**: Xiaomi Robotics Team、Jun Guo、Piaopiao Jin、Jason Li 等
- **机构**: Xiaomi Robotics
- **发表**: 技术报告（TR）（2026-07-16）
- **arXiv / DOI**: [arXiv:2607.15330](https://arxiv.org/abs/2607.15330)
- **代码 / 项目页**: [https://robotics.xiaomi.com/xiaomi-robotics-1.html](https://robotics.xiaomi.com/xiaomi-robotics-1.html)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.15330`，见 [zotero/README.md](../../../zotero/README.md)）

小米的基础 VLA 模型（HF 69 赞）：开箱即可在未见环境中按多样语言指令完成移动操作，并能用很少的微调数据适配新的下游任务。两阶段训练：预训练用 UMI 设备采集的**超过 10 万小时真实操作轨迹**，并开发可扩展的自动标注管线，用描述场景状态转移的自然语言给轨迹片段打标签，为动作学习提供丰富精确的条件；后训练把能力对齐到具体机器人本体和人类常用的命令式指令。预训练随数据规模和模型尺寸稳定提升，且这种 scaling 直接传到后训练：预训练越强，未见环境中的真机开箱表现越好。RoboCasa365 成功率 57.6%（此前最佳 46.6%）；RoboDojo 平均 20.07 分（此前 SOTA 13.07），官方榜 VLA 条目成功率 20.1%。

**与主题的关系**: 大厂 VLA 预训练 scaling 的代表；具身 Agent 路线在同一榜单上的对比见 [RoboDojo](../../Embodied-Agent/%5BArxiv%202607.04434%5D%20RoboDojo%20%28%E6%B8%AF%E5%A4%A7-Berkeley-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/)。

## 对我们的用处

- **10 万小时 UMI 数据 + 「场景状态转移」自动语言标注**：给 VLA 预训练数据的语言标注方式提供参照（标状态变化而不是标动作）。

## BibTeX

```bibtex
@article{xiaomi2026xiaomirobotics1,
  title={Xiaomi-Robotics-1: Scaling Vision-Language-Action Models with over 100K Hours of Real-World Trajectories},
  author={{Xiaomi Robotics Team}},
  journal={arXiv preprint arXiv:2607.15330},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
