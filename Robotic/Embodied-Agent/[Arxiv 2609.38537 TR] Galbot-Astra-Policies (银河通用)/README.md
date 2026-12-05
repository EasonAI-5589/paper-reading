# Galbot-Astra-Policies: Systematically Exploring the Capabilities of GPT-6 Astra as Embodied Policies

- **论文**: Systematically Exploring the Capabilities of GPT-6 Astra as Embodied Policies
- **作者**: Galbot Team、Xuchuan Chen、Xiaoqian Cheng、Yu Deng 等
- **机构**: Galbot（银河通用）
- **发表**: 技术报告（TR）（2026-09-29）
- **arXiv / DOI**: [arXiv:2609.38537](https://arxiv.org/abs/2609.38537)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.38537`，见 [zotero/README.md](../../../zotero/README.md)）

银河通用对 GPT-6 Astra 作为通用具身策略的系统评测，覆盖六个领域，考察直接控制、与学习型策略协作和基于反馈的适应。夹爪操作：Astra 能修正任务目标并为后续策略执行准备接触条件，与 π0.5 混合控制在所评 RoboDojo 子集上成功率 48%；灵巧操作：混合控制在 10 次经验引导的 DexJoCo 试验中成功 50%，直接控制手内操作难以协调手指接触；移动操作：混合控制在所评 RoboCasa365 上 38.7%；导航：本地对比中领先，RxR 指令跟随 92%、HM3D 物体搜索 82%（但绕路多）；行走：稠密运动参考生成仍不可靠，单一障碍赛道五次尝试都没到终点；人形移动操作：HumanoidBench 30 个任务中 13 个超过基线。结论是「有用的任务决策」与「可靠的物理控制」之间仍有差距，延迟也是硬约束：50 个 RoboDojo 实例上，策略辅助和直接控制分别消耗 6.25 亿和 11.3 亿 token；30 秒行走需要 250 次调用、平均每次 39.86 秒（推理时物理暂停）。

**与主题的关系**: 与 [Astra-on-RoboDojo](../%5BArxiv%202609.24170%5D%20Astra-on-RoboDojo%20%28RoboDojo-%E6%B8%AF%E5%A4%A7-%E6%B8%85%E5%8D%8E%29/)、[Has-GPT-6-Astra-Embodied](../%5BArxiv%202610.22471%20TR%5D%20Has-GPT-6-Astra-Embodied%20%28%E5%95%86%E6%B1%A4%29%20%E2%AD%90/) 并列的三份 Astra 具身评测之一，本篇覆盖本体最广（含行走与人形）。

## 对我们的用处

- **按本体类型分别给出「能用 / 不能用」与 token、延迟账单**：评估「大模型直接控机器人」是否划算时最完整的成本数据。

## BibTeX

```bibtex
@article{galbot2026galbotastrapolic,
  title={Systematically Exploring the Capabilities of GPT-6 Astra as Embodied Policies},
  author={{Galbot Team} and Chen, Xuchuan and Cheng, Xiaoqian and others},
  journal={arXiv preprint arXiv:2609.38537},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
