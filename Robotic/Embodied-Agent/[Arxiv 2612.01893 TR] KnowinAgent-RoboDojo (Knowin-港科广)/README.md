# KnowinAgent-RoboDojo: KnowinAgent-for-RoboDojo Technical Report

- **论文**: KnowinAgent-for-RoboDojo Technical Report
- **作者**: Chunyang Zhang、Chenxu Wang、Yehang Zhang、Haojian Huang 等
- **机构**: Knowin AI / HKUST (GZ) 团队（作者与 Embodied Agent Arena 重合）
- **发表**: 技术报告（TR）（2026-12-01）
- **arXiv / DOI**: [arXiv:2612.01893](https://arxiv.org/abs/2612.01893)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2612.01893`，见 [zotero/README.md](../../../zotero/README.md)）

Knowin 团队面向双臂操作的具身 Agent Harness `KARD`：固定 VLM，不用演示也不更新权重。编码 Agent 通过带即时结果检查的短 Python 程序控制两条机械臂，把精细的接触对准交给一个受明确步数和运动限制约束的本地 Agent。计分练习阶段，Agent 在交互中修改指令和 Python 辅助函数；跨轮复查会删掉场景专属的坐标与角度，再冻结技能用于测试。测试时用主动腕部视角和标定 3D 工具只从 RGB 估计物体位姿，并用阶段预算和回零检查约束恢复过程。本地评测 270 个 RoboDojo 回合（54 个任务变体）：RSI 版 KARD + GPT-6 Astra 平均 87.60 分（成功率 82.8%），中位数只需两次练习，12 个随机化变体中 11 个可直接复用标准布局技能；不用演示在 10 个 RoboTwin 2.0 任务上平均成功率 95.0%，还把开放权重 Qwen3.8-Flash-Next 在 RoboDojo 上从 31.4 提到 36.8。注意：结果为本地评测，非官方榜提交，且早于 RoboDojo 2026-11-14 Agent 赛道规则更新。

**与主题的关系**: 与 [Embodied-Agent-Arena](../%5BArxiv%202610.00854%5D%20Embodied-Agent-Arena%20%28%E6%B8%AF%E7%A7%91%E5%B9%BF-%E6%B8%AF%E4%B8%AD%E6%96%87%29/)、[WorldLines](../%5BArxiv%202606.18847%5D%20WorldLines%20%28%E6%B8%AF%E7%A7%91%E5%B9%BF-%E6%B8%AF%E7%A7%91%E5%A4%A7%29/) 同一团队；跨轮复查删除场景专属坐标的做法，正是对 [RSIJudge-Criteria-Exposure](../%5BArxiv%202611.08318%5D%20RSIJudge-Criteria-Exposure%20%28%E5%8C%97%E5%A4%A7%29/) 所指过拟合问题的一种防护。

## 对我们的用处

- **冻结技能前删掉场景专属坐标与角度**：做技能沉淀时防止「背答案」的具体手段，可写进我们的 Skill 演化规则；RoboTwin 2.0 的 95% 可作为闭环评测参照。

## BibTeX

```bibtex
@article{zhang2026knowinagentrobod,
  title={KnowinAgent-for-RoboDojo Technical Report},
  author={Zhang, Chunyang and Wang, Chenxu and Zhang, Yehang and others},
  journal={arXiv preprint arXiv:2612.01893},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
