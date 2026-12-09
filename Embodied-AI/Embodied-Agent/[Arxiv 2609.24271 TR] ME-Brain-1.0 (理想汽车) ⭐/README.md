# ME-Brain-1.0: Memory, Cognition and Action for Evolving Embodied Intelligence

- **论文**: ME-Brain-1.0: Memory, Cognition and Action for Evolving Embodied Intelligence
- **作者**: Wei He、Hengtao Li、Zhongrui Yu、Xuhan Zhu 等
- **机构**: Li Auto
- **发表**: 技术报告（TR）（2026-09-21）
- **arXiv / DOI**: [arXiv:2609.24271](https://arxiv.org/abs/2609.24271)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.24271`，见 [zotero/README.md](../../../zotero/README.md)）

理想汽车的自演化具身系统，围绕「动作执行 → 经验获取 → 经验演化 → 更好执行」闭环组织三个模块：**可演化记忆**把多模态轨迹沉淀为分层可复用经验；**认知核心**把物理经验转成可迁移技能；**动作模型**用事件驱动关键帧、`EventCell` 局部世界预测与动作条件记忆调制，把算力集中到决策关键时刻、关键区域与关键历史证据上。整体从「训完即冻结」转向「部署即演化」，无需重训模型。认知核心在具身 / Agent 基准上分别领先最强对比 8.2 / 9.6 分；动作模型 RoboMME `47.88%`；RoboDojo 21.51 Score / 16.03% SR（比 π0.5 高 10.10 / 9.12）；六任务 ME-RealBench 69.5 / 66.7%（比 DM0.5 高 12.8 / 11.7）。RoboDojo 官方榜 Agent 赛道的 `ME_Brain_RSI` 条目为 `77.2%`，排第 5（2026-12-05 经 Benchmark Almanac 转录）。

**与主题的关系**: 「具身记忆 + RSI」在大厂系统中的落地样例；认知核心即 [ME-VLM](../%5BArxiv%202609.24526%20TR%5D%20ME-VLM%20%28%E7%90%86%E6%83%B3%E6%B1%BD%E8%BD%A6%29%20%E2%AD%90/)。

## 对我们的用处

- **事件驱动关键帧 + 局部世界预测 + 动作条件记忆调制**：给带记忆的 VLA / 世界模型做长程任务时，提示只在决策关键帧上花算力。

## BibTeX

```bibtex
@article{he2026mebrain10,
  title={ME-Brain-1.0: Memory, Cognition and Action for Evolving Embodied Intelligence},
  author={He, Wei and Li, Hengtao and Yu, Zhongrui and others},
  journal={arXiv preprint arXiv:2609.24271},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
