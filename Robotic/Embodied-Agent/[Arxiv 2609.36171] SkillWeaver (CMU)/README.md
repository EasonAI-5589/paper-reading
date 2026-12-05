# SkillWeaver: Agentic Exploration over Neural Interaction Skills for Scalable Robot Data Generation

- **论文**: SkillWeaver: Agentic Exploration over Neural Interaction Skills for Scalable Robot Data Generation
- **作者**: He Zhu、Lusen Zhao、Kwan Man Cheng、Su Li 等
- **机构**: CMU（Katerina Fragkiadaki 组）
- **发表**: arXiv 预印本（2026-09-28）
- **arXiv / DOI**: [arXiv:2609.36171](https://arxiv.org/abs/2609.36171)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.36171`，见 [zotero/README.md](../../../zotero/README.md)）

CMU 的 agentic 造数框架：在仿真中让 VLM Agent 围绕**神经交互技能（NIS）**自主探索、生成机器人经验。NIS 是可复用、可参数化的闭环策略（用 RL 训练，适合接触丰富的操作），把学到的物理交互能力暴露给推理 Agent。给定任务和仿真环境，Agent 推理下一步做什么，调用并参数化 NIS 与环境交互，观察结果，并生成验证、反思与记忆来引导后续探索；整体组织成**验证器引导的树搜索**，不依赖预设执行流程也能发现成功的长程行为。SkillWeaver 自主扩展到 14.1K 个场景、39.1K 条演示，再蒸馏成视觉运动策略；在仿真基准和真机操作上，用这些经验训练显著提升了对新物体、空间配置、任务和环境的泛化，并支持零样本 / 少样本的 sim-to-sim 与 sim-to-real 迁移。

**与主题的关系**: 与 [PyRUA-DataFarm](../%5BArxiv%202611.05320%5D%20PyRUA-DataFarm%20%28%E5%8C%97%E5%A4%A7%29/)（Agent 写仿真 + 视频渲染）同为 Agent 造数，但这里由 RL 技能负责接触。

## 对我们的用处

- **RL 学接触技能 + VLM Agent 树搜索编排**：做 VLA 训练数据时，把「接触」和「规划」分给不同模块的造数思路。

## BibTeX

```bibtex
@article{zhu2026skillweaver,
  title={SkillWeaver: Agentic Exploration over Neural Interaction Skills for Scalable Robot Data Generation},
  author={Zhu, He and Zhao, Lusen and Cheng, Kwan Man and others},
  journal={arXiv preprint arXiv:2609.36171},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
