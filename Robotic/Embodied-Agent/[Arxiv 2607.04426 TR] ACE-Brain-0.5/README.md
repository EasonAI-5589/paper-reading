# ACE-Brain-0.5: A Unified Embodied Foundational Model for Physical Agentic AI

- **论文**: ACE-Brain-0.5: A Unified Embodied Foundational Model for Physical Agentic AI
- **作者**: Brain Team、Ziyang Gong、Haoming Gu、Zehang Luo 等
- **机构**: ACE-Brain Team（论文首页未列机构，见文末作者表）
- **发表**: 技术报告（TR）（2026-07-05）
- **arXiv / DOI**: [arXiv:2607.04426](https://arxiv.org/abs/2607.04426)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.04426`，见 [zotero/README.md](../../../zotero/README.md)）

ACE-Brain 团队的统一具身基础模型，把机器人智能组织成五个耦合功能：空间感知、决策、具身交互、自我监控与自我改进。在 ACE-Brain-0（以空间智能作为跨机器人平台的共享脚手架）的基础上，把以理解为中心的模型扩展成闭环基础模型：单个 8B 主干实现前四项功能——定位物体与可供性、推理 3D 与第一人称空间关系、把指令分解为子目标、生成导航与操作动作、估计进度以便验证和恢复。为避免多任务互相干扰，提出 `SSR+`（在 Scaffold-Specialize-Reconcile 之后、任务向量合并后加一个 Reactivate 阶段）。第五项自我改进由配套框架实现：从 rollout 中更新外部执行状态，包括任务 schema、空间记忆和失败恢复案例。15 个基准上，18 个空间感知与定位指标中有 14 个超过 ACE-Brain-0，导航与操作有竞争力，ID / OOD 下进度估计都很强。

**与主题的关系**: 与 [OmniBrain-0](../%5BArxiv%202610.36013%20TR%5D%20OmniBrain-0%20%28%E5%B0%8F%E7%B1%B3-%E6%BE%B3%E5%A4%A7-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/)、[ME-Brain-1.0](../%5BArxiv%202609.24271%20TR%5D%20ME-Brain-1.0%20%28%E7%90%86%E6%83%B3%E6%B1%BD%E8%BD%A6%29%20%E2%AD%90/) 同属「具身大脑 + 外部经验自改进」路线。

## 对我们的用处

- **自我改进只更新外部执行状态（任务 schema、空间记忆、失败案例），不动权重**：与 Harness / Skill 自演化方法同构，可作为具身侧对照。

## BibTeX

```bibtex
@article{acebrain2026acebrain05,
  title={ACE-Brain-0.5: A Unified Embodied Foundational Model for Physical Agentic AI},
  author={{ACE-Brain Team} and Gong, Ziyang and Gu, Haoming and others},
  journal={arXiv preprint arXiv:2607.04426},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
