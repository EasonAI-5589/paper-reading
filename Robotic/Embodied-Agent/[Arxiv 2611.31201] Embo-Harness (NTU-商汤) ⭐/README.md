# Embo-Harness: Towards Understanding Frontier-Model-as-Policy Harness

- **论文**: Embo-Harness: Towards Understanding Frontier-Model-as-Policy Harness
- **作者**: Xiao-Ming Wu、Kang Liao、Yuexiao Ma、Taolin Zhang 等
- **机构**: NTU S-Lab / SenseTime Research（Chen Change Loy 组）
- **发表**: arXiv 预印本（2026-11-23）
- **arXiv / DOI**: [arXiv:2611.31201](https://arxiv.org/abs/2611.31201)
- **代码 / 项目页**: [https://dravenalg.github.io/projects/Embo-Harness/](https://dravenalg.github.io/projects/Embo-Harness/)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.31201`，见 [zotero/README.md](../../../zotero/README.md)）

NTU S-Lab 与商汤等系统研究「**前沿多模态模型直接当策略**」的闭环机器人 Harness。拆解 agentic loop 的四个组件（提示、规划、动作执行、工具调用），提炼 6 条经验发现组成实用配方：优先采用**能调动模型原生视觉推理与工具调用能力的接口**，而不是手工计划、技能库或动作先验；并给出动作表示、动作分块、推理强度、视觉观测、短多动作序列与策略细化的有效选择。RoboLab-120 上成功率 `83.3%`，超过最强已报基线 26.2 个点；4 个真机任务零样本 20 次成功 15 次。受控干预显示，模型更依赖**准确的空间目标估计**，而不是显式的低层关节或轨迹生成。

**与主题的关系**: 本目录 Harness 线的系统消融入口；与 [Show-Harness](../%5BArxiv%202609.10522%5D%20Show-Harness%20%28NUS%29%20%E2%AD%90/)、[HexaShell](../%5BArxiv%202610.23479%5D%20HexaShell%20%28HexaFuture%29%20%E2%AD%90/)、[Auriga](../%5BArxiv%202611.01112%20TR%5D%20Auriga/) 构成「前沿模型当策略」的四种接口设计。

## 对我们的用处

- **六条 Harness 设计经验（少手工先验、多用原生工具调用，瓶颈在空间目标估计）**：给具身 Agent Harness 研究做消融设计时可直接对照；同在 NTU，方便交流。

## BibTeX

```bibtex
@article{wu2026emboharness,
  title={Embo-Harness: Towards Understanding Frontier-Model-as-Policy Harness},
  author={Wu, Xiao-Ming and Liao, Kang and Ma, Yuexiao and others},
  journal={arXiv preprint arXiv:2611.31201},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
