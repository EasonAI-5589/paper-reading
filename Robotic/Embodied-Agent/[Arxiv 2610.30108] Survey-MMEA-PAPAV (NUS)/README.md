# Survey-MMEA-PAPAV: Multimodal Embodied Agents: A Unified Capability-centric Perspective from Computer-Use to Robot-Use

- **论文**: Multimodal Embodied Agents: A Unified Capability-centric Perspective from Computer-Use to Robot-Use
- **作者**: Yanzhe Chen、Ziyi Yang、Jifeng Zhu、Qiming Huang 等
- **机构**: NUS Show Lab（Mike Zheng Shou 组）
- **发表**: arXiv 预印本（2026-10-21）
- **arXiv / DOI**: [arXiv:2610.30108](https://arxiv.org/abs/2610.30108)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.30108`，见 [zotero/README.md](../../../zotero/README.md)）

NUS Show Lab 的综述，定义**多模态具身 Agent（MMEA）**：把多模态任务推理与物理动作耦合、并根据反馈修正决策的目标导向系统。核心问题是：多模态 Agent 从 computer-use 走到 robot-use，到底什么变了？文中提出按功能而非架构定义的统一框架 **PAPAV**：感知当前状态（Perceive）、预判动作效果（Anticipate）、规划可行路径（Plan）、通过接口或身体行动（Act）、验证结果（Verify）。五类物理约束（从部分可观测到结果不可验证）让可预先固定的选择更少、纠错余地更小。统计 64 个基准后发现：显式评测集中在 Act，只有 5 个评 Anticipate、3 个评 Verify。

**与主题的关系**: 与 [Show-Harness](../%5BArxiv%202609.10522%5D%20Show-Harness%20%28NUS%29%20%E2%AD%90/) 同组；把 [Agent/Tool-Use](../../../Agent/Tool-Use/) 的 CUA 经验系统地迁到机器人上。

## 对我们的用处

- **PAPAV 五能力 +「Anticipate / Verify 几乎没人评」的缺口**：可作为具身或世界模型评测方向的选题切入点。

## BibTeX

```bibtex
@article{chen2026surveymmeapapav,
  title={Multimodal Embodied Agents: A Unified Capability-centric Perspective from Computer-Use to Robot-Use},
  author={Chen, Yanzhe and Yang, Ziyi and Zhu, Jifeng and others},
  journal={arXiv preprint arXiv:2610.30108},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
