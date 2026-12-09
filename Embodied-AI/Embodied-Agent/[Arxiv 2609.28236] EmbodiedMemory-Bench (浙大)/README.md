# EmbodiedMemory-Bench: Benchmarking Embodied Memory for Long-Horizon Embodied Tasks

- **论文**: EmbodiedMemory-Bench: Benchmarking Embodied Memory for Long-Horizon Embodied Tasks
- **作者**: Lizhou Liang、Xinyu Zhong、Miao Pan、Xiaohe Zhou 等
- **机构**: Zhejiang University 等
- **发表**: arXiv 预印本（2026-09-23）
- **arXiv / DOI**: [arXiv:2609.28236](https://arxiv.org/abs/2609.28236)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.28236`，见 [zotero/README.md](../../../zotero/README.md)）

浙大等提出 **EMem-Bench**：2,554 个交互式 episode、四类任务族，要求 Agent 从交互历史中构建并更新记忆，再用这些记忆在环境中完成后续任务。作者把长程具身记忆的不足归为四类：细粒度视觉记忆弱、动态世界状态跟踪不可靠、没有记下交互结果所揭示的世界状态、从先前经验泛化有限。论文同时提出外部记忆系统 `Embodied-Memorizer`（分空间、事件、场景三类记忆），并训练了管理和使用这些记忆的 `EMem-8B` 策略。同骨干下 EMem 在被评记忆系统中整体最好，对开源和闭源模型都有提升。

**与主题的关系**: 具身版 Memory 基准，对应 [Agent/Memory](../../../Agent/Memory/) 主题与 [π0.6-MEM](../../VLA-WM/%5BPI%202026%5D%20MEM%20%28PI-Stanford-Berkeley-MIT%29%20%E2%9C%85%E2%AD%90/) 的具身记忆路线。

## 对我们的用处

- **空间 / 事件 / 场景三类具身记忆的划分**：给带记忆的 VLA 或世界模型设计记忆模块与评测时的现成分类。

## BibTeX

```bibtex
@article{liang2026embodiedmemorybe,
  title={EmbodiedMemory-Bench: Benchmarking Embodied Memory for Long-Horizon Embodied Tasks},
  author={Liang, Lizhou and Zhong, Xinyu and Pan, Miao and others},
  journal={arXiv preprint arXiv:2609.28236},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
