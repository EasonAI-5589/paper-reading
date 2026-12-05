# CUA-Embodied-Generalists: Computer-Use Agents Are Embodied Generalists

- **论文**: Computer-Use Agents Are Embodied Generalists
- **作者**: Pranjal Aggarwal、Sean Welleck
- **机构**: CMU（Sean Welleck 组）
- **发表**: arXiv 预印本（2026-11-06）
- **arXiv / DOI**: [arXiv:2611.09847](https://arxiv.org/abs/2611.09847)
- **代码 / 项目页**: [https://pranjal2041.github.io/cua-embodied](https://pranjal2041.github.io/cua-embodied)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.09847`，见 [zotero/README.md](../../../zotero/README.md)）

CMU 的立场论文加实证：把具身任务表述成**与数字软件的交互**。他们写软件把 Agent 对物理环境的视角渲染到屏幕上，并提供操作控件，计算机使用 Agent（CUA）就能用同样的截图和键鼠动作完成具身任务。同一个 CUA 设计只换软件，就在四个 ECCV workshop 竞赛中拿到第 1、2、3、6 名，没有做任何针对竞赛的调优。结论是 CUA 在软件上学到的视觉定位、精确点击与探索能力已能迁移到具身任务，主张 **CUA 就是具身通才**。

**与主题的关系**: 连接 [Agent/Tool-Use](../../../Agent/Tool-Use/) 与本目录的桥梁论文。

## 对我们的用处

- **把具身环境包装成 GUI 交给 CUA 操作**：可直接复用 CUA / Tool-Use 方向的经验和基础设施来做具身评测。

## BibTeX

```bibtex
@article{aggarwal2026cuaembodiedgener,
  title={Computer-Use Agents Are Embodied Generalists},
  author={Aggarwal, Pranjal and Welleck, Sean and others},
  journal={arXiv preprint arXiv:2611.09847},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
