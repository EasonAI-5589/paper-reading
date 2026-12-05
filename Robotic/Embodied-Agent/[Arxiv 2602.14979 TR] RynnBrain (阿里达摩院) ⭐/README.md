# RynnBrain: Open Embodied Foundation Models

- **论文**: RynnBrain: Open Embodied Foundation Models
- **作者**: Ronghao Dang、Jiayan Guo、Bohan Hou、Sicong Leng 等
- **机构**: Alibaba DAMO Academy
- **发表**: 技术报告（TR）（2026-02-13）
- **arXiv / DOI**: [arXiv:2602.14979](https://arxiv.org/abs/2602.14979)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2602.14979`，见 [zotero/README.md](../../../zotero/README.md)）

阿里达摩院开源的时空具身基础模型初代。在统一框架内强化四项核心能力：第一人称全面理解、多样的时空定位、物理落地推理与物理感知规划。家族包含 2B、8B、30B-A3B MoE 三种基础规模，以及面向下游的四个后训练变体：`RynnBrain-Nav`、`RynnBrain-Plan`、`RynnBrain-VLA` 和面向复杂空间推理的 `RynnBrain-CoP`。在 20 个具身基准和 8 个通用视觉理解基准上大幅领先已有具身基础模型；后训练结果说明它既能做物理落地的推理与规划，也能当强预训练主干高效迁到各类具身任务。

**与主题的关系**: [RynnBrain-1.1](../%5BArxiv%202607.17977%20TR%5D%20RynnBrain-1.1%20%28%E9%98%BF%E9%87%8C%E8%BE%BE%E6%91%A9%E9%99%A2%29%20%E2%AD%90/) 的前作，两篇合读可看清 1.0 → 1.1 新增的接触点预测、原生 3D grounding 与跨本体 VLA。

## 对我们的用处

- **一个具身大脑主干 + 导航 / 规划 / VLA / 空间推理四个后训练分支**：给具身底座做「一底多头」后训练规划时的参照。

## BibTeX

```bibtex
@article{dang2026rynnbrain,
  title={RynnBrain: Open Embodied Foundation Models},
  author={Dang, Ronghao and Guo, Jiayan and Hou, Bohan and others},
  journal={arXiv preprint arXiv:2602.14979},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
