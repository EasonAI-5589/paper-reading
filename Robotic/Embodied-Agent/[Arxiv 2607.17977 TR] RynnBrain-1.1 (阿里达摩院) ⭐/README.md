# RynnBrain 1.1: Towards More Capable and Generalizable Embodied Foundation Model

- **论文**: RynnBrain 1.1: Towards More Capable and Generalizable Embodied Foundation Model
- **作者**: Kehan Li、Bohan Hou、Minghao Zhu、Tianyi Zhang 等
- **机构**: Alibaba DAMO Academy
- **发表**: 技术报告（TR）（2026-07-20）
- **arXiv / DOI**: [arXiv:2607.17977](https://arxiv.org/abs/2607.17977)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.17977`，见 [zotero/README.md](../../../zotero/README.md)）

阿里达摩院开源具身基础模型家族（2B / 9B / 122B-A10B）。在统一的时空 + 物理落地框架下支持具身感知、空间推理、定位与规划；相比 1.0 新增全系列**接触点预测**与 2B/9B 的**原生 3D grounding**，输出更直接对齐机械臂操作。另做 `RynnBrain-VLA`（统一跨本体动作空间 + 本体专属掩码），部署在 Unitree G1、Astribot-S1、Tianji-Wuji 上。122B-A10B 在 VSI-Bench、MMSI、RefSpatial-Bench 上超过所有被评闭源与开源模型；真机上以 RynnBrain 初始化的策略优于 Qwen 初始化和代表性通用 VLA。

**与主题的关系**: 阿里「具身大脑 → VLA」一体化路线；1.0 版见 arXiv 2602.14979（未单独收录）。

## 对我们的用处

- **具身大脑权重初始化 VLA 优于通用 VLM 初始化**：给 VLA 选主干初始化（通用 Qwen-VL 还是具身预训练 VLM）时的直接证据。

## BibTeX

```bibtex
@article{li2026rynnbrain11,
  title={RynnBrain 1.1: Towards More Capable and Generalizable Embodied Foundation Model},
  author={Li, Kehan and Hou, Bohan and Zhu, Minghao and others},
  journal={arXiv preprint arXiv:2607.17977},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
