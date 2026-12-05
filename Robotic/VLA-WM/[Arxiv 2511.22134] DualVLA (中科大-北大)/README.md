# DualVLA: Building a Generalizable Embodied Agent via Partial Decoupling of Reasoning and Action

- **论文**: DualVLA: Building a Generalizable Embodied Agent via Partial Decoupling of Reasoning and Action
- **作者**: Zhen Fang、Zhuoyang Liu、Jiaming Liu、Hao Chen 等
- **机构**: USTC / PKU / CUHK（刘卓洋为二作）
- **发表**: arXiv 预印本（2025-11-27）
- **arXiv / DOI**: [arXiv:2511.22134](https://arxiv.org/abs/2511.22134)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2511.22134`，见 [zotero/README.md](../../../zotero/README.md)）

**DualVLA**：构建有推理能力的通用 VLA 时，常见做法是先在机器人演示上训一个专家 VLA 学会可靠操作，再混入带标注的机器人数据和多模态数据恢复推理能力；但作者发现这样得到的推理 VLA 动作性能常常比微调前的专家模型差，称为**动作退化**。DualVLA 通过后训练在保留推理能力的同时提升动作：① **双层数据剪枝**，去掉冗余的具身推理数据，避免干扰动作学习；② **双教师自适应蒸馏**，对不同数据域给不同的监督信号。为补上通用 VLA 的评测空白，还提出 **VLA Score**，把 VLA 能力拆成推理、意图、动作和对齐四个维度做细粒度评估。

**与主题的关系**: 「推理 vs 动作」取舍的具体处理，可与 [Gemini-Robotics-1.5](../../Embodied-Agent/%5BArxiv%202510.03342%20TR%5D%20Gemini-Robotics-1.5%20%28Google%20DeepMind%29%20%E2%AD%90/) 的「先想再动」对照。

## 对我们的用处

- **「加推理反而伤动作」的动作退化现象 + 双教师蒸馏解法**：我们给 VLA 混入多模态 / 推理数据时要先测这一项。

## BibTeX

```bibtex
@article{fang2025dualvla,
  title={DualVLA: Building a Generalizable Embodied Agent via Partial Decoupling of Reasoning and Action},
  author={Fang, Zhen and Liu, Zhuoyang and Liu, Jiaming and others},
  journal={arXiv preprint arXiv:2511.22134},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
