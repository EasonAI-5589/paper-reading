# MLA: A Multisensory Language-Action Model for Multimodal Understanding
  and Forecasting in Robotic Manipulation

- **论文**: MLA: A Multisensory Language-Action Model for Multimodal Understanding
  and Forecasting in Robotic Manipulation
- **作者**: Zhuoyang Liu、Jiaming Liu、Jiadong Xu、Nuowei Han 等
- **机构**: PKU（张尚彤组）/ 北京人形机器人创新中心 / CUHK（一作刘卓洋）
- **发表**: arXiv 预印本（2025-09-30）
- **arXiv / DOI**: [arXiv:2509.26642](https://arxiv.org/abs/2509.26642)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2509.26642`，见 [zotero/README.md](../../../zotero/README.md)）

刘卓洋一作的**多感官语言-动作模型（MLA）**：多数 VLA 只解读视觉和语言来生成动作，而机器人需要在空间-物理世界中感知和交互，复杂且接触丰富的控制需要理解机器人特有的多感官信息。MLA 协同感知异构传感模态，并**预测未来的多感官目标**来促进物理世界建模。感知侧提出**无编码器的多模态对齐**：把大语言模型本身当感知模块，通过位置对应直接对齐 2D 图像、3D 点云和触觉 token；动力学侧设计**未来多感官生成后训练**，让模型对语义、几何与交互信息做推理，为动作生成提供更稳健的条件。

**与主题的关系**: 刘卓洋 VLA → 世界建模路线的起点，后续见 [Physical-Words](../%5BArxiv%202610.26854%5D%20Physical-Words%20%28NVIDIA-%E5%8C%97%E5%A4%A7-Berkeley%29%20%E2%AD%90/)、[Agentic-WAM](../../Embodied-Agent/%5BArxiv%202610.30136%5D%20Agentic-WAM%20%28Berkeley-NVIDIA-UPenn%29%20%E2%AD%90/)；同组 [LaST0](../%5BarXiv%202601.05248%5D%20LaST0%20%28%E5%8C%97%E5%A4%A7-%E5%8C%97%E8%88%AA-%E6%B8%AF%E4%B8%AD%E6%96%87%29%20%E2%9C%85/) 已精读。

## 对我们的用处

- **用「预测未来多感官目标」当后训练信号**：给 VLA 补物理世界建模能力的一种轻量做法，可与我们视频分支的未来帧预测损失对照。

## BibTeX

```bibtex
@article{liu2025mla,
  title={MLA: A Multisensory Language-Action Model for Multimodal Understanding
  and Forecasting in Robotic Manipulation},
  author={Liu, Zhuoyang and Liu, Jiaming and Xu, Jiadong and others},
  journal={arXiv preprint arXiv:2509.26642},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
