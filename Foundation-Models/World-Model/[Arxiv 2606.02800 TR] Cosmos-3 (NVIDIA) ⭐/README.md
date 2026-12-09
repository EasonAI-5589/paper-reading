# Cosmos 3: Omnimodal World Models for Physical AI

- **论文**: Cosmos 3: Omnimodal World Models for Physical AI
- **作者**: NVIDIA, Aditi, Niket Agarwal, Arslan Ali 等（共 296 位）
- **机构**: NVIDIA
- **发表**: arXiv 预印本 / 技术报告（2026-06-01）
- **arXiv / DOI**: [arXiv:2606.02800](https://arxiv.org/abs/2606.02800)
- **代码**: [github.com/nvidia/cosmos](https://github.com/nvidia/cosmos) · 模型 [huggingface.co/collections/nvidia/cosmos3](https://huggingface.co/collections/nvidia/cosmos3)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.02800`，见 [zotero/README.md](../../../zotero/README.md)）

NVIDIA 于 `2026-06` 开源发布的面向物理 AI 的**全模态世界模型家族 `Cosmos 3`** 技术报告（OpenMDW-1.1 协议开放代码、权重、合成数据集与基准）。基于统一的 **Mixture-of-Transformers（MoT）** 架构，将语言、图像、视频、音频与动作序列的联合理解与生成收进同一底座，单一框架同时覆盖 VLM、视频生成、物理世界仿真与 World-Action Model（WAM）。后训练模型在公布时登顶 Artificial Analysis 开源 Text-to-Image / Image-to-Video 榜首，并在 RoboArena 取得策略模型最佳开源表现。

**与主题的关系**: NVIDIA 2026 年物理世界与视频生成的总纲底座：直接支撑同门 [Cosmos Interactive Sim](../%5BArxiv%202611.06627%5D%20Cosmos-Interactive-Sim%20%28NVIDIA%29%20%E2%AD%90/) 与 [Causal-rCM](../../Video-Generation/%5BArxiv%202606.25473%20TR%5D%20Causal-rCM%20%28NVIDIA-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/)（2 步蒸馏交互仿真），并与 [Cosmos Policy](../../../Embodied-AI/VLA-WM/%5BArxiv%202601.16163%5D%20Cosmos-Policy%20%28NVIDIA-Stanford%29%20%E2%9C%85%E2%AD%90/) 构成物理 AI 上下游闭环。

## 对我们的用处

- **MoT 统一多模态与动作界面的物理世界底座**：把视频生成、多模态理解与机器人动作预测合一训练，代表 NVIDIA 将生成式视频直接当作通用物理仿真/策略主干的路线。
- **完整开源（代码 + 权重 + 合成数据 + 基准）**：是具身与可控世界模拟领域最具复现价值的开源世界基础模型之一。

## BibTeX

```bibtex
@article{nvidia2026cosmos3,
  title={Cosmos 3: Omnimodal World Models for Physical AI},
  author={{NVIDIA}},
  journal={arXiv preprint arXiv:2606.02800},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
