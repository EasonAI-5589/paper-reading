# PhysBrain 1.5: From Vision-Language Models to Physical Foundation Models

- **论文**: PhysBrain 1.5: From Vision-Language Models to Physical Foundation Models
- **作者**: DeepCybo Team、Yu Bin、Haipeng Cao、Zheng Chang 等
- **机构**: DeepCybo Team
- **发表**: 技术报告（TR）（2026-09-14）
- **arXiv / DOI**: [arXiv:2609.14973](https://arxiv.org/abs/2609.14973)
- **代码 / 项目页**: [https://deepcybo-physai.github.io/PhysBrain-1.5](https://deepcybo-physai.github.io/PhysBrain-1.5)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.14973`，见 [zotero/README.md](../../../zotero/README.md)）

DeepCybo 团队的统一物理基础模型（HF 59 赞），同时负责理解物理环境、生成动作和预测未来状态。从通用 VLM 出发，把语言回复、末端执行器运动和稠密视觉目标都编码成离散序列，用自回归下一 token 预测联合优化。预训练的具身监督**全部来自人类交互视频**：用以任务为中心的片段，把语义与空间上下文和恢复出的运动、后续观测配对；之后在人类演示、机器人轨迹与仿真经验的混合数据上 SFT。8B 模型在 28 个具身理解基准上平均 72.5 分，刷新开源 SOTA，与 GPT-6-Astra、Gemini 3.6 Flash 等闭源模型相当，14 个基准取得开源最佳，同时保留通用多模态能力；还能输出末端轨迹，并通过空间对齐的 RGB、深度与机器人掩码预测未来场景。

**与主题的关系**: 「理解 + 动作 + 未来预测」三合一的具身底座，介于本目录的具身大脑与 [VLA-WM](../../VLA-WM/) 的世界-动作模型之间。

## 对我们的用处

- **只用人类交互视频做具身预训练**：给视频世界模型方向「用人类视频补机器人数据」提供一条可对照的统一 token 化路线。

## BibTeX

```bibtex
@article{deepcybo2026physbrain15,
  title={PhysBrain 1.5: From Vision-Language Models to Physical Foundation Models},
  author={{DeepCybo Team}},
  journal={arXiv preprint arXiv:2609.14973},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
