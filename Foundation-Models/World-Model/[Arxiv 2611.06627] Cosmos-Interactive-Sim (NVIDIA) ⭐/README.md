# Interactive World Simulation with Cosmos for Physical AI

- **论文**: Interactive World Simulation with Cosmos for Physical AI
- **作者**: NVIDIA, Anis Ahmad, Jon Allen, Malik Aqeel Anwar 等（共 90 位）
- **机构**: NVIDIA
- **发表**: arXiv 预印本（2026-11-04）
- **arXiv / DOI**: [arXiv:2611.06627](https://arxiv.org/abs/2611.06627)
- **代码**: [github.com/nvidia/cosmos](https://github.com/nvidia/cosmos) · 示例权重 [huggingface.co/collections/nvidia/cosmos3-examples](https://huggingface.co/collections/nvidia/cosmos3-examples)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.06627`，见 [zotero/README.md](../../../zotero/README.md)）

NVIDIA 于 `2026-11` 发布的将 `Cosmos` 世界基础模型改造为**实时交互式物理世界模拟器**的共享系统框架。模型能够根据智能体/用户的动作输入或场景控制实时流式输出视觉观测：既支持动作条件下的纯神经未来渲染，也支持从外部物理引擎维护的物理状态渲染高保真视觉观测。报告系统演示了相机导航、机器人操作、可控视频迁移与多视角自动驾驶闭环仿真四大典型环境。

**与主题的关系**: 把 [Cosmos 3](../%5BArxiv%202606.02800%20TR%5D%20Cosmos-3%20%28NVIDIA%29%20%E2%AD%90/) 落地成真正可闭环交互环境的工程桥梁，与字节 [Seedance 2.0](../../Video-Generation/%5BArxiv%202604.14148%20TR%5D%20Seedance-2.0%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)（多模态创意视频）、清华 [Vidu S3](../../Video-Generation/%5BArxiv%202612.05429%5D%20Vidu-S3%20%28%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) 及 [Ctrl-World](../../../Embodied-AI/VLA-WM/%5BICLR%202026%5D%20Ctrl-World%20%28Stanford-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85%E2%AD%90/) 共同勾勒“视频模型即交互环境”趋势。

## 对我们的用处

- **神经视觉渲染 × 外部物理状态双轨接入**：给复杂仿真既保留物理状态精确性又提供真实传感器视觉画面，极适合用作 RL/评测的视觉环境底座。

## BibTeX

```bibtex
@article{nvidia2026cosmosinter,
  title={Interactive World Simulation with Cosmos for Physical AI},
  author={{NVIDIA}},
  journal={arXiv preprint arXiv:2611.06627},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
