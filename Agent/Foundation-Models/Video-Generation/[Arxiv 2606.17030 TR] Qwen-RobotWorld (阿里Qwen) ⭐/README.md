# Qwen-RobotWorld Technical Report: Unifying Embodied World Modeling through Language-Conditioned Video Generation

- **论文**: Qwen-RobotWorld Technical Report: Unifying Embodied World Modeling through Language-Conditioned Video Generation
- **作者**: Jie Zhang, Xiaoyue Chen, Anzhe Chen, Dayiheng Liu 等（共 39 位）
- **机构**: 阿里Qwen
- **发表**: arXiv 预印本 / 技术报告（2026-06-15）
- **arXiv / DOI**: [arXiv:2606.17030](https://arxiv.org/abs/2606.17030)
- **代码**: 暂未在 arXiv 摘要披露代码链接（阿里 Qwen 团队技术报告）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.17030`，见 [zotero/README.md](../../../../zotero/README.md)）

阿里 Qwen 团队（刘大一恒等）于 `2026-06` 发布的以自然语言为统一动作界面的具身视频世界模型 `Qwen-RobotWorld`。包含三项核心设计：① **60 层双流 MMDiT + MLLM 动作编码**：将冻结的 `Qwen2.5-VL` 语义表征通过逐层联合注意力耦合视频 VAE 潜空间；② **Embodied World Knowledge（EWK）**：构建覆盖 20+ 本体、500+ 动作类别的 **860 万视频-文本对（2 亿+帧）**；③ **通用+专家两阶段渐进课程训练**。模型覆盖机械臂、自驾、导航与人手向机器人迁移，在 EWMBench 与 DreamGen Bench 均获综合第一。

**与主题的关系**: 阿里 Qwen 团队将多模态理解底座（[LLM/Qwen3.8-Omni](../../LLM/%5BArxiv%202609.25611%20TR%5D%20Qwen3.8-Omni%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 同源体系）直接桥接到物理视频世界建模的核心代表作，与 NVIDIA [Cosmos 3](../%5BArxiv%202606.02800%20TR%5D%20Cosmos-3%20%28NVIDIA%29%20%E2%AD%90/) 与 [Ctrl-World](../../../../Robotic/VLA-WM/%5BICLR%202026%5D%20Ctrl-World%20%28Stanford-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85%E2%AD%90/) 直接对标。

## 对我们的用处

- **60 层双流 MMDiT 耦合冻结 VLM + 8.6M 动作-视频语料**：同时服务合成数据增强、策略虚拟评估器与语言引导视觉规划三大场景。

## BibTeX

```bibtex
@article{zhang2026qwenrobotworld,
  title={Qwen-RobotWorld Technical Report: Unifying Embodied World Modeling through Language-Conditioned Video Generation},
  author={Zhang, Jie and Chen, Xiaoyue and Chen, Anzhe and Liu, Dayiheng and others},
  journal={arXiv preprint arXiv:2606.17030},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
