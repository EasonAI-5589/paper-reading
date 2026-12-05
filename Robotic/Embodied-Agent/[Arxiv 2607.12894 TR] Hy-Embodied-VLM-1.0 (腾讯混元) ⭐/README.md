# Hy-Embodied-VLM-1.0: Efficient Physical-World Agents

- **论文**: Hy-Embodied-VLM-1.0: Efficient Physical-World Agents
- **作者**: Ziyi Wang、Xumin Yu、Yongming Rao、Yonggen Ling 等
- **机构**: Tencent Robotics X / Hunyuan
- **发表**: 技术报告（TR）（2026-07-14）
- **arXiv / DOI**: [arXiv:2607.12894](https://arxiv.org/abs/2607.12894)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.12894`，见 [zotero/README.md](../../../zotero/README.md)）

腾讯 Robotics X 与混元视觉团队面向物理世界 Agent 的高效具身底座。从预训练起就按**以动作为中心的三级能力分类**组织数据（动作相关状态理解 → 动作转移推理 → 序列与自适应推理），主干为 `Hy3-A3B` MoE 语言模型 + `Hy-ViT2` 视觉编码器，兼顾能力与低延迟部署。在 38 个具身感知、物理理解与具身推理基准中，19 个取得同尺寸最佳，明显超过 `Qwen3.6-A3B` 与 `Cosmos 3`。

**与主题的关系**: 腾讯在具身方向的底座技术报告；同属混元的开源具身大脑见 [Embodied-R1.5](../%5BArxiv%202606.11324%5D%20Embodied-R1.5%20%28%E5%A4%A9%E5%A4%A7-%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)。

## 对我们的用处

- **以动作为中心的能力分类反推数据配比**：设计具身 VLM 的预训练数据或评测维度时可直接参照这套三级分类。

## BibTeX

```bibtex
@article{wang2026hyembodiedvlm10,
  title={Hy-Embodied-VLM-1.0: Efficient Physical-World Agents},
  author={Wang, Ziyi and Yu, Xumin and Rao, Yongming and others},
  journal={arXiv preprint arXiv:2607.12894},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
