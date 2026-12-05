# Wan-Move: Motion-controllable Video Generation via Latent Trajectory Guidance

- **论文**: Wan-Move: Motion-controllable Video Generation via Latent Trajectory Guidance
- **作者**: Ruihang Chu, Yefei He, Zhekai Chen, Shiwei Zhang 等（含 Yingya Zhang, Yujiu Yang）
- **机构**: 阿里-清华
- **发表**: NeurIPS 2025（`arXiv:2512.08765`, `2025-12-09`）
- **arXiv / DOI**: [arXiv:2512.08765](https://arxiv.org/abs/2512.08765)
- **代码**: [github.com/ali-vilab/Wan-Move](https://github.com/ali-vilab/Wan-Move)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2512.08765`，见 [zotero/README.md](../../../../zotero/README.md)）

阿里通义 `Wan` 团队与清华发表于 NeurIPS 2025 的零结构改动精细运动可控视频生成框架。方法先用稠密点轨迹刻画物体运动，再将点轨迹映射至潜空间并把首帧特征沿轨迹传播，构建时空对齐特征图直接注入现成图生视频底座（如 `Wan-I2V-14B`），无需额外引入重型运动编码器即可大规模扩展训练；实测 5 秒 480p 运动控制精细度比肩商用 `Kling 1.5 Pro Motion Brush`，并配套开源长时细粒度运动基准 **MoveBench**。

**与主题的关系**: 原根目录待读清单中视频生成重要条目正式入库归档；无侵入潜空间特征沿轨迹传播的思路，对 [Ctrl-World](../../../../Robotic/VLA-WM/%5BICLR%202026%5D%20Ctrl-World%20%28Stanford-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85%E2%AD%90/) 类可控机器人视频仿真也有直接启发。

## 对我们的用处

- **零外挂编码器做精细运动控制**：直接沿潜空间轨迹传播首帧特征来改写条件，是向预训练 DiT 注入空间/物理运动先验的极简手法。

## BibTeX

```bibtex
@inproceedings{chu2025wanmove,
  title={Wan-Move: Motion-controllable Video Generation via Latent Trajectory Guidance},
  author={Chu, Ruihang and He, Yefei and Chen, Zhekai and others},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2025},
  eprint={2512.08765},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
