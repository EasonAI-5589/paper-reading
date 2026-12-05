# Lyra 2.0: Explorable Generative 3D Worlds

- **论文**: Lyra 2.0: Explorable Generative 3D Worlds
- **作者**: Tianchang Shen, Sherwin Bahmani, Kai He 等（NVIDIA）
- **机构**: NVIDIA
- **发表**: arXiv 预印本（2026-04-14）
- **arXiv / DOI**: [arXiv:2604.13036](https://arxiv.org/abs/2604.13036)
- **代码**: 项目主页：[research.nvidia.com/labs/sil/projects/lyra2](https://research.nvidia.com/labs/sil/projects/lyra2/)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2604.13036`，见 [zotero/README.md](../../../../zotero/README.md)）

NVIDIA 针对长程相机漫游视频生成后前馈重建 3D 世界时的两大顽疾——**空间遗忘（spatial forgetting）**与**时序漂移（temporal drifting）**——提出的持久可探索 3D 世界生成框架 `Lyra 2.0`（`2026-04`）。团队一方面维护逐帧 3D 几何并仅将其用于**信息路由**（按空间对应检索历史关键帧，再交由视频生成先验合成外观）以解决重访原地失真；另一方面用**自增强退化历史（self-augmented histories）**训练自回归模型学会自我纠偏而非放大漂移，从而撑起超长程 3D 一致轨迹并反哺高质量前馈 3D 场景恢复。

**与主题的关系**: 补齐了 NVIDIA 视频生成矩阵在「长程 3D 几何一致与空间重访记忆」维度上的短板，可与 [Cosmos 3](../%5BArxiv%202606.02800%20TR%5D%20Cosmos-3%20%28NVIDIA%29%20%E2%AD%90/) 协同对照。

## 对我们的用处

- **3D 几何做帧路由 + 退化历史抗漂移**：处理超长视频生成重访旧场景崩溃时，几何索引检索历史帧比死塞长上下文窗口可靠得多。

## BibTeX

```bibtex
@article{shen2026lyra2,
  title={Lyra 2.0: Explorable Generative 3D Worlds},
  author={Shen, Tianchang and Bahmani, Sherwin and He, Kai and others},
  journal={arXiv preprint arXiv:2604.13036},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
