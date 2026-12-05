# VideoWorld 2: Learning Transferable Knowledge from Real-world Videos

- **论文**: VideoWorld 2: Learning Transferable Knowledge from Real-world Videos
- **作者**: Zhongwei Ren, Yunchao Wei, Xiao Yu, Guixun Luo 等（含 Jiashi Feng, Xiaojie Jin）
- **机构**: 腾讯
- **发表**: arXiv 预印本（2026-02-10）
- **arXiv / DOI**: [arXiv:2602.10102](https://arxiv.org/abs/2602.10102)
- **代码**: 项目主页：[maverickren.github.io/VideoWorld2.github.io](https://maverickren.github.io/VideoWorld2.github.io/)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2602.10102`，见 [zotero/README.md](../../../../zotero/README.md)）

腾讯（冯佳时团队等）发布的从无标注真实世界视频学习可迁移行动知识的 `VideoWorld 2`（代码、数据与模型均开源）。核心提出**动态增强潜动力学模型（dLDM）**实现**动作动态与视觉外观解耦**：预训练视频扩散模型专门负责像素/外观生成，从而解放 dLDM 潜码去专注压缩干净紧凑的任务动力学特征，再以自回归建模这些潜码支持长程规划。在真实复杂手工制作任务上相比前代任务成功率最高暴涨 **`+70%`**，并在 Open-X 上预训练后显著提升 CALVIN 机器人操作。

**与主题的关系**: 与 [Motus](../../../../Robotic/VLA-WM/%5BArxiv%202512.13030%5D%20Motus%20%28%E6%B8%85%E5%8D%8E-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) 的 Latent Action World Model 思路高度呼应，同时补充了腾讯（`WATCHLIST` 冯佳时多模态线）在视频世界表征的主力工作。

## 对我们的用处

- **Appearance vs Dynamics 解耦**：用视频扩散兜底外观细节、让动力学潜码只学因果动作变迁，解决传统纯视频预测把容量全浪费在背景纹理上的毛病。

## BibTeX

```bibtex
@article{ren2026videoworld2,
  title={VideoWorld 2: Learning Transferable Knowledge from Real-world Videos},
  author={Ren, Zhongwei and Wei, Yunchao and Yu, Xiao and others},
  journal={arXiv preprint arXiv:2602.10102},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
