# Vidu S3: Real-Time Interaction, Editing, and Code-Driven Gaming

- **论文**: Vidu S3: Real-Time Interaction, Editing, and Code-Driven Gaming
- **作者**: Jintao Zhang, Kai Jiang, Jintao Chen 等（生数科技 / 清华朱军组，共 38 位）
- **机构**: 清华
- **发表**: arXiv 预印本（2026-12-03）
- **arXiv / DOI**: [arXiv:2612.05429](https://arxiv.org/abs/2612.05429)
- **代码**: [github.com/shengshu-ai/Vidu-S3](https://github.com/shengshu-ai/Vidu-S3) · 权重 [huggingface.co/GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2612.05429`，见 [zotero/README.md](../../../zotero/README.md)）

生数科技与清华团队刚于 `2026-12-03` 发布的 **开源实时 1080p 交互视频世界模型家族 `Vidu S3`**（消费级 GPU 即可跑 1080p 实时流，全系支持左右眼双目空间交互）：包含三个大型 MoE 骨干变体：① `S3-Avatar`（实时流中按指令操纵物体/换装换背景）；② `S3-Editing`（输入视频流实时风格迁移与局部替换）；③ **`S3-Game`（代码驱动实时游戏世界）——由编码 Agent 实时编写与修改游戏逻辑代码，再由流式视频模型按指定视觉风格实时渲染游玩画面**。

**与主题的关系**: 把 `S3-Game`「Agent 写逻辑代码 + 流式视频底座实时渲染画面」的混合模式与 [Cosmos Interactive Sim](../../World-Model/%5BArxiv%202611.06627%5D%20Cosmos-Interactive-Sim%20%28NVIDIA%29%20%E2%AD%90/) 及 [Wan-Streamer](../%5BArxiv%202606.25041%5D%20Wan-Streamer%20%28%E9%98%BF%E9%87%8C%29%20%E2%AD%90/) 并列来看，展示实时 MoE 视频底座在消费卡 1080p 落地的最新开源标杆。

## 对我们的用处

- **Code-Driven Game World（代码管逻辑 + 视频流管神经渲染）**：彻底避开纯神经世界模型易忘状态与规则漂移的致命伤，是做可交互开放环境的绝佳范式。

## BibTeX

```bibtex
@article{zhang2026vidus3,
  title={Vidu S3: Real-Time Interaction, Editing, and Code-Driven Gaming},
  author={Zhang, Jintao and Jiang, Kai and Chen, Jintao and others},
  journal={arXiv preprint arXiv:2612.05429},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
