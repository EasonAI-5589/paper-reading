# Wan-Streamer: End-to-End Real-Time Interactive Audio-Visual Foundation Models (v0.1 & v0.2)

- **论文**: Wan-Streamer v0.1: End-to-end Real-time Interactive Foundation Models
- **作者**: Lianghua Huang, Zhi-Fan Wu, Wei Wang, Yupeng Shi 等（Alibaba）
- **机构**: 阿里
- **发表**: arXiv 预印本（v0.1: `2026-06-23` / v0.2 `2607.04443`: `2026-07-05`）
- **arXiv / DOI**: [arXiv:2606.25041](https://arxiv.org/abs/2606.25041)
- **代码**: 项目主页：[wan-streamer.com](https://wan-streamer.com)（含 v0.2 论文 [arXiv:2607.04443](https://arxiv.org/abs/2607.04443)）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.25041`，见 [zotero/README.md](../../../zotero/README.md)）

阿里 `Wan` 团队打造的原生流式端到端全双工音视频交互基座（统一跟踪 `v0.1` `2606.25041` 与 `v0.2` `2607.04443`）：彻底抛弃 VAD→ASR→LLM→TTS→数字人级联流水线，用单一 Transformer 以交错的文本/音频/视频 Token + **分块因果注意力（block-causal attention）**联合学习感知、思考、插话打断与音画同步，流式单元短至 **160 ms @ 25 FPS**，端侧模型延迟约 **200 ms**。`v0.2` 进一步拆清 **单卡低延迟 Thinker + 多卡 Ulysses 序列并行 Performer** 架构，将实时视频流从 `192×336` 跃升至 **`640×368` 且仍死守 ~200 ms 模型响应**（加网络总交互 ~550 ms）。

**与主题的关系**: 与字节 [Seedance 2.0](../%5BArxiv%202604.14148%20TR%5D%20Seedance-2.0%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)（离线高画质音视频创作）互补：阿里用 Thinker-Performer + Ulysses 并行打出了实时全双工视频流路线，可与 [Agent/Harness](../../../Agent/Harness-RSI/) 的实时多模态编排对读。

## 对我们的用处

- **Thinker（单卡状态缓存）× Performer（Ulysses 视觉分片）**：如何在不放大交互延迟的前提下硬拉高实时生成分辨率的系统模板。

## BibTeX

```bibtex
@article{huang2026wanstreamer,
  title={Wan-Streamer v0.1: End-to-end Real-time Interactive Foundation Models},
  author={Huang, Lianghua and Wu, Zhi-Fan and Wang, Wei and others},
  journal={arXiv preprint arXiv:2606.25041},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
