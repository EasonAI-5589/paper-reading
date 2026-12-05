# LTX-2: Efficient Joint Audio-Visual Foundation Model

- **论文**: LTX-2: Efficient Joint Audio-Visual Foundation Model
- **作者**: Yoav HaCohen, Benny Brazowski, Nisan Chiprut 等（Lightricks，共 29 位）
- **机构**: Lightricks
- **发表**: arXiv 预印本（2026-01-06）
- **arXiv / DOI**: [arXiv:2601.03233](https://arxiv.org/abs/2601.03233)
- **代码**: 暂未在 arXiv 摘要披露代码 URL（摘要明确所有模型权重与代码均已开源发布）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2601.03233`，见 [zotero/README.md](../../../../zotero/README.md)）

Lightricks 开源的高性价比原生联合音视频生成基础模型 `LTX-2`（权重与代码全开源）：采用**非对称双流 Transformer（Asymmetric Dual-Stream）**——把 **14B 参数分配给视频流**、**5B 参数分配给音频流**，通过带时间位置编码的双向音视频交叉注意力与跨模态 AdaLN 共享时间步条件实现高效同步耦合；配合多语种文本编码器与**模态感知 CFG（Modality-CFG）**，以极低算力代价同时生成高契合度的语音对话、背景音乐与物理拟音（foley）。

**与主题的关系**: 海外最干净的开源原生音画联合模型架构参照，可直接拿来拆解「非对称双流分配（14B 视频 / 5B 音频）」并与字节 [Seedance 1.5 pro](../%5BArxiv%202512.13507%20TR%5D%20Seedance-1.5-Pro%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) 双分支 DiT 做架构对读。

## 对我们的用处

- **非对称双流（14B 视觉 + 5B 音频）+ Modality-CFG**：为音画信息熵不对等的多模态联合扩散模型提供了清晰的开源结构参数配比样本。

## BibTeX

```bibtex
@article{hacohen2026ltx2,
  title={LTX-2: Efficient Joint Audio-Visual Foundation Model},
  author={HaCohen, Yoav and Brazowski, Benny and Chiprut, Nisan and others},
  journal={arXiv preprint arXiv:2601.03233},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
