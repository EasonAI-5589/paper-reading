# mHC: Manifold-Constrained Hyper-Connections

- **论文**: mHC: Manifold-Constrained Hyper-Connections
- **作者**: Zhenda Xie, Yixuan Wei, Huanqi Cao, Chenggang Zhao, Chengqi Deng 等（含 Lean Wang, Wenfeng Liang）
- **机构**: DeepSeek
- **发表**: arXiv 预印本（2025-12-31）
- **arXiv / DOI**: [arXiv:2512.24880](https://arxiv.org/abs/2512.24880)
- **代码**: 暂未在 arXiv 摘要披露代码链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2512.24880`，见 [zotero/README.md](../../../../zotero/README.md)）

DeepSeek 针对超连接（Hyper-Connections, HC）残差流拓宽架构在千亿级规模训爆痛点提出的突破性改进（`2025-12`，随后直接落地于 `DeepSeek-V4`）。现有 HC 通过加宽残差流和多样化连接提升表达力，但破坏了标准残差连接赖以稳定深层优化的**恒等映射（identity mapping）**性质，引发严重训练不稳并带来高昂访存开销。`mHC` 将 Hyper-Connections 的连接权重空间**投影到特定数学流形上**以严格恢复恒等映射属性，同时配套针对性系统访存基础设施优化，在大规模预训练中同时跑出显著性能增益与稳定可扩展性。

**与主题的关系**: 直接落地于 [DeepSeek-V4](../%5BArxiv%202606.19348%20TR%5D%20DeepSeek-V4%20%28DeepSeek%29%20%E2%AD%90/)，并与 Kimi [Attention Residuals](../%5BArxiv%202603.15031%20TR%5D%20Attention-Residuals%20%28Kimi%29%20%E2%AD%90/)（沿深度注意力聚合）和 Qwen [Gated Residual](../%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/)（四分支门控残差）构成 2026「残差连接复兴」三大流派。

## 对我们的用处

- **深层拓扑稳定的流形约束思路**：解释了为什么简单加宽多分支残差在大规模会炸梯度，以及如何用几何流形约束在不牺牲扩展性的前提下换取深层表达力。

## BibTeX

```bibtex
@article{xie2025mhc,
  title={mHC: Manifold-Constrained Hyper-Connections},
  author={Xie, Zhenda and Wei, Yixuan and Cao, Huanqi and others},
  journal={arXiv preprint arXiv:2512.24880},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
