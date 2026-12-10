# FlashQLA: Efficient Context Parallelism for Gated DeltaNet

- **论文**: FlashQLA: Efficient Context Parallelism for Gated DeltaNet
- **作者**: Xi Lin, Chengruidong Zhang, Huiqiang Jiang, Xiao Li, Zekun Wang 等（含 Bohan Zhuang, Jianwei Zhang）
- **机构**: Alibaba Qwen
- **发表**: arXiv 预印本（2026-11-24）
- **arXiv / DOI**: [arXiv:2611.32039](https://arxiv.org/abs/2611.32039)
- **代码**: [github.com/QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.32039`，见 [zotero/README.md](../../../../zotero/README.md)）

阿里 Qwen 团队开源的 `Gated DeltaNet（GDN）` 百万上下文序列并行（Context Parallelism）基础设施论文（`2026-11`）。虽然 GDN 具备线性复杂度，但块间顺序依赖在小 batch 或头数受限的多卡长文本训练下极易受阻。`FlashQLA` 通过衰减感知边界状态预处理（decay-aware preparation）、跨 GPU 共享摘要计算的 **Dual CP**、负载自适应 **Auto CP** 及 CP 感知内核协同设计，在单卡比 `Flash Linear Attention（FLA）` 前向提速 `1.7×–3.1×`、反向最高 `4.4×`；在 8 卡、最高 **1M 上下文**下实现 `4.8×` 前向与 `4.4×` 前反向联合加速。

**与主题的关系**: 专攻 [Qwen3.8-Next](../../../LLM/%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 所选用的 `Gated DeltaNet` 在百万上下文下的系统瓶颈，可与 Kimi [KDA+](../../../LLM/%5BArxiv%202611.34051%5D%20KDA-Plus%20%28Kimi%29%20%E2%AD%90/) 及 [Agent/Memory](../../../../Agent/Memory/) 中的大块并行 [LaCT (TTT Done Right)](../../../../Agent/Memory/%5BArxiv%202505.23884%5D%20TTT-Done-Right%20%28MIT%29%20%E2%9C%85%E2%AD%90/) 同看。

## 对我们的用处

- **线性注意力上百万上下文的多卡系统实现（已开源）**：补齐 `GDN` 在多卡 Context Parallelism 维度的算子与通信细节。

## BibTeX

```bibtex
@article{lin2026flashqla,
  title={FlashQLA: Efficient Context Parallelism for Gated DeltaNet},
  author={Lin, Xi and Zhang, Chengruidong and Jiang, Huiqiang and others},
  journal={arXiv preprint arXiv:2611.32039},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
