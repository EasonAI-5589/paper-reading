# Attention Residuals

- **论文**: Attention Residuals
- **作者**: Kimi Team, Guangyu Chen, Yu Zhang, Jianlin Su, Weixin Xu 等（含 Zhilin Yang, Xinyu Zhou）
- **机构**: Moonshot AI (Kimi)
- **发表**: arXiv 预印本 / 技术报告（2026-03-16）
- **arXiv / DOI**: [arXiv:2603.15031](https://arxiv.org/abs/2603.15031)
- **代码**: 暂未在 arXiv 摘要披露代码链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2603.15031`，见 [zotero/README.md](../../../zotero/README.md)）

Kimi 团队（苏剑林、杨植麟等）于 `2026-03` 发布的残差连接基础性重构工作：**Attention Residuals（AttnRes）**。团队指出标准 PreNorm Transformer 以固定单位权重累加所有前置层输出，会随网络加深造成隐状态幅值失控与单层贡献被不断稀释。`AttnRes` 将固定累加改为**跨深度层输出上的内容相关 softmax 注意力聚合**，并用分块版 **Block AttnRes** + 缓存流水线通信 + 两阶段计算把跨所有历史层的通信与显存压缩成可工业化 drop-in 替换。不仅在缩放律实验中全尺寸一致收益，集成到 `Kimi Linear`（48B 总参 / 3B 激活）预训练 **1.4T token** 后深度梯度与输出幅值显著均衡、下游全线提分，并直接成为 `Kimi K3` 旗舰底座支柱。

**与主题的关系**: 已被 [Kimi K3](../../Agent/%5BArxiv%202607.24653%20TR%5D%20Kimi-K3%20%28Kimi%29%20%E2%AD%90/) 全面采用，与 DeepSeek [mHC](../%5BArxiv%202512.24880%5D%20mHC%20%28DeepSeek%29%20%E2%AD%90/) 及阿里 [Gated Residual](../%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 并列为 2026 三大残差连接范式演进。

## 对我们的用处

- **把 Attention 从序列维搬到网络深度维**：极简优雅地治好 PreNorm 深度稀释问题，`Block AttnRes` 给出了仅增加极少开销即可在大模型落地的清晰工程蓝图。

## BibTeX

```bibtex
@article{kimi2026attnres,
  title={Attention Residuals},
  author={{Kimi Team} and Chen, Guangyu and Zhang, Yu and Su, Jianlin and others},
  journal={arXiv preprint arXiv:2603.15031},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
