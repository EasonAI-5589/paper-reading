# KDA+: Understanding and Mitigating Recurrent State Instability

- **论文**: KDA+: Understanding and Mitigating Recurrent State Instability
- **作者**: Xichong Zhang, Xixuan Hao, Zhichen Liu, Le Zhou, Zeyu Zhang 等（含 Jianlin Su, Zhiyu Li）
- **机构**: Moonshot AI (Kimi)
- **发表**: arXiv 预印本（2026-11-25）
- **arXiv / DOI**: [arXiv:2611.34051](https://arxiv.org/abs/2611.34051)
- **代码**: 暂未在 arXiv 摘要披露代码链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.34051`，见 [zotero/README.md](../../../zotero/README.md)）

月之暗面（Kimi，苏剑林等）于 `2026-11` 针对线性注意力在超长上下文训练中的爆栈不稳问题发布的最新理论与架构突破 `KDA+`。工作精确定位了 `Gated DeltaNet-2（GDN-2）` 长窗训练崩溃的数学根因：擦除操作中读取方向与修改方向不对称，产生非正规擦除算子（non-normal erase operators），其方向增益跨 token 累积会导致即便没有新写入也触发递归状态的指数爆炸。基于此，团队在 `Kimi Delta Attention（KDA）` 对称 delta 更新基础上，引入**独立通道级擦除与写入门控**以保持非扩张状态传播，并用衰减调节残差写入留住表达灵活性，理论上证明递归状态增长满足 **$O(\sqrt{T})$ 上界**且保留 chunkwise 并行计算；1.6B 实验下 `KDA+` 消除不稳，纯递归设置 128K RULER 相比 GDN-2 暴涨 **`+6.80` 分**。

**与主题的关系**: 在 [Kimi K3](../%5BArxiv%202607.24653%20TR%5D%20Kimi-K3%20%28Kimi%29%20%E2%AD%90/) 核心线性模块 `KDA` 基础上解决长程数值稳定性的直接续作，与阿里选用 `GDN` 的 [Qwen3.8-Next](../%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 及 [FlashQLA](../../Infra/Kernels-Compilation/%5BArxiv%202611.32039%5D%20FlashQLA%20%28%E9%98%BF%E9%87%8CQwen%29/) 正面对齐线性注意力演进前沿（可对照 [Agent/Memory](../../../Agent/Memory/) 中的 `TTT` / `Titans` 状态更新机制）。

## 对我们的用处

- **$O(\sqrt{T})$ 递归状态上界**：从算子正规性根除线性注意力长上下文爆炸风险，同时直接对比了 KDA 路线与 GDN 路线的优劣边界。

## BibTeX

```bibtex
@article{zhang2026kdaplus,
  title={KDA+: Understanding and Mitigating Recurrent State Instability},
  author={Zhang, Xichong and Hao, Xixuan and Liu, Zhichen and others},
  journal={arXiv preprint arXiv:2611.34051},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
