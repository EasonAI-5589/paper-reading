# Hierarchical Sparse Attention Done Right: Toward Infinite Context Modeling

- **论文**: Hierarchical Sparse Attention Done Right: Toward Infinite Context Modeling
- **作者**: Xiang Hu, Xinyu Wei, Hao Gu, Minshen Zhang, Tian Liang 等（含 Haitao Mi, Leo Liang）
- **机构**: Tencent Hunyuan
- **发表**: arXiv 预印本（2026-07-03）
- **arXiv / DOI**: [arXiv:2607.02980](https://arxiv.org/abs/2607.02980)
- **代码**: 暂未在 arXiv 摘要披露代码链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.02980`，见 [zotero/README.md](../../../zotero/README.md)）

腾讯 `Tencent HY LLM Frontier`（密海涛 / Leowei Liang 组）针对分块稀疏注意力选块不准痛点提出的端到端方案 **Hierarchical Landmark Sparse（HiLS）Attention**（`2026-07`）。`HiLS` 将注意力分层解耦：每个查询独立在召回的各分块内计算局部注意力，再按**分块检索得分直接融合各块输出**；因检索得分直接进入前向注意力公式，从而能够**在语言建模损失（LM loss）下端到端联合训练检索器与稀疏注意力**。实测域内持平或反超全注意力，更实现**超过训练长度 64× 的超长外推（90% 检索准确率）**，且现有全注意力底座经轻量续训即可低成本无缝转接为 `HiLS-Attention`。

**与主题的关系**: 腾讯混元提交的稀疏注意力答卷，与 DeepSeek `DSA/CSA2`（[V4.1-Flash](../%5BArxiv%202609.19969%20TR%5D%20DeepSeek-V4.1-Flash%20%28DeepSeek%29%20%E2%AD%90/)）、阿里 `QSA`（[Qwen3.8-Next](../%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/)）并列比较，并直接支撑其团队在 [Agent/RSI](../../../Agent/Harness-RSI/) 的长程终端任务闭环。

## 对我们的用处

- **检索得分进前向融合 → LM loss 端到端学分块检索 + >64× 长度外推**：且支持现有稠密模型轻量续训改造，工程落地门槛低。

## BibTeX

```bibtex
@article{hu2026hils,
  title={Hierarchical Sparse Attention Done Right: Toward Infinite Context Modeling},
  author={Hu, Xiang and Wei, Xinyu and Gu, Hao and others},
  journal={arXiv preprint arXiv:2607.02980},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
