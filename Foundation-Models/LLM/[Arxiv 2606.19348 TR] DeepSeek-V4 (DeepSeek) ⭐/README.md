# DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence

- **论文**: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence
- **作者**: DeepSeek-AI
- **机构**: DeepSeek
- **发表**: arXiv 预印本 / 技术报告（2026-04-26）
- **arXiv / DOI**: [arXiv:2606.19348](https://arxiv.org/abs/2606.19348)
- **代码**: 模型合集：[huggingface.co/collections/deepseek-ai/deepseek-v4](https://huggingface.co/collections/deepseek-ai/deepseek-v4)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.19348`，见 [zotero/README.md](../../../zotero/README.md)）

DeepSeek-V4 系列预发布技术报告（`2026-04`），包含 **DeepSeek-V4-Pro（1.6T 总参 / 49B 激活）** 与 **DeepSeek-V4-Flash（284B 总参 / 13B 激活）** 两大 MoE 模型，均原生支持 **100 万（1M）token 上下文**。架构与优化核心实现三大升级：（1）采用结合 **Compressed Sparse Attention（CSA）** 与 **Heavily Compressed Attention（HCA）** 的混合注意力架构；（2）引入 **Manifold-Constrained Hyper-Connections（mHC）** 重构残差拓扑以兼顾表达力与大规模训练稳定性；（3）采用 **Muon 优化器**加速收敛并提升稳定性。两款模型在超过 32T 高质量多模态/多样化 token 上预训练并完成全套后训练：`DeepSeek-V4-Pro-Max` 刷新开源模型 SOTA，且在 1M 上下文下相对 `DeepSeek-V3.2` 单 token 推理 FLOPs 降至 **27%**、KV Cache 降至 **10%**。

**与主题的关系**: 上承 [DeepSeek-V3.2](../%5BArxiv%202512.02556%20TR%5D%20DeepSeek-V3.2%20%28DeepSeek%29%20%E2%AD%90/)，并在系统层落地了 DeepSeek 同期的底层架构组件 [mHC](../%5BArxiv%202512.24880%5D%20mHC%20%28DeepSeek%29%20%E2%AD%90/) 与推理投机加速系统 [DSpark](../../Infra/Serving-KV/%5BArxiv%202607.05147%5D%20DSpark%20%28DeepSeek-%E5%8C%97%E5%A4%A7%29/)，也是 [DeepSeek-V4.1-Flash](../%5BArxiv%202609.19969%20TR%5D%20DeepSeek-V4.1-Flash%20%28DeepSeek%29%20%E2%AD%90/) 的基线对照世代。

## 对我们的用处

- **百万上下文常态化运行基线**：1M 窗口下推理算力降至前代 `27%`、KV 降至 `10%`，为长程科研/编码 Agent 与测试时扩展提供真实可用的开源底座。
- **Muon + mHC + CSA/HCA 三位一体**：为对比大厂下一代稀疏注意力（DeepSeek CSA/HCA vs Kimi KDA vs Qwen QSA）提供完整工程锚点。

## BibTeX

```bibtex
@article{deepseek2026v4,
  title={DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence},
  author={{DeepSeek-AI}},
  journal={arXiv preprint arXiv:2606.19348},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
