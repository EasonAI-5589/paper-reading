# DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression

- **论文**: DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression
- **作者**: DeepSeek-AI
- **机构**: DeepSeek
- **发表**: arXiv 预印本 / 技术报告（2026-09-17）
- **arXiv / DOI**: [arXiv:2609.19969](https://arxiv.org/abs/2609.19969)
- **代码**: 模型权重：[huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.19969`，见 [zotero/README.md](../../../zotero/README.md)）

DeepSeek 团队针对长程 Agent 任务重输入、KV Cache 挤占 HBM 与 SSD 带宽的部署瓶颈推出的多模态 MoE 模型（`2026-09`）：总参数 **552B**、支持 **1M 上下文**，采用**因果编解码（Causal Encoder-Decoder, CED）**架构，使预填充仅激活 **8B** 参数而解码激活 **16B** 参数，大幅压缩输入密集型 Agent 工作负载成本。在内存压缩上，将 **Compressed Sparse Attention 2（CSA2）跨层 KV Cache 复用**与 **FP4 KV Cache** 结合，把常驻 HBM 的全局 KV 降至 **890 B/token**（约为 `DeepSeek-V4-Flash` 的 `1/4`）；再配合 **SWA Bounded Replay** 部署优化，将常驻 SSD/主机内存的持久 KV 压降至 `DeepSeek-V4-Flash` 的约 `1/8`，同时性能不降反升。模型已在 45T 多模态语料上完成预训练及完整后训练，重点覆盖文本与多模态 Agentic 场景。

**与主题的关系**: 在 [DeepSeek-V4](../%5BArxiv%202606.19348%20TR%5D%20DeepSeek-V4%20%28DeepSeek%29%20%E2%AD%90/) 基础上的极速压缩迭代版（CSA → CSA2 + FP4 KV + CED 预填充/解码非对称激活），可与运行时上下文工程（如 [Letting Models Manage Their Own Context](../../../Agent/Harness-RSI/%5BArxiv%202611.34147%20TR%5D%20Letting%20Models%20Manage%20Their%20Own%20Context%20%28NVIDIA%29%20%E2%9C%85%E2%AD%90/) 的后缀 KV 复用）对照来看模型侧与框架侧如何联合压低长程推理成本。

## 对我们的用处

- **Prefill 8B / Decode 16B 非对称激活（CED）**：直击长程 Agent 90% 成本在预填充上下文而非生成的问题，是面向 Agent 负载做底座架构裁剪的直接范例。
- **CSA2 跨层 KV 复用 + FP4 + SWA Bounded Replay**：给出 HBM（`1/4`）与 SSD 持久层（`1/8`）协同压缩的系统级指标，可直接用于长上下文 Agent 推理成本建模。

## BibTeX

```bibtex
@article{deepseek2026v41flash,
  title={DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression},
  author={{DeepSeek-AI}},
  journal={arXiv preprint arXiv:2609.19969},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
