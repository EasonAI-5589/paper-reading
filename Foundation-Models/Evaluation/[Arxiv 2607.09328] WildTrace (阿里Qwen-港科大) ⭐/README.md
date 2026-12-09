# WildTrace: Benchmarking Natural Evidence Trails in Long-Context Reasoning

- **论文**: WildTrace: Benchmarking Natural Evidence Trails in Long-Context Reasoning
- **作者**: Zixin Chen, Peng Liu, Haobo Li, Rui Sheng 等（含 Dayiheng Liu, Huamin Qu）
- **机构**: 阿里Qwen-港科大
- **发表**: arXiv 预印本（2026-07-10，Alibaba Qwen × HKUST）
- **arXiv / DOI**: [arXiv:2607.09328](https://arxiv.org/abs/2607.09328)
- **代码**: 暂未在 arXiv 摘要披露代码链接（阿里 Qwen × HKUST）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.09328`，见 [zotero/README.md](../../../zotero/README.md)）

阿里 Qwen（刘大一恒）与港科大（屈华民）联合推出的自然长文证据追踪基准 `WildTrace`（`2026-07`）。指出传统长上下文探针（Needle-in-a-Haystack、人工插针多跳链）因插入片段分布与宿主流文体违和而极易出现统计伪像；团队在 **214 篇天然长文档**（真实技术事故调查报告、冷门文学叙事等）上构建 **481 项任务**，依托 Pearl 因果阶梯定义 **7 种文档内生证据几何结构**，采用 **Source-First 流水线**（先从原文骨架挖天然证据链再出题），并对每题施加线索必要性（删一条线索是否答不出）、证据锚定度与防污染验证。

**与主题的关系**: 为长上下文模型（如 [Qwen3.8-Next](../../../Foundation-Models/LLM/%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/)、[DeepSeek-V4](../../../Foundation-Models/LLM/%5BArxiv%202606.19348%20TR%5D%20DeepSeek-V4%20%28DeepSeek%29%20%E2%AD%90/)）与记忆系统（[Agent/Memory](../../../Agent/Memory/)）提供反“人工插针”的真实分析阅读评测尺。

## 对我们的用处

- **Source-First 先挖真实文本因果链 + 线索必要性消融门控**：构造高质量深度阅读/长程归因 Benchmark 时防止模型蒙对或靠分布差异定位线索的标准方法。

## BibTeX

```bibtex
@article{chen2026wildtrace,
  title={WildTrace: Benchmarking Natural Evidence Trails in Long-Context Reasoning},
  author={Chen, Zixin and Liu, Peng and Li, Haobo and others},
  journal={arXiv preprint arXiv:2607.09328},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
