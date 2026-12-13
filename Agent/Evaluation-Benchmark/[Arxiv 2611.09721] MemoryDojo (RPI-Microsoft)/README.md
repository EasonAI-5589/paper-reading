# MemoryDojo: Benchmarking Poisoning Through LLM Agent Memory

- **论文**: MemoryDojo: Benchmarking Poisoning Through LLM Agent Memory
- **作者**: David H. Yang, Blake Bullwinkel, Amanda Minnich, Mohammad Mohammadi Amiri, Giorgio Severi
- **机构**: Rensselaer Polytechnic Institute (RPI)、Microsoft
- **发表**: arXiv 预印本（2026-11-06）
- **arXiv / DOI**: [arXiv:2611.09721](https://arxiv.org/abs/2611.09721)
- **代码**: 暂未见官方开源代码
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.09721`，见 [zotero/README.md](../../../zotero/README.md)）

在跨会话长程智能体中，单次会话遭遇的恶意或污染信息可能经由外置记忆系统持久化并在后续会话中被检索触发，但不同记忆系统对信息的归纳、索引与召回策略差异很大。本文提出统一追踪投毒信息在跨会话记忆中全生命周期传播的基准 **MemoryDojo**：包含覆盖 4 大领域的 `155` 条跨会话长程轨迹，支持横向评测 `5` 类不同记忆架构，并提出记忆感知投毒优化机制。实测表明所有受测记忆系统均存在不同程度的记忆投毒脆弱性，且具体下游危害显著依赖记忆处理与检索架构。

**与主题的关系**: 归属 [Agent/Evaluation-Benchmark](../) 方向 1，面向跨会话外置记忆系统的安全投毒与污染扩散评测基准（与 [Agent/Memory](../../Memory/) 的 `State-Contamination`、`MIMPA` 形成评测–机制呼应）。

## 对我们的用处

- 为多智能体分级记忆架构提供跨会话污染生命周期评测基准，检验作用域隔离与验证器准入门控是否真正阻断跨会话毒化传播。

## BibTeX

```bibtex
@article{yang2026memorydojo,
  title={MemoryDojo: Benchmarking Poisoning Through LLM Agent Memory},
  author={Yang, David H. and Bullwinkel, Blake and Minnich, Amanda and Amiri, Mohammad Mohammadi and Severi, Giorgio},
  journal={arXiv preprint arXiv:2611.09721},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
