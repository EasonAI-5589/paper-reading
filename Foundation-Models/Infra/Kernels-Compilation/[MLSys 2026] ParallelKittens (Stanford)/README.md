# ParallelKittens: Systematic and Practical Simplification of Multi-GPU AI Kernels

- **论文地址**: https://arxiv.org/abs/2511.13940
- **代码 / 项目主页**: [GitHub (`HazyResearch/ThunderKittens`)](https://github.com/HazyResearch/ThunderKittens)
- **发布日期 / 机构**: 2025-11（MLSys 2026），Stanford University
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Kernels-Compilation](../README.md) 中把 `ThunderKittens` 从单卡延伸至**单节点多卡计算—通信融合内核**的续作，衔接 [FlashQLA](../%5BArxiv%202611.32039%5D%20FlashQLA%20%28%E9%98%BF%E9%87%8CQwen%29/) 的多卡并行内核设计。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

归纳多 GPU 计算—通信重叠内核的三维设计空间（数据传输机制、资源调度与设计开销），仅用 **8 个核心原语** 与不到 **50 行设备代码** 跨 Hopper 与 Blackwell 跑赢手写基线。

## 核心机制与主要结论

- **统一多 GPU 重叠模板与 8 原语**：围绕 P2P/NVSHMEM 通信发起与 Tensor Core Tile 计算细粒度互锁，把 TP（AllGather+GEMM / GEMM+ReduceScatter）、SP（Ring/Ulysses）与 EP 的融合重写进极简框架。
- **系统消减 Launch/同步开销**：明确刻画 NVLink 带宽增速远落后于 BF16 Tensor Core 的矛盾（B200 算力相对 A100 涨 7.2× 而 NVLink 仅涨 3×），在 kernel 内直接执行细粒度通信调度而非交由主机 NCCL 分步下发。
- **8×H100 NVLink/NVSwitch 实验表现**：在 DP/TP 场景达最高 **2.33×** 加速、序列并行（SP）达 **4.08×** 加速、专家并行（EP）达 **1.22×** 加速，并已平滑迁移至 Blackwell 架构。

## 对我们的用处

- 为多卡推理与分布式强化学习中的 TP/EP 计算—通信细粒度融合提供系统化的内核设计方法论，避免纯 NCCL 分步阻塞。

## BibTeX

```bibtex
@inproceedings{sul2026parallelkittens,
  title={ParallelKittens: Systematic and Practical Simplification of Multi-GPU AI Kernels},
  author={Sul, Stuart H. and Arora, Simran and Spector, Benjamin F. and R{\'e}, Christopher},
  booktitle={Proceedings of the Conference on Machine Learning and Systems (MLSys)},
  year={2026},
  eprint={2511.13940},
  archivePrefix={arXiv}
}
```
