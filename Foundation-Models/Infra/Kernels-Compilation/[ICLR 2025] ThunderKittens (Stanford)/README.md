# ThunderKittens: Simple, Fast, and Adorable AI Kernels

- **论文地址**: https://arxiv.org/abs/2410.20399
- **代码 / 项目主页**: [GitHub (`HazyResearch/ThunderKittens`)](https://github.com/HazyResearch/ThunderKittens)
- **发布日期 / 机构**: 2024-10（ICLR 2025），Stanford University
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Kernels-Compilation](../README.md) 的**轻量级 Tile 内核 DSL**：用极少数面向 GPU 三层硬件层级的可编程原语替代动辄数千行的 CUTLASS 模板嵌套。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

将 GPU 内核开发收敛为「16×16 Warp Tile 数据结构 + 线程块 LCSF 异步重叠模板 + Grid 持久化/L2 复用」，在 H100 上以极简代码追平甚至超越手写旗舰内核。

## 核心机制与主要结论

- **Warp 级 16×16 Matrix Tile**：把寄存器/共享内存布局封装为受管 tile，暴露类似 PyTorch 的块级张量与矩阵乘语义，天然适配 Tensor Core 尺寸。
- **Thread-Block 级 LCSF 模板**：针对 Load–Compute–Store–Finish 模式自动编排 producer/consumer warp 组异步重叠加同步，大幅降低手写 `WGMMA`/`TMA` 心智负担。
- **Grid 级持久化调度与实验表现**：在 H100 80GB SXM（CUDA 12.6）上，GEMM 与注意力前向推理追平 cuBLAS / FlashAttention-3；注意力反向传播超越最强基线 **10%–40%**，状态空间模型（SSM）提速 **8×**，线性注意力提速 **14×**。

## 对我们的用处

- 理解新型线性/混合注意力（如 Gated DeltaNet、KDA、SSM）与端侧内核融合（megakernel）如何高效落地 Tensor Core 的必备基础设施参考。

## BibTeX

```bibtex
@inproceedings{spector2025thunderkittens,
  title={ThunderKittens: Simple, Fast, and Adorable AI Kernels},
  author={Spector, Benjamin F. and Arora, Simran and Singhal, Aaryan and Fu, Daniel Y. and R{\'e}, Christopher},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025},
  eprint={2410.20399},
  archivePrefix={arXiv}
}
```
