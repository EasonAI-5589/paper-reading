# FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision

- **论文地址**: https://arxiv.org/abs/2407.08608
- **代码 / 项目主页**: [GitHub (`Dao-AILab/flash-attention`)](https://github.com/Dao-AILab/flash-attention)
- **发布日期 / 机构**: 2024-07（NeurIPS 2024），Colfax Research / Meta / NVIDIA / Georgia Tech / Princeton University / Together AI
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Kernels-Compilation](../README.md) 方向的**底层算子核心里程碑**：在 Hopper (`H100`) 上首次把 Tensor Core 异步 `WGMMA` 与 `TMA` 数据搬运、warp 专职重叠、块内 `GEMM-Softmax` 交错流水与块级 FP8 不相干量化系统性打通。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

面向 Hopper 架构重构精确注意力内核，利用 Warp-Specialization 与异步流水线把 H100 利用率从 FlashAttention-2 的 **35%** 拉升至 FP16 **740 TFLOPs/s（75% 利用率）** 与 FP8 **~1.2 PFLOPs/s**。

## 核心机制与主要结论

- **Warp-Specialization 异步重叠**：借助 Hopper TMA 异步加载与 `WGMMA`，将生产者与消费者 warp 组解耦，在计算当下块时预取下一块 KV。
- **块内 GEMM–Softmax 交错流水（Interleaving）**：将低吞吐的指数与 softmax 非矩阵运算隐藏在异步块矩阵乘之后，消除串行等待气泡。
- **FP8 块级量化与不相干处理（Incoherent Processing）**：在 FP8 (`e4m3`) 下通过正交随机旋转与按块缩放把长上下文注意力数值误差比基线 FP8 降低 **2.6×**，实测 FP16 相对 FA-2 提速 **1.5–2.0×**。

## 对我们的用处

- 为长上下文 Transformer 注意力算子、FP8 低比特加速及后续线性注意力/稀疏注意力自定义 CUDA 内核提供标准的 Hopper 异步编写范式与对比基线。

## BibTeX

```bibtex
@inproceedings{shah2024flashattention3,
  title={FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision},
  author={Shah, Jay and Bikshandi, Ganesh and Zhang, Ying and Thakkar, Vijay and Ramani, Pradeep and Dao, Tri},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2024},
  eprint={2407.08608},
  archivePrefix={arXiv}
}
```
