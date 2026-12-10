# VR-SparseQuant: Accurate FP4 Quantization with 2:4 Sparsity on Vera Rubin

- **论文地址**: https://arxiv.org/abs/2611.25717
- **代码 / 项目主页**: 暂未在论文首页披露代码链接
- **发布日期 / 机构**: 2026-11，Nebius Applied AI / MIT
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Quantization](../README.md) 中**瞄准 NVIDIA 下一代 Vera Rubin (`VRFP4`: E2M1 + direct UE5M3 block scaling) 原生 2:4 稀疏 FP4 Tensor Core 硬件特征**的软硬协同低比特工作。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

利用 Vera Rubin 硬件原生的 **2:4 紧凑逐元素稀疏 FP4（VRFP4）** 指令，将单次稠密 W4A4 激活比特与非零乘加预算拆分为两条可重叠稀疏微流对高误差离群激活做精准细化，在 Nemotron/MiniMax/DeepSeek 上大幅拉低困惑度同时相比 BF16 内核提速高达 **3.1×**。

## 核心机制与主要结论

- **双稀疏微流叠加机制（Dual Overlapping 2:4 Streams）**：保持总非零 FP4 值数量与算术量严格等于普通稠密 W4A4（两条互补 2:4 稀疏激活流对大误差坐标用更高精度第二流补差），用纯架构算术位预算交换大幅降噪，省去运行时在线重排。
- **离线标度比校准 + 共享权重 GEMM 核**：离线贪心分配激活通道并确定双流缩放比 $S_1/S_2$，通过复用权重的融合 GEMM 内核在单次遍历内同时累加双稀疏流，充分利用 `UE5M3` 直接指数块缩放特性。
- **跨原生模型与多模态实测**：涵盖 BF16 起始的 `Qwen3.5-4B`、`Nemotron-3-Nano-30B-A3B`（PPL 相对稠密 W4A4 显著下降）、原生低比特 `GPT-OSS-20B` / `MiniMax-M3.1-Flash` / `DeepSeek-V4.1-Flash` 及 `Qwen3-VL-32B-Instruct` 视觉-语言联合量化；GEMM 内核相比 BF16 提速 **1.7×–3.1×**，MoE 内核提速 **1.4×–2.7×**。

## 对我们的用处

- 代表前沿低比特量化已经紧贴 Hopper → Blackwell (`NVFP4`) → Vera Rubin (`VRFP4` + 2:4 Sparse FP4) 最新硬件指令演化，并首次系统把多模态 VLM 纳入同一套双稀疏 W4A4 框架。

## BibTeX

```bibtex
@article{khaki2026vrsparsequant,
  title={VR-SparseQuant: Accurate FP4 Quantization with 2:4 Sparsity on Vera Rubin},
  author={Khaki, Samir and Wang, Wei-Chen and Han, Song and Wang, Ryan Hanrui},
  journal={arXiv preprint arXiv:2611.25717},
  year={2026}
}
```
