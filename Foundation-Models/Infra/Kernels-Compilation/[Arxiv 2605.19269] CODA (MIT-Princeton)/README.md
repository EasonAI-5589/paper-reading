# CODA: Rewriting Transformer Blocks as GEMM-Epilogue Programs

- **论文地址**: https://arxiv.org/abs/2605.19269
- **代码 / 项目主页**: [GitHub (`HanGuo97/coda-kernels`)](https://github.com/HanGuo97/coda-kernels)
- **发布日期 / 机构**: 2026-05，MIT / Princeton University / Together AI / Meta
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Kernels-Compilation](../README.md) 中**代数重参数化 + GEMM Epilogue 融合**的代表工作，同时验证了受约束原语对人类工程师与 LLM 编码代理的友好性。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

通过代数等价重写将 Transformer 训练前/反向中的 RMSNorm、SwiGLU、RoPE、残差与归约等访存受限算子压进正在片上驻留的 GEMM Epilogue 中，直接砍掉中间 HBM 读写。

## 核心机制与主要结论

- **固定 GEMM Mainloop + 可组合 Epilogue 原语**：固定高度优化的 GEMM 主循环，仅暴露缩放、归约、逐对变换与累加四类受限原语，保证片上输出 tile 未写回全局内存前完成周围访存算子。
- **人写与 Coding Agent 协同验证**：作者同时测试人类程序员实现与 Claude Code 基于规格和日志自动生成的 CODA 内核，对比 cuBLAS+`torch.compile`、Liger Kernel 与 FlashInfer。
- **实测结果**：在 TorchTitan `d=2048/4096/8192` 的 Transformer++ 全层前向、反向以及 `GEMM-Residual-RMS-GEMM-SwiGLU/RoPE` 融合片段中取得稳定端到端加速，验证「窄而强结构」抽象同时利好编译器与 Agent 代码生成。

## 对我们的用处

- 揭示「给 Agent 提供受硬件边界约束的窄语义原语」比让 LLM 裸写自由 CUDA 更容易稳定产出超越手写库的性能。

## BibTeX

```bibtex
@article{guo2026coda,
  title={CODA: Rewriting Transformer Blocks as GEMM-Epilogue Programs},
  author={Guo, Han and Zhang, Jack and Menon, Arjun and Guessous, Driss and Thakkar, Vijay and Kim, Yoon and Dao, Tri},
  journal={arXiv preprint arXiv:2605.19269},
  year={2026}
}
```
