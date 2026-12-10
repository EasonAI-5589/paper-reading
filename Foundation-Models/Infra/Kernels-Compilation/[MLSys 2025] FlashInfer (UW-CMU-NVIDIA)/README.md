# FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving

- **论文地址**: https://arxiv.org/abs/2501.01005
- **代码 / 项目主页**: [GitHub (`flashinfer-ai/flashinfer`)](https://github.com/flashinfer-ai/flashinfer) · [项目主页](http://flashinfer.ai)
- **发布日期 / 机构**: 2025-01（MLSys 2025），University of Washington / NVIDIA / Perplexity AI / Carnegie Mellon University
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Kernels-Compilation](../README.md) 的**推理服务注意力内核引擎**：是 SGLang、vLLM 与 MLC-Engine 等主流推理框架的底层注意力执行底座。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

通过 Block-Sparse BSR/Ragged 统一表示 KV-Cache 异构存储（PagedAttention / Radix Tree / 树状投机解码），结合 JIT 内核定制与 CUDA Graph 兼容调度，全场景提速 LLM 服务。

## 核心机制与主要结论

- **统一 Block-Sparse 与可组合 KV 格式**：用同一抽象消除前缀共享、分页内存与稀疏注意力间的冗余拷贝与格式碎片。
- **JIT 可定制注意力模板**：支持在编译期将自定义掩码、RoPE 变体与高精度/低比特解码参数直接特化进 CUDA 内核。
- **CUDA Graph 兼容负载均衡调度**：在动态变化的用户请求长度下动态划分工作单元而不破坏静态 CUDA Graph 执行；集成进 SGLang v0.3.4 后，在 A100/H100 上相对基线编译器后端降低 **29%–69%** token 间延迟（ITL），长上下文降低 **28%–30%** 延迟，并行生成提速 **13%–17%**。

## 对我们的用处

- 理解 KV-Cache 异构格式统一、前缀共享（Radix/Paged）算子化实现以及推理引擎内核层抽象接口的第一手系统参考。

## BibTeX

```bibtex
@inproceedings{ye2025flashinfer,
  title={FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving},
  author={Ye, Zihao and Chen, Lequn and Lai, Ruihang and Lin, Wuwei and Zhang, Yineng and Wang, Stephanie and Chen, Tianqi and Kasikci, Baris and Grover, Vinod and Krishnamurthy, Arvind and Ceze, Luis},
  booktitle={Proceedings of the Conference on Machine Learning and Systems (MLSys)},
  year={2025},
  eprint={2501.01005},
  archivePrefix={arXiv}
}
```
