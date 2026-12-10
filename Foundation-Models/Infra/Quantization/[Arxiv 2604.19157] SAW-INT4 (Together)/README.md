# SAW-INT4: System-Aware 4-Bit KV-Cache Quantization for Real-World LLM Serving

- **论文地址**: https://arxiv.org/abs/2604.19157
- **代码 / 项目主页**: [GitHub (`togethercomputer/saw-int4`)](https://github.com/togethercomputer/saw-int4)
- **发布日期 / 机构**: 2026-04，Together AI
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Quantization](../README.md) 中针对**真实 Paged 推理系统约束下 4-bit KV-Cache 最小可落地设计**的系统实证论文。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

在严格遵守真实服务的 Paged 内存布局、规则访存与算子融合约束下受控对比 5 类 4-bit KV 量化路线，发现「**Token-wise INT4 + 块对角 Hadamard 旋转（BDR）+ 融合内核**」就是几乎无损且零吞吐损失的最简解。

## 核心机制与主要结论

- **真实 Serving 约束剔除伪增益**：揭露大量离线精度很高的通道级混合方案、向量量化或逐层复杂 Hessian 方案因破坏 Paged 连续布局、需要动态重排或高昂反量化开销，在实际系统吞吐上反而劣化。
- **Token-wise INT4 + Block-Diagonal Hadamard（BDR）**：利用块对角正交旋转抚平 token 特征极值同时把旋转矩阵融合进 `q` 投影与注意力读取内核，保持规则内存排版、KV 内存立减 **4×**。
- **H100 端到端对比（Qwen3-8B / GLM-4.7 358B）**：恢复绝大部分朴素 INT4 丢失的模型精度（比复杂 Hessian/VQ 方案几乎零端到端损失），同时与裸 INT4 内核吞吐持平，成为真实部署的高性价比默认解（也作同目录 [SealKV](../%5BArxiv%202612.02036%5D%20SealKV%20%28Princeton-Amazon%29/) 的核心对比基线）。

## 对我们的用处

- 写了一篇堪称标杆的系统反思：内核微基准与离线 PPL 不代表真实服务 TPS/TTFT 收益，必须在真实分页内存约束下做设计收敛。

## BibTeX

```bibtex
@article{jia2026sawint4,
  title={SAW-INT4: System-Aware 4-Bit KV-Cache Quantization for Real-World LLM Serving},
  author={Jia, Jinda and Li, Jisen and Zhou, Zhongzhu and Heo, Jung Hwan and Wang, Jue and Dao, Tri and Song, Shuaiwen Leon and Athiwaratkun, Ben and Xu, Chenfeng and Zhang, Tianyi and Wu, Xiaoxia},
  journal={arXiv preprint arXiv:2604.19157},
  year={2026}
}
```
