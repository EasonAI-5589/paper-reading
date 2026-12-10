# TideCache: Efficient Hybrid LLM Serving with Transparent Cache Management and Layer-Wise Streaming

- **论文地址**: https://arxiv.org/abs/2611.26619
- **代码 / 项目主页**: 暂未独立仓库，论文说明已基于 [SGLang](https://github.com/sgl-project/sglang) 增加约 9K 行实现
- **发布日期 / 机构**: 2026-11，MIT / ETH Zurich / UC San Diego
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Serving-KV](../README.md) 中针对**新一代混合架构模型（Global Attention + SWA/线性循环状态）在 CPU–GPU Superchip 上的透明 KV 管理引擎**。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

面向 Kimi K3 / GLM-5.3-Flash / Qwen3.8 / Ring-2.6 等混合注意力模型，在 SGLang 内通过虚拟地址不变物理重分配、利用线性层计算窗口异步流式预取全局 KV，显著提高 GB300/GH200 并发与 Agent 轮次。

## 核心机制与主要结论

- **Transparent Cache Pool（虚拟地址冻结物理重分）**：在不改动注意力内核布局与 CUDA Graph 的前提下，动态在 Global KV、SWA Cache 与循环状态（Recurrent States）间无拷贝调整 HBM 物理页配额。
- **Cache Streamer（利用有界状态层间隙异步流式预取）**：利用相邻多层线性注意力/SWA 计算期充当传输隐藏窗口，走 NVLink-C2C（Grace Hopper 900 GB/s / GB300 实测 211 GB/s H2D）按层将后续全局层 prefix KV 预取进复用的共享 GPU 槽位。
- **GB300/GH200 × 7 组混合模型配置实测**：在 ShareGPT + SemiAnalysis Claude Code 多轮 trace 下，相比 `SGLang + HiCache` 多完成最高 **2.04×** Agent 对话轮次，P50 单 token 延迟降低 **20%–59%**，Agent P50 TTFT 加速 **1.40×–3.05×**。

## 对我们的用处

- 直击 Hybrid Linear+Full Attention 旗舰模型线上服务最大的工程痛点（异构状态内存池撕裂），对长多轮 Agent 的 HBM 利用率提升极为直接。

## BibTeX

```bibtex
@article{luo2026tidecache,
  title={TideCache: Efficient Hybrid LLM Serving with Transparent Cache Management and Layer-Wise Streaming},
  author={Luo, Jinbin and Yao, Xiaozhe and Yang, Shang and Liu, Zhijian and Han, Song and Hu, Qinghao},
  journal={arXiv preprint arXiv:2611.26619},
  year={2026}
}
```
