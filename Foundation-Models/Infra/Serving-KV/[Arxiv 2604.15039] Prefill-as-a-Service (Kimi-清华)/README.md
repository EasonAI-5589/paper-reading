# Prefill-as-a-Service: KVCache of Next-Generation Models Could Go Cross-Datacenter

- **论文地址**: https://arxiv.org/abs/2604.15039
- **代码 / 项目主页**: 暂未在论文首页披露代码链接
- **发布日期 / 机构**: 2026-04，Moonshot AI (Kimi) / Tsinghua University
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Serving-KV](../README.md) 中探索**线性/混合注意力时代跨数据中心 PD 解耦与异构算力弹性调度（PrfaaS-PD）**的前瞻系统工作。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

利用新一代混合线性注意力（如 KDA/Gated DeltaNet/SWA 混排）与稀疏架构 KVCache 体积骤降的红利，把 Prefill 外包至跨数据中心普通 100Gbps 以太网连接的廉价算力池。

## 核心机制与主要结论

- **定量刻画「模型-KVCache 吞吐密度」$\Phi_{\text{kv}}$**：系统测量新一代混合与稀疏模型每 TB/s Prefill 产生的 KV 流量大幅下降，证明跨集群 KVCache 传输不再受制于 IB/RoCE 单群高速互联。
- **PrfaaS-PD 混合编排与带宽突发调度**：在本地保留部分 PD 并外挂独立 PrfaaS 集群，结合前缀缓存亲和调度、长短尾分流与跨集群带宽自适应排队控制，避免网络抖动与长尾阻塞。
- **1T 混合模型跨以太网实测**：在 `32 H200 PrfaaS + 64 H20 PD` 通过 `100Gbps` 以太网互联（仅占用约 **13%** 跨区带宽）条件下，比 `96 H20` 本地同构 PD 提升 **54%** 总吞吐并降低 **64%** P90 TTFT。

## 对我们的用处

- 将「模型层效率（混合线性注意力 / KV 稀疏）」与「跨数据中心硬件拓扑经济学」连成一线，直接论证了为什么 Foundation Model 架构演进必须配对 Infra 设计。

## BibTeX

```bibtex
@article{qin2026prefill,
  title={Prefill-as-a-Service: KVCache of Next-Generation Models Could Go Cross-Datacenter},
  author={Qin, Ruoyu and He, Weiran and Wang, Yaoyu and Li, Zheming and Xu, Xinran and Wu, Yongwei and Zheng, Weimin and Zhang, Mingxing},
  journal={arXiv preprint arXiv:2604.15039},
  year={2026}
}
```
