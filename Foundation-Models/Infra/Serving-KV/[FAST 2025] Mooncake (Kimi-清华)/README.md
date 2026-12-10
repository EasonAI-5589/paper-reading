# Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving

- **论文地址**: https://arxiv.org/abs/2407.00079
- **代码 / 项目主页**: [GitHub (`kvcache-ai/Mooncake`)](https://github.com/kvcache-ai/Mooncake)（含 Kimi 真实负载 trace 与存储引擎）
- **发布日期 / 机构**: 2024-07（FAST 2025 Best Paper），Moonshot AI (Kimi) / Tsinghua University
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Serving-KV](../README.md) 中**工业级 PD 分离 + KVCache 为中心调度架构**的代表，同团队后续在跨数据中心扩展出了 [Prefill-as-a-Service](../%5BArxiv%202604.15039%5D%20Prefill-as-a-Service%20%28Kimi-%E6%B8%85%E5%8D%8E%29/)。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

以全球首套大规模分布式 KVCache 池为核心统筹 Prefill 与 Decode 隔离集群，复用空闲 CPU/DRAM/SSD 内存，并首创过载预测早拒策略最大化有效 Goodput。

## 核心机制与主要结论

- **KVCache-centric 分离式架构与 Conductor**：不仅将 Prefill（算力敏感）与 Decode（访存带宽敏感）物理隔离，还构建跨节点的分布式 CPU/DRAM/SSD KV 缓存池（Messenger 通过 RDMA 传输 KV 块），优先按缓存局部性而不是单纯队列长度调度。
- **预测式早拒（Prediction-Based Early Rejection）**：面对 Kimi 真实生产长上下文突增过载，提前预测请求在当前负载均衡下能否满足 TTFT/TBT SLO，避免无效 prefill 耗尽算力后超时弃置造成雪崩。
- **生产实测数据**：在满足严格 TTFT/TBT SLO 的仿真场景中有效吞吐最高提升 **525%**；在 Kimi 线上真实长上下文负载下使单集群可服务请求量提升 **75%**。

## 对我们的用处

- 理解工业界长上下文 MaaS 服务的真实 SLA 约束、PD 调度与分层 KV 存储基准设计的核心系统范本。

## BibTeX

```bibtex
@inproceedings{qin2025mooncake,
  title={Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving},
  author={Qin, Ruoyu and Li, Zheming and He, Weiran and Zhang, Mingxing and Wu, Yongwei and Zheng, Weimin and Xu, Xinran},
  booktitle={USENIX Conference on File and Storage Technologies (FAST)},
  year={2025},
  eprint={2407.00079},
  archivePrefix={arXiv}
}
```
