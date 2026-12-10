# MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism

- **论文地址**: https://arxiv.org/abs/2504.02263
- **代码 / 项目主页**: 暂未在论文首页披露代码链接
- **发布日期 / 机构**: 2025-04（SIGCOMM 2025），ByteDance Seed / Peking University
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Serving-KV](../README.md) 中面向**超大规模 MoE 模型细粒度层内 AF 分离服务（Attention–FFN Disaggregation）**的代表性工作。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

突破整请求级 PD 分离局限，在 MoE 每一层内将高显存/高 KV 需求的 Attention 与高权重访存稀疏的 FFN 物理拆池、异构部署，并以乒乓流水线与 M2N 通信库隐藏传输开销。

## 核心机制与主要结论

- **Attention–FFN Disaggregation（AF 分离）与异构硬件配对**：允许为 Attention 单独配置大显存带宽/容量卡（或高 TP）、为 Experts 配置大算力密度卡或独立扩缩，打破二者强绑定造成的 GPU 利用率撕裂（如在 H20 与 L40S 异构集群验证）。
- **乒乓流水线并行（Ping-Pong PP）**：将请求批拆分为多个 micro-batch 在 Attention 节点与 FFN 专家节点之间交叉往返调度，以计算完全掩盖稀疏专家路由的网络往返延迟。
- **自研 M2N（Many-to-Many）通信库**：去掉冗余 GPU-to-CPU 拷贝、群组初始化延迟与全局同步栅栏；在多套 MoE 模型与同/异构集群上取得最高 **1.90×** 单卡吞吐提升。

## 对我们的用处

- 理解稀疏 MoE 与长上下文注意力在显存带宽、通信拓扑上的物理分裂特征，对大规模低成本 Serving 架构选型极为关键。

## BibTeX

```bibtex
@inproceedings{zhu2025megascaleinfer,
  title={MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism},
  author={Zhu, Ruidong and Jiang, Ziheng and Jin, Chao and Wu, Peng and Stuardo, Cesar A. and Wang, Dongyang and Zhang, Xinlei and Zhou, Huaping and Wei, Haoran and Cheng, Yang and Xiao, Jianzhe and Zhang, Xinyi and Liu, Lingjun and Lin, Haibin and Chang, Li-Wen and Ye, Jianxi and Yu, Xiao and Liu, Xuanzhe and Jin, Xin and Liu, Xin},
  booktitle={Proceedings of the ACM SIGCOMM Conference (SIGCOMM)},
  year={2025},
  eprint={2504.02263},
  archivePrefix={arXiv}
}
```
