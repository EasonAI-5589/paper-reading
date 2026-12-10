# DualPath: Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference

- **论文地址**: https://arxiv.org/abs/2602.21548
- **代码 / 项目主页**: 暂未在论文首页披露代码链接（基于内部框架 + 开源 [3FS](https://github.com/deepseek-ai/3FS) / [FlashMLA](https://github.com/deepseek-ai/FlashMLA) / [DeepEP](https://github.com/deepseek-ai/DeepEP)）
- **发布日期 / 机构**: 2026-02，Peking University / Tsinghua University / DeepSeek-AI
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Serving-KV](../README.md) 中直击**多轮 Agent 推理外置 KV-Cache 存储 NIC 带宽瓶颈**的突破性系统。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

针对多轮 Agent 命中率高达 `>=95%` 导致「Prefill 存储网卡打满、Decode 存储网卡闲置」的不对称瓶颈，首创「Storage→Decode→RDMA→Prefill」双路径加载机制，扩展至千卡级。

## 核心机制与主要结论

- **双路径 KV-Cache 加载（Dual-Path Loading）**：在传统 Storage→Prefill 之外打通 Storage→Decode 旁路——先借 Decode 节点闲置的 400Gbps 存储 NIC 从 3FS 读入 KV，再经隔离的计算 RDMA 网卡零阻塞写入 Prefill 节点（逐层读取，绕开与算子通信互抢带宽）。
- **CNIC 流量隔离与全局负载调度**：全局调度器实时感知存储读队列与计算负载动态切换路径，确保延迟敏感 Decode 计算通信不被 KV 搬运干扰。
- **大规模实测（DeepSeek-V3.2 660B / 27B 与 Qwen2.5-32B）**：基于 3FS 与 `io_uring` 旁路验证到 **1,152 GPU（48P96D）** 规模，离线批量推理最高提升 **1.87×** 吞吐，在线多轮 Agent 服务平均提升 **1.96×** 每秒运行轮数。

## 对我们的用处

- 精准刻画了多轮 Tool-Use/Coding Agent 的核心 I/O 特征（多轮、短追加、>=95% 前缀命中、极重外置存储读取），是做 Agent 基础设施与长记忆系统的必读文献。

## BibTeX

```bibtex
@article{wu2026dualpath,
  title={DualPath: Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference},
  author={Wu, Yongtong and Chen, Shaoyuan and Zhong, Yinmin and Huang, Rilin and Tan, Yixuan and Zhang, Wentao and Zhang, Liyue and Zhou, Shangyan and Liu, Yuxuan and Zhou, Shunfeng and Zhang, Mingxing and Jin, Xin and Huang, Panpan},
  journal={arXiv preprint arXiv:2602.21548},
  year={2026}
}
```
