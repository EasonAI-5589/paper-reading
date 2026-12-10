# CAKE: Compiler–Agent Co-Design for Frontier Kernel Evolution

- **论文地址**: https://arxiv.org/abs/2608.12629
- **代码 / 项目主页**: 暂未独立仓库，4 项核心优化已提交上游 FlashInfer PR（[#4262](https://github.com/flashinfer-ai/flashinfer/pull/4262) · [#4274](https://github.com/flashinfer-ai/flashinfer/pull/4274) · [#4279](https://github.com/flashinfer-ai/flashinfer/pull/4279) · [#4287](https://github.com/flashinfer-ai/flashinfer/pull/4287)）
- **发布日期 / 机构**: 2026-08，NVIDIA / Carnegie Mellon University
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Kernels-Compilation](../README.md) 中**编译器—智能体协同演化（Compiler–Agent Co-Design）**的前沿工作，与同目录精读 [muSmith](../%5BArxiv%202612.02898%5D%20muSmith%20%28NVIDIA-UToronto%29%20%E2%9C%85/) 形成「内核 IR 级演化」与「整机 Serving 引擎自动化工厂」双璧对照。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

打破现有内核 Agent「把编译器当黑盒」的瓶颈，让 Agent 直接编写显式表达硬件调度与同步契约的 Typed **Cake IR**，形成「内核演进（内循环）+ 编译器/IR 能力补全（外循环）」双闭环。

## 核心机制与主要结论

- **Agent 友好的硬件显式 Cake IR**：既不像 Tile DSL 掩盖 warp specialization / barrier 编排 / 内存层级放置，也不像底层 CUDA/PTX 那样要求复杂手动布局微积分，静态验证器能精准定位是哪条决策触发了硬件契约违反或管线停顿。
- **跨 Ampere–Blackwell 演进与调度泛化分离**：先针对单 shape 演进出最优策略，再单独经过泛化与 dispatcher 分发阶段集成进生产库。
- **生产级实测结果**：在 B200 上超越已调优的 `FlashMLA` 基准取得中位 **1.144×** 加速（对比直接写 CUDA/PTX 的 `0.928×`）；Kimi Delta Attention (`KDA`) 达到官方 `FlashKDA` **2.05×** 几何平均加速并在端到端服务中验证；KNN/KMeans 跨越 400+ shape 提速 **1.42×–2.12×**。

## 对我们的用处

- 直接示范「Harness/编译器应向 Agent 暴露可归因的结构化反馈与显式中间表示」——对 Agent 自动系统调优、代码评测及自演化 Harness 极具方法论启发。

## BibTeX

```bibtex
@article{ye2026cake,
  title={CAKE: Compiler--Agent Co-Design for Frontier Kernel Evolution},
  author={Ye, Zihao and Huang, Yingyi and Jin, Hongyi and Hou, Bohan and Shao, Junru and Yu, Zhongming and Chen, Jinqi and Cowan, Meghan and Cao, Shiyi and Xing, Shanli and Chen, Hanfeng and Grover, Vinod and Chen, Tianqi and Ceze, Luis},
  journal={arXiv preprint arXiv:2608.12629},
  year={2026}
}
```
