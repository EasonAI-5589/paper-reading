# Laminar: A Scalable Asynchronous RL Post-Training Framework

- **论文地址**: https://arxiv.org/abs/2510.12633
- **代码 / 项目主页**: 暂未在论文首页披露代码链接
- **发布日期 / 机构**: 2025-10，The University of Hong Kong / ByteDance Seed
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Training-RL-Infra](../README.md) 中出自 `HybridFlow (veRL)` 原班人马的**千卡轨迹级全解耦异步 RL 后训练框架**，专门解决既有异步方案仍受制于全局参数同步锁步的问题。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

通过独立中继参数服务层（Relay Workers）取消 Actor 与所有 Rollout 间的全局同步栅栏，结合动态微调重打包与单轨迹容错，在 **1,024 卡 H800** 上实现最高 **5.48×** 训练吞吐加速。

## 核心机制与主要结论

- **Trajectory-Level Asynchrony + Relay Workers 参数中继**：每条长尾轨迹独立生成、独立消费，Rollout 引擎可随时无阻塞从轻量级中继参数服务拉取最新权重，消除全局权重同步造成的全体暂停。
- **动态重打包（Dynamic Repack）与故障隔离**：随着轨迹生成长度随训练步数不断动态演变（P99 长度往往高出 P50 一个数量级），在线重整打包并隔离单点超时/崩溃的节点而不影响其余正在演进的长轨迹。
- **128 机 1,024×H800-80GB 对比实验**：覆盖 Qwen2.5 7B/32B/72B，对比同步基线 `verl v0.5.0` 及 `AReaL v0.3.0`，取得 **1.01×–5.48×**（32B 上 **1.01×–4.52×**，千卡上限达 **5.48×**）显著吞吐收益。

## 对我们的用处

- 直观揭示了从「批级同步 (`verl`) → 批内部分异步 (`AReaL`) → 轨迹级全去锁 (`Laminar`)」的 RL 基础设施演化主线。

## BibTeX

```bibtex
@article{sheng2025laminar,
  title={Laminar: A Scalable Asynchronous RL Post-Training Framework},
  author={Sheng, Guangming and Tong, Yuxuan and Wan, Borui and Zhang, Wang and Jia, Chaobo and Wu, Xibin and Wu, Yuqi and Li, Xiang and Zhang, Chi and Peng, Yanghua and Lin, Haibin and Liu, Xin and Wu, Chuan},
  journal={arXiv preprint arXiv:2510.12633},
  year={2025}
}
```
