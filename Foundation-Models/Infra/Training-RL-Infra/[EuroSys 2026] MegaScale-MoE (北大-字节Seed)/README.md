# MegaScale-MoE: Large-Scale Communication-Efficient Training of Mixture-of-Experts Models in Production

- **论文地址**: https://arxiv.org/abs/2505.11432
- **代码 / 项目主页**: 暂未在论文首页披露代码链接
- **发布日期 / 机构**: 2025-05（EuroSys 2026），Peking University / ByteDance Seed
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Training-RL-Infra](../README.md) 中**千卡级大规模 MoE 预训练通信压缩与计算重叠生产系统**，与服务侧 [MegaScale-Infer](../../Serving-KV/%5BSIGCOMM%202025%5D%20MegaScale-Infer%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29/) 及多模态训练 [MegaScale-Omni](../%5BArxiv%202605.08962%5D%20MegaScale-Omni%20%28%E5%AD%97%E8%8A%82Seed-%E4%B8%8A%E4%BA%A4%29/) 构成 ByteDance Seed 基础设施全景。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

直面 Hopper 千卡集群上 MoE 通信占据前向 43.6%、整训 32% 时间的瓶颈，联合定制 Attention/FFN 分离并行策略、算子内/间全层级通信重叠与低比特通信压缩，352B MoE 达 Megatron-LM 的 **1.88×**。

## 核心机制与主要结论

- **层内差异化并行**：分别为同一层的 Attention 与稀疏 MoE FFN 选择独立的最优通信量最低并行组合，打破传统统一 TP/EP 对其中一方的不适配。
- **算子内与算子间双向全重叠**：精细排布 All-to-All dispatch/combine 与专家 GEMM/Attention 流切分依赖，把暴露在关键路径外的通信尽数压入计算阴影。
- **面向低精度调整通信压缩模式与千卡实测**：在 **1,440 张 NVIDIA Hopper (H800) GPU** 上训练 `352B` MoE，达成 **1.41M tokens/s** 训练吞吐，相对同期社区基准 Megatron-LM 提速 **1.88×**（1T token 训练周期从 15.50 天缩短至约 8.2 天）。

## 对我们的用处

- 展示大规模稀疏 MoE 预训练通信瓶颈的量化分解（43.6% forward / 32% overall）与系统级压榨手段。

## BibTeX

```bibtex
@inproceedings{jin2026megascalemoe,
  title={MegaScale-MoE: Large-Scale Communication-Efficient Training of Mixture-of-Experts Models in Production},
  author={Jin, Chao and Jiang, Ziheng and Bai, Zhihao and Zhong, Zheng and Liu, Juncai and Li, Xiang and Zheng, Ningxin and Wang, Xi and Xie, Cong and Huang, Qi and Heng, Wen and Ma, Yiyuan and Bao, Wenlei and Zheng, Size and Peng, Yanghua and Lin, Haibin and Liu, Xuanzhe and Jin, Xin and Liu, Xin},
  booktitle={Proceedings of the European Conference on Computer Systems (EuroSys)},
  year={2026},
  eprint={2505.11432},
  archivePrefix={arXiv}
}
```
