# MegaScale-Omni: A Hyper-Scale, Workload-Resilient System for MultiModal LLM Training in Production

- **论文地址**: https://arxiv.org/abs/2605.08962
- **代码 / 项目主页**: 暂未在论文首页披露代码链接
- **发布日期 / 机构**: 2026-05，ByteDance Seed / Shanghai Jiao Tong University
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Training-RL-Infra](../README.md) 中**超大规模多模态大模型（MLLM）动态异构负载弹性训练系统**。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

针对多模态训练中各批次图像/视频/音频配比与序列长度剧烈波动带来的 Encoder–LLM 静态绑定撕裂，以「编码器—LLM 时空复用 + 解耦长短序列并行」在数千卡生产集群提速 **1.27×–7.57×**。

## 核心机制与主要结论

- **Encoder–LLM 资源复用（Multiplexing）与解耦并行**：同一批卡上分别为视觉/音频 Encoder 采用适配变长输入的长短序列并行、为 LLM Backbone 配置 5D 并行，避免双阶段相互空闲等待。
- **动态负载数据重排序与就地 Resharding**：在线根据当前混配比例（文本/图像/视频/音频三模态）重排样本组并在阶段间无缝重切分张量，抑制多卡长尾等待与 OOM。
- **Cluster-A (512 GPU) 与数千卡生产实测**：覆盖 `ViT-1B/2.4B/10B + LLaMA-12B/70B / GPT-175B` 及音视频三模态工作负载，吞吐超越现有主流 MLLM 训练框架 **1.27×–7.57×**。

## 对我们的用处

- 填补了「多模态/长视频大模型预训练与对齐 Infra」的系统盲区——解释了为什么多模态动态分桶和视觉编码解耦在工程上与文本 LLM 截然不同。

## BibTeX

```bibtex
@article{xue2026megascaleomni,
  title={MegaScale-Omni: A Hyper-Scale, Workload-Resilient System for MultiModal LLM Training in Production},
  author={Xue, Chunyu and Chen, Yangrui and Jiang, Jianyu and Zheng, Ningxin and Feng, Junda and Chen, Jingji and Zhao, Shixiong and Yan, Shen and Lin, Yi and Shi, Lei and Wang, Zanbo and Luo, Lishu and Wu, Faming and Lin, Haibin and Liu, Xin and Peng, Yanghua and Chen, Quan},
  journal={arXiv preprint arXiv:2605.08962},
  year={2026}
}
```
