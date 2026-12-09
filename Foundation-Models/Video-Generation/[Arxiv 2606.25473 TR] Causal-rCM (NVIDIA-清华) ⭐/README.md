# Causal-rCM: A Unified Teacher-Forcing and Self-Forcing Open Recipe for Autoregressive Diffusion Distillation in Streaming Video Generation and Interactive World Models

- **论文**: Causal-rCM: A Unified Teacher-Forcing and Self-Forcing Open Recipe for Autoregressive Diffusion Distillation in Streaming Video Generation and Interactive World Models
- **作者**: Kaiwen Zheng, Guande He, Min Zhao, Jintao Zhang 等（含 Jun Zhu, Qianli Ma）
- **机构**: NVIDIA-清华
- **发表**: arXiv 预印本 / 技术报告（2026-06-24）
- **arXiv / DOI**: [arXiv:2606.25473](https://arxiv.org/abs/2606.25473)
- **代码**: 暂未在 arXiv 摘要披露代码链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.25473`，见 [zotero/README.md](../../../zotero/README.md)）

NVIDIA 与清华联合发布的流式自回归视频扩散少步蒸馏开源配方 `Causal-rCM`（`2026-06`）。团队把前向散度的一致性模型（Teacher-Forcing CM）与反向散度的分布匹配蒸馏（Self-Forcing DMD）统一到因果自回归设定中，证明 TF CM 是 SF DMD 最佳初始化；借助自定义掩码 FlashAttention-2 JVP 内核首次实现连续时间流式 CM（收敛比离散 CM 快 **10×**）。仅用合成数据，蒸馏 2 步因果 `Wan2.1-1.3B` 即在 VBench-T2V 跑出 **`84.63`**，并成功迁移至 `Cosmos 3` 实现 1–2 步交互世界模型推理。

**与主题的关系**: 直接把双向 DiT 视频底座（[Cosmos 3](../../World-Model/%5BArxiv%202606.02800%20TR%5D%20Cosmos-3%20%28NVIDIA%29%20%E2%AD%90/) 与阿里 `Wan`）蒸馏成实时 1–2 步交互流式世界模型的关键算法基础设施。

## 对我们的用处

- **1–2 步实时视频流生成开源配方**：说明做交互式世界模型不一定全靠从零重训自回归架构，Teacher-Forcing sCM + Self-Forcing DMD 蒸馏是极低成本的实操路线。

## BibTeX

```bibtex
@article{zheng2026causalrcm,
  title={Causal-rCM: A Unified Teacher-Forcing and Self-Forcing Open Recipe for Autoregressive Diffusion Distillation in Streaming Video Generation and Interactive World Models},
  author={Zheng, Kaiwen and He, Guande and Zhao, Min and others},
  journal={arXiv preprint arXiv:2606.25473},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
