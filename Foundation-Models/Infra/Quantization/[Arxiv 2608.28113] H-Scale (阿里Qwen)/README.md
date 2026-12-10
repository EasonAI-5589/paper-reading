# H-Scale: Hessian-Guided Scale Refinement for NVFP4 Sub-Byte LLM Inference

- **论文地址**: https://arxiv.org/abs/2608.28113
- **代码 / 项目主页**: 暂未在论文首页披露代码链接
- **发布日期 / 机构**: 2026-08，Qwen Team, Alibaba Inc.
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Quantization](../README.md) 中专为 Blackwell 原生超细粒度 **NVFP4 (`g=16`)** 设计的轻量、零推理开销组级缩放因子校准后处理模块。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

针对 NVFP4 每 16 个权重一组带来的庞大且高度敏感的 per-group scale 选择空间，用来自少量校准激活的对角 Hessian 近似直接优化输出误差，无需微调权重且 **严格零推理开销** 全面提升现有 NVFP4 管线。

## 核心机制与主要结论

- **把优化矛头对准 Per-Group Scaling Factor**：指出传统 RTN / GPTQ / SpinQuant 等仅重点调整低比特离散网格权重本身，而在超细粒度 `g=16` 的 `E2M1` NVFP4 下，缩放因子的微小误标才是诱导粗糙舍入误差的主因（且传统 Hadamard 在此微缩放体制下边际收益骤降）。
- **激活对角二阶 proxy 目标**：离线利用少量校准数据提取激活二阶对角信息，把分组缩放搜索目标从「权重 MSE」转向「层输出加权扰动」，以合法硬件 scale 值网格（RTN 级可插拔替换）搜索最简收缩尺度。
- **跨基线与推理模型实测（Qwen3 / LLaMA）**：在 Qwen3-4B-Instruct 等 8 大推理/代码/知识基准（AIME25、LiveCodeBench、GPQA 等）上即插即用抬高 `RTN`、`4over6`、`ArcQuant`、`GPTQ`、`GPTAQ` 等全线 NVFP4 基线均分（如 `GPTQ` 55.63→**56.53**、`RTN` 55.38→**56.26**），逼近 `BF16` 基准（57.76）。

## 对我们的用处

- 给出一种最轻量的「可无痛插入任意 NVFP4 PTQ 管线末尾」的免费涨点模块，适合与 GPTQ/AWQ 等权重重建步骤串联使用。

## BibTeX

```bibtex
@article{yu2026hscale,
  title={H-Scale: Hessian-Guided Scale Refinement for NVFP4 Sub-Byte LLM Inference},
  author={Yu, Hao and Li, Zheng and Liu, Dayiheng and Zhang, Jianwei},
  journal={arXiv preprint arXiv:2608.28113},
  year={2026}
}
```
