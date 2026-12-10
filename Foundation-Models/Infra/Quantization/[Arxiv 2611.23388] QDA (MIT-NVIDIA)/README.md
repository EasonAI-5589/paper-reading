# QDA: Closed-Loop LLM Quantization Design with Agents

- **论文地址**: https://arxiv.org/abs/2611.23388
- **代码 / 项目主页**: 暂未独立挂链，作者声明将开源 `QDA` 可组合 PTQ 库、KL 评估器与 Agent Harness
- **发布日期 / 机构**: 2026-11，MIT / NVIDIA
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Quantization](../README.md) 中**用 Agent 闭环自动搜索量化配方（Auto-PTQ Recipe Design）**的交叉工作，同时反映出「领域专用 Agent-Harness-Evaluator 闭环设计」对 Infra 调优的巨大杠杆。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

终结 NVIDIA ModelOpt 为每款新模型纯手工定制混合精度与量化配方的苦力流程：用保留长推理轨迹的隐藏 **KL 散度** 作为分钟级代理评估器 + 统一可组合 PTQ 算法库，让 Agent 在 64 GPU-hours 内搜出超越人类专家与厂商官方 checkpoint 的低比特推理模型配方。

## 核心机制与主要结论

- **快速防作弊代理评估（Hidden-Trace Output KL + 长生成防死循环体检）**：完整跑一次长思维链推理模型（max 81K tokens）耗费数十 GPU-hours；QDA 改为在 Agent 不可见的原生参考推理轨迹上分钟级测量输出 KL 散度初筛，仅对高分候选跑长程生成拦截复读机退化。
- **统一可组合 PTQ 基元库**：消除过去 GPTQ / AWQ / 混合精度保护来自不同代码库、遇到新型 Gated DeltaNet / MoE 无法混搭的工程割裂。
- **跨四款推理模型与 320B MoE 实测**：在 `Qwen3.5-9B`、`Qwen3.8-27B`（均为 Gated DeltaNet 混合架构）、`Qwen3.6-35B-A3B` 与 `DeepSeek-R1-Distill-Llama-8B` 上，分别在 W4A16/W4A8/W3A16 均值反超最强公开配方 **+0.9 / +1.4 / +2.2 pp**（对比同一 Agent 配 ModelOpt 原生工具反倒落后 0.5–1.3 pp）；在 **320B GLM-5.3-Flash NVFP4 W4A4** 上恢复 **98.3%** FP8 精度（超越官方最好厂商版 **96.9%**），且产物直接运行于现有推理内核 **零推理额外开销**。

## 对我们的用处

- 既给出了面向混合注意力大推理模型的最新量化配对基线，也从反面印证了「给 Agent 设计可组合执行库与快准评价器（Proxy Evaluator）远比直接把复杂旧工具甩给 Agent 有效得多」。

## BibTeX

```bibtex
@article{li2026qda,
  title={QDA: Closed-Loop LLM Quantization Design with Agents},
  author={Li, Xingyang and Zhao, Tianlang and Han, Song and Zhu, Ligeng},
  journal={arXiv preprint arXiv:2611.23388},
  year={2026}
}
```
