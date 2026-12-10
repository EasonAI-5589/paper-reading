# Towards Full Pipeline FP8 Reinforcement Learning for LLMs

- **论文地址**: https://arxiv.org/abs/2609.22870
- **代码 / 项目主页**: 暂未在论文首页披露代码链接（评测基于 `VeRL` + `vLLM` + `TorchAO`）
- **发布日期 / 机构**: 2026-09，University of Wisconsin–Madison / ByteDance Seed
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Training-RL-Infra](../README.md) 中**全链路 FP8 强化学习数值稳定性工程攻坚**的代表工作。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

诊断 Rollout 与 Trainer 全用 FP8 时训练中期频繁爆发「熵突增与乱码崩盘」的隐藏元凶——复合 FP8 量化噪声畸变重要性比率把负优势 token 挤出 PPO trust region 造成惩罚梯度清零——提出 **Calibrated Clipping** 完美恢复 BF16 精度与 **1.5×** 训练加速。

## 核心机制与主要结论

- **根因诊断（Non-uniform Clipping Bias）**：此前仅修正训推精度差异的 TIS 方法在全 FP8 管线下仍会中期崩盘，因为复合量化误差系统性地偏压重要性比率 $r_t(\theta)$，导致负优势（坏轨迹）token 更易跨越裁剪下界失去惩罚梯度并累积畸形输出。
- **Calibrated Clipping 校准裁剪**：实时把 FP8 下的实际被裁剪分位数对齐到高精度 BF16 参考分布（如参考界 `c_low=0.8 / c_high=1.24`），同步动态重平衡正负样本裁剪上界。
- **GRPO / DAPO 全尺寸实测**：跨 `Qwen3-8B-Base`、`Qwen3-14B-Base`、`Qwen2.5-32B` 与多种 FP8 缩放粒度，在 AIME24/25、MATH-500 等 8 大推理榜完全消除熵爆并追平 BF16 基准分（8B 上 tensorwise 原生 FP8 仅 45.7 水平、校准后复原 BF16 `57.6+` 级别），取得最高 **1.5×** BF16 训练吞吐。

## 对我们的用处

- 打通底层低精度算子（FP8）与上层 RL 算法收敛性的经典跨层样本，提醒在 RL Infra 中优化硬件精度不能只盯单步 KL 或训推误差，必须检查策略梯度裁剪边界分布。

## BibTeX

```bibtex
@article{chen2026fp8rl,
  title={Towards Full Pipeline FP8 Reinforcement Learning for LLMs},
  author={Chen, Fanchao and Jiang, Ziheng and Wei, Ziyun and Zhong, Zheng and Li, Du and Zhang, Chi and Lin, Haibin and Venkataraman, Shivaram},
  journal={arXiv preprint arXiv:2609.22870},
  year={2026}
}
```
