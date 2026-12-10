# On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability

- **论文**: On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability
- **作者**: Zihan Qiu, Zekun Wang, Xiao Li, Yanpeng Li, Yang Xu 等（含 Bo Zheng, Dayiheng Liu）
- **机构**: Alibaba Qwen
- **发表**: arXiv 预印本 / 架构消融报告（2026-08-31）
- **arXiv / DOI**: [arXiv:2608.30320](https://arxiv.org/abs/2608.30320)
- **代码**: 暂未在 arXiv 摘要披露代码链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2608.30320`，见 [zotero/README.md](../../../zotero/README.md)）

阿里 Qwen 团队对下一代旗舰原型 `Qwen3.8-Flash-Next`（**125B 总参 / 仅 6B 激活 MoE + 51B 放于主机内存的 n-gram 嵌入表**）的完整架构设计与联合消融报告（`2026-08`）。仅用前代 `397B-A17B` 模型 **1/3 激活参数、1/3 训练 token、约 1/9 训练 FLOPs**，在 14 项预训练基准上 8 项反超、其余差距 ≤2.6 分。核心架构四大支柱：（1）**3:1 Gated DeltaNet（GDN）+ 全局注意力**逐层混合；（2）续训期将全局注意力替换为微块级轻量索引器的 **Qwen Sparse Attention（QSA）**；（3）**四分支 Gated Residual（GR）** 拓宽残差流并做逐元素门控；（4）主干外挂主机内存预取的 **n-gram 嵌入层** + **Muon 优化器**（拉高最优学习率与批大小且免除 batch-size warmup）。同时报告指出关键实证规律：**预训练 loss 与下游精度并非单调一致**（增大 n-gram 词表可持续压低 loss，但下游精度会饱和）。

**与主题的关系**: 这是阿里版「Gated DeltaNet + 稀疏注意力 + 拓宽残差 + 主机查表记忆 + Muon」完整配方，刚好可以逐模块横向对比 DeepSeek 的 [mHC](../%5BArxiv%202512.24880%5D%20mHC%20%28DeepSeek%29%20%E2%AD%90/) + [Engram](../%5BArxiv%202601.07372%5D%20Conditional-Memory-Engram%20%28DeepSeek-%E5%8C%97%E5%A4%A7%29%20%E2%AD%90/)、Kimi 的 [AttnRes](../%5BArxiv%202603.15031%20TR%5D%20Attention-Residuals%20%28Kimi%29%20%E2%AD%90/) + [KDA+](../%5BArxiv%202611.34051%5D%20KDA-Plus%20%28Kimi%29%20%E2%AD%90/)，并直接支撑了 [Qwen3.8-Omni](../%5BArxiv%202609.25611%20TR%5D%20Qwen3.8-Omni%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 与 [FlashQLA](../../Infra/Kernels-Compilation/%5BArxiv%202611.32039%5D%20FlashQLA%20%28%E9%98%BF%E9%87%8CQwen%29/)。

## 对我们的用处

- **三大家同题竞技的最佳切入口**：把 DeepSeek、Kimi、Qwen 在 2026 年不约而同收敛到的四大方向（混合线性注意力、稀疏全注意力、多分支残差、主机内存级联查表 + Muon）放在同一套实验标准里看。
- **Loss vs 下游饱和提醒**：提醒我们在做模型架构或记忆模块消融时不能只盯验证集 PPL/loss 选超参。

## BibTeX

```bibtex
@article{qiu2026qwen38next,
  title={On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability},
  author={Qiu, Zihan and Wang, Zekun and Li, Xiao and others},
  journal={arXiv preprint arXiv:2608.30320},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
