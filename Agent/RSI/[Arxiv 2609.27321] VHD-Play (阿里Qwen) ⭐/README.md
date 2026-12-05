# Verifiable Hidden Dynamics Play: Generating Agentic RL Environments from Solved Mechanisms

- **论文**: Verifiable Hidden Dynamics Play: Generating Agentic RL Environments from Solved Mechanisms
- **作者**: Xinjie Shen, Wei Fan, Xudong Guo, Jianhong Tu 等（含 Yinger Zhang, Dayiheng Liu）
- **机构**: 阿里Qwen
- **发表**: arXiv 预印本（2026-09-23，Alibaba Qwen）
- **arXiv / DOI**: [arXiv:2609.27321](https://arxiv.org/abs/2609.27321)
- **代码**: 暂未在 arXiv 摘要披露代码链接（阿里 Qwen 团队）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.27321`，见 [zotero/README.md](../../../zotero/README.md)）

阿里 Qwen 团队（刘大一恒组）于 `2026-09` 提出的颠覆“先搭环境再写奖励”传统流水线的高性价比可验证环境合成范式 **`VHD-Play`**。团队把依赖倒转过来：**先随机采样并精确求解一个数学动态机制，再让语料接地生成器将该机制的决策过程渲染为隐藏参数的有状态工具集**——由此环境动态与轨迹判分参考直接从同一个已解数学模型继承，单环境合成成本仅**几美分**，批量产出 **3,300 个多样化环境**。在 3 个机制族上训练 `Qwen3.6-35B-A3B`，诊断均分从 `0.204` 飙升至 **`0.815`**，不仅跨 8 个未见机制族泛化，更零样本迁移至通用函数调用、旅行规划与 365 天 `E-Commerce Bench`（全程零破产并超越 `Qwen3.7-Max`）；通过公开参数 vs 隐藏参数对照，作者证明**大部分可学习短板不在解题而在有状态交互探测**。

**与主题的关系**: 与腾讯 [Environment-Evolution](../%5BArxiv%202609.04128%5D%20Environment-Evolution%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) 构成国内大厂“环境演化驱动 Agentic RL”双子星，同时直接从数学机理层支撑了同组长程基准 [E-Commerce Bench](../../Evaluation-Benchmark/%5BArxiv%202608.30730%5D%20E-Commerce-Bench%20%28%E9%98%BF%E9%87%8CQwen-%E6%B8%AF%E7%A7%91%E5%A4%A7%29%20%E2%AD%90/) 与 [DeepPlanning](../../Evaluation-Benchmark/%5BArxiv%202601.18137%5D%20DeepPlanning%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/)。

## 对我们的用处

- **先解数学机制再渲染为有状态黑盒工具（几美分/环境）**：天然自带 100% 确定性奖励与真值，极其适合用来低成本训练/评测长程主动试探与状态追踪能力。

## BibTeX

```bibtex
@article{shen2026vhdplay,
  title={Verifiable Hidden Dynamics Play: Generating Agentic RL Environments from Solved Mechanisms},
  author={Shen, Xinjie and Fan, Wei and Guo, Xudong and others},
  journal={arXiv preprint arXiv:2609.27321},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
