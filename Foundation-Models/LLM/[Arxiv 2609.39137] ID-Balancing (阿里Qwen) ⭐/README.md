# ID Balancing: Stable Training of Extremely Sparse MoE via PID-Based Load Control

- **论文**: ID Balancing: Stable Training of Extremely Sparse MoE via PID-Based Load Control
- **作者**: Peng Jin, Zihan Qiu, Zekun Wang, Bo Zheng, Yang Xu 等（含 Rui Men, Dayiheng Liu）
- **机构**: Alibaba Qwen
- **发表**: arXiv 预印本（2026-09-30）
- **arXiv / DOI**: [arXiv:2609.39137](https://arxiv.org/abs/2609.39137)
- **代码**: 暂未在 arXiv 摘要披露代码链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.39137`，见 [zotero/README.md](../../../zotero/README.md)）

阿里 Qwen 团队于 `2026-09` 针对超大规模极稀疏 MoE（如 768 专家选 Top-3/Top-5）专家负载失衡问题提出的统一控制论视角与路由算法 **ID Balancing**。团队首次证明业内两类代表性无辅助损失（aux-loss-free）负载均衡法本质上是**不完整的 PID 控制器**：DeepSeek 的 loss-free 方法等价于定步长**积分（I）控制器**，而 `Kimi K3` 的 Quantile Balancing 等价于广义**比例（P）控制器**。由此提出 **积分-微分（Integral-Derivative, ID）控制器**：积分项随负载误差缩放，并在失衡恶化时单向激活微分项阻尼抑制振荡。在 768 专家 Top-3 极稀疏设置下将最差 MaxVio 压低 **50% 以上**；扩至 69.9B（Top-10-of-768）时相比辅助损失基线把最差 MaxVio 降低约 **89.6%**。

**与主题的关系**: 用经典控制论直接统一并打通了 DeepSeek loss-free 与 [Kimi K3](../../Agent/%5BArxiv%202607.24653%20TR%5D%20Kimi-K3%20%28Kimi%29%20%E2%AD%90/) Quantile Balancing 两套 MoE 负载均衡体系，是 [Qwen3.8-Next](../%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 极稀疏专家架构背后的训练稳定保障。

## 对我们的用处

- **把大厂 MoE 路由黑魔法还原成经典 PID 控制器**：非常干净的抽象模型，能直接解释极端稀疏比下为什么专家容易振荡崩溃及如何做低侵入稳定控制。

## BibTeX

```bibtex
@article{jin2026idbalancing,
  title={ID Balancing: Stable Training of Extremely Sparse MoE via PID-Based Load Control},
  author={Jin, Peng and Qiu, Zihan and Wang, Zekun and others},
  journal={arXiv preprint arXiv:2609.39137},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
