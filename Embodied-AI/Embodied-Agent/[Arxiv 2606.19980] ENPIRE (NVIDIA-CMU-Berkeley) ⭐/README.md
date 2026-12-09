# ENPIRE: Agentic Robot Policy Self-Improvement in the Real World

- **论文**: ENPIRE: Agentic Robot Policy Self-Improvement in the Real World
- **作者**: Wenli Xiao、Jia Xie、Tonghe Zhang、Haotian Lin 等
- **机构**: NVIDIA（Jim Fan、Yuke Zhu）/ CMU（Guanya Shi）/ UC Berkeley（Sastry、Ken Goldberg）
- **发表**: arXiv 预印本（2026-06-18）
- **arXiv / DOI**: [arXiv:2606.19980](https://arxiv.org/abs/2606.19980)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.19980`，见 [zotero/README.md](../../../zotero/README.md)）

NVIDIA、CMU 与 UC Berkeley 提出让编码 Agent **自动做真机机器人研究**的 Harness。作者认为缺少的抽象是一个可重复的真实世界策略改进回路：重置场景 → 执行策略 → 验证结果 → 改进下一轮。ENPIRE 用四个模块实现它：EN（自动重置与验证）、PI（启动策略改进）、R（用一台或多台真机并行 rollout 评测）、E（编码 Agent 分析日志、查文献、改训练基础设施与算法代码来针对失败模式）。这样真机操作学习就成了可控的优化过程：前沿编码 Agent 能自主把灵巧操作任务训到 `99%` 成功率，同时可以公平地消融训练配方和 Agent 变体。

**与主题的关系**: 具身 RSI 的旗舰系统；与 [RAX](../%5BArxiv%202610.22496%5D%20RAX%20%28%E5%93%88%E4%BD%9B-NVIDIA-Berkeley-MIT-Stanford%29%20%E2%AD%90/)（免示教在线探索）、[PyRUA-REAL](../%5BArxiv%202611.06768%5D%20PyRUA-REAL%20%28%E5%8C%97%E5%A4%A7%29/)（真机 RSI）互补。

## 对我们的用处

- **「重置-执行-验证-改进」四模块真机闭环**：正对 RSI 方向「把评测回路做成可重复环境」的核心命题；要做真机自动迭代，这是最完整的工程模板。

## BibTeX

```bibtex
@article{xiao2026enpire,
  title={ENPIRE: Agentic Robot Policy Self-Improvement in the Real World},
  author={Xiao, Wenli and Xie, Jia and Zhang, Tonghe and others},
  journal={arXiv preprint arXiv:2606.19980},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
