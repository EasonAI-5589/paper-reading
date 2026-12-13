# SWE-TaskFlow: Coding-Agent Benchmarks Should Match Their Users' Task Flows

- **论文**: Coding-Agent Benchmarks Should Match Their Users' Task Flows
- **作者**: Igor Slinko, Yaroslav Golubev, Sergey Titov
- **机构**: JetBrains Research
- **发表**: arXiv 预印本（arXiv v1 提交于 2026-10-07，更新于 2026-10-11）
- **arXiv / DOI**: [arXiv:2610.09633](https://arxiv.org/abs/2610.09633)
- **代码 / 数据**: [JetBrains-Research/SWE-TaskFlow-Generation-Public](https://github.com/JetBrains-Research/SWE-TaskFlow-Generation-Public) · [SWE-TaskFlow-SWE-Bench-Pro (HF)](https://huggingface.co/datasets/JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.09633`，见 [zotero/README.md](../../../zotero/README.md)）

基于 JetBrains IDE 内收集的 `4,782` 条真实软件工程师智能体会话（重点分析含 ≥3 轮用户交互的 33% 长会话），本文实证指出真实开发交互与单轮 Issue 描述型基准存在两大落差：1）用户请求覆盖项目问答、规划、代码审阅、重构与执行的高度混合任务流；2）不同真实语料在会话长度与任务类型转移（Task Flow）分布上差异巨大。为此提出 **SWE-TaskFlow**：保留原有可验证测试，通过提示拆分与可验证仓库 QA 把静态 Issue 基准改写为贴合目标 Task Flow 的多轮序列交互流（辅以 TaskFlow Alignment Score 筛选轨迹）。在 700 道 SWE-Bench Pro 上的先导实验表明，改为多轮序列交互后智能体总体成本约翻倍，并明显改变方法相对表现，证明**交互协议本身是一等评测维度**。

**与主题的关系**: 归属 [Agent/Evaluation-Benchmark](../) 方向 2，实证揭示单轮一次性提示评测与真实多轮混合交互流之间的巨大成本与排序偏差。

## 对我们的用处

- 直接佐证了多轮混合交互（提问–规划–改写–审校）相比单轮黑盒派发会显著推高成本并改变架构优劣排序，要求评测协议把多轮交互税纳入主表。

## BibTeX

```bibtex
@article{slinko2026swetaskflow,
  title={Coding-Agent Benchmarks Should Match Their Users' Task Flows},
  author={Slinko, Igor and Golubev, Yaroslav and Titov, Sergey},
  journal={arXiv preprint arXiv:2610.09633},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
