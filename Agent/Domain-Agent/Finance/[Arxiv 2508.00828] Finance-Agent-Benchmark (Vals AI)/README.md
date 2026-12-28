# Finance Agent Benchmark: Benchmarking LLMs on Real-world Financial Research Tasks

- **论文**: Finance Agent Benchmark: Benchmarking LLMs on Real-world Financial Research Tasks
- **作者**: Antoine Bigeard, Langston Nashold, Rayan Krishnan, Shirley Wu
- **机构**: Vals AI
- **发表**: arXiv 预印本（2025-05-20，后更新至 v1.1 / v2.1 榜单）
- **arXiv / 链接**: [arXiv:2508.00828](https://arxiv.org/abs/2508.00828) · [GitHub (vals-ai/finance-agent)](https://github.com/vals-ai/finance-agent)

**Finance Agent Benchmark** 是金融 AI 领域引用最广的开放基准之一：联合投行、对冲基金与 PE 从业者设计 **9 大金融任务类别**，构建 **537 道专家撰写的真实金融研究题**（覆盖从基础信息检索到复杂财务建模），并配套集成 **Google Search 与 SEC EDGAR 数据库**的开源 Agentic Harness。论文初期评测中，当时最强的 **`OpenAI o3`** 准确率仅 **46.8%**，单题平均成本达 **$3.79**。后续 `FrontierFinance` 与 `NovaHarness` 等工作均将其开源工具箱与 Harness（`Finance Agent v2`）作为重要参照基线。

**与主题的关系**: 金融投研 Agent 基准与开源工具箱的早期标杆，为后续 `BigFinanceBench`、`FrontierFinance` 与 `NovaHarness` 提供了基线 Harness 对照。

## 对我们的用处

- 开源的 `SEC EDGAR + Search` 极简参考 Harness 适合作为金融深搜 / 财报分析实验的统一基线底座，便于横向比较模型与上层策略增益。

## BibTeX

```bibtex
@article{bigeard2025financeagent,
  title   = {Finance Agent Benchmark: Benchmarking LLMs on Real-world Financial Research Tasks},
  author  = {Bigeard, Antoine and Nashold, Langston and Krishnan, Rayan and Wu, Shirley},
  journal = {arXiv preprint arXiv:2508.00828},
  year    = {2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
