# Grounded-RSI: Grounded Recursive Self-Improvement of Robot Agents

- **论文**: Grounded Recursive Self-Improvement of Robot Agents
- **作者**: Zhanjiang Yang、Xinan Xu
- **机构**: Shenzhen University / USTC
- **发表**: arXiv 预印本（2026-11-29）
- **arXiv / DOI**: [arXiv:2611.39595](https://arxiv.org/abs/2611.39595)
- **代码 / 项目页**: [https://github.com/Fibonaccirabbit/GroundedRSI](https://github.com/Fibonaccirabbit/GroundedRSI)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.39595`，见 [zotero/README.md](../../../zotero/README.md)）

深大与中科大研究：如果机器人 Agent **唯一能改的是自己的 Harness**（冻结语言模型读到的文本），递归自我改进能走多远？用最近提出的六级物理 RSI 量表打分。Agent 通过 9 个低层工具驱动仿真六轴机械臂；提议者改写 Harness 中的规则和事实，每条事实都要以机器人自己做过的测量为依据；静态闸门和配对验证决定保留哪些改写，所有收益都在改进过程从未见过的任务族上测量。结论：能迁移到未见任务族的改进——有（L3）；改进「改进过程」本身——只晋升了一步，且跨运行的优势不显著（L4）；经过验证且安全的递归收益——没有做到（L5）。保留下来的 Harness 在 99 个留出回合上比初始版本多通过 18–42 个，但在固定请求预算下，学到的主要是「请求的经济性」而不是身体知识。

**与主题的关系**: 对具身 RSI 的分级实证，与 [Agent/RSI](../../../Agent/Harness-RSI/) 中的元审计（如 Auditing the Product, Not the Recursion）一起读。

## 对我们的用处

- **用六级 RSI 量表给自己的结果定级，并在未见任务族上测收益**：写 RSI 论文时可直接借用这套「能说到哪一级」的表述方式，避免夸大递归性。

## BibTeX

```bibtex
@article{yang2026groundedrsi,
  title={Grounded Recursive Self-Improvement of Robot Agents},
  author={Yang, Zhanjiang and Xu, Xinan and others},
  journal={arXiv preprint arXiv:2611.39595},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
