# MAS-ZERO: Designing Multi-Agent Systems with Zero Supervision

- **论文**: MAS-ZERO: Designing Multi-Agent Systems with Zero Supervision
- **作者**: Zixuan Ke, Austin Xu, Yifei Ming, Xuan-Phi Nguyen, Ryan Chin, Caiming Xiong, Shafiq Joty
- **机构**: Salesforce AI Research、MIT
- **发表**: arXiv 2505.14996（SEA@NeurIPS 2025 Workshop Oral；arXiv v1 提交于 2025-05-21，v2 更新于 2026-03-09）
- **arXiv / DOI**: [arXiv:2505.14996](https://arxiv.org/abs/2505.14996)
- **代码 / 主页**: [SalesforceAIResearch/MAS-Zero](https://github.com/SalesforceAIResearch/MAS-Zero) · [项目主页](https://vincent950129.github.io/mas-design/mas_zero)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2505.14996`）

针对自动 MAS 搜索通常依赖有标注验证集且产出的工作流在推理期静态不变（甚至难以退回单智能体）的问题，MAS-ZERO（`MAS-Orchestra` 同团队前作）提出首个**零监督推理期元设计框架**：无需验证集或参数微调，在单题推理过程中由元设计器围绕「可解性（solvability）与完备性（completeness）」开展迭代自批判与配置精炼，动态决定问题拆解方式、智能体组合及在简单场景下退化回更简洁配置。在数学、研究生问答、编程与搜索类基准的跨开闭源底座测试中，MAS-ZERO 分别取得最高 `+16.69%`（推理）、`+16.66%`（编程）与 `+5.45%`（Agentic）的平均精度提升。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，代表无需验证集与离线训练的「推理期元反馈自设计 MAS」思路。

## 对我们的用处

- 与后续 `MAS-Orchestra` 形成对照脉络：展示无训练推理期迭代元反馈的可行性，也直接启发我们关注推理期元循环本身的延迟与全节点 Token 账单上界。
- 「当任务可单代理解决时自动退化简化」的设计思路与门控派发高度契合。

## BibTeX

```bibtex
@article{ke2025maszero,
  title={MAS-ZERO: Designing Multi-Agent Systems with Zero Supervision},
  author={Ke, Zixuan and Xu, Austin and Ming, Yifei and Nguyen, Xuan-Phi and Chin, Ryan and Xiong, Caiming and Joty, Shafiq},
  journal={arXiv preprint arXiv:2505.14996},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
