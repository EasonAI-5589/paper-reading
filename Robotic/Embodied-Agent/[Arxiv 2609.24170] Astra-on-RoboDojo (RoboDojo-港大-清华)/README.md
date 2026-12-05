# Astra-on-RoboDojo: An Unexpected Robot Policy: Early Evaluations of GPT-6 Astra on RoboDojo and Beyond

- **论文**: An Unexpected Robot Policy: Early Evaluations of GPT-6 Astra on RoboDojo and Beyond
- **作者**: Wenbo Zhang、Kaixuan Wang、Yutao Ouyang、Xiaoyu Huang 等
- **机构**: RoboProbe / RoboDojo / HKU / Tsinghua / UC Berkeley / Princeton
- **发表**: arXiv 预印本（2026-09-21）
- **arXiv / DOI**: [arXiv:2609.24170](https://arxiv.org/abs/2609.24170)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.24170`，见 [zotero/README.md](../../../zotero/README.md)）

RoboDojo 团队对「**LLM 当策略**」的首轮评测：在全部 42 个 RoboDojo 任务上测 3 个 LLM，并与 40 个公开策略比较。GPT-6 Astra 按官方每任务 50 回合的协议（共 2,100 次）达到 `22.48%` 平均成功率、28.97 Score，**高于所有公开条目**；同样的后处理下，GPT-5.5 和 DeepSeek-Flash 只有 0.88% 和 1.92%。Astra 的能力两极分化：擅长需要语义理解的任务，但在高精度、动态控制和复杂双臂协调的任务上表现差；一次示教的上下文学习整体上没有帮助，但部分交互轨迹中能看到回合内的自我纠正。

**与主题的关系**: 引发 RUA 浪潮的起点评测；后续 Harness 论文都以 Astra 裸跑 22%–28% 为基线。

## 对我们的用处

- **「语义强、精度弱」的能力画像**：设计具身 Agent 分工时，应把精密接触交给 VLA / 控制器，把规划和语义交给大模型。

## BibTeX

```bibtex
@article{zhang2026astraonrobodojo,
  title={An Unexpected Robot Policy: Early Evaluations of GPT-6 Astra on RoboDojo and Beyond},
  author={Zhang, Wenbo and Wang, Kaixuan and Ouyang, Yutao and others},
  journal={arXiv preprint arXiv:2609.24170},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
