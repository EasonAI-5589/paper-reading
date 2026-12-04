# AGL-SKILL: Coding Harnesses as Agentic Optimizers

- **论文**: AGL-SKILL: Coding Harnesses as Agentic Optimizers
- **作者**: Ryan Tsui, Yuge Zhang, Yuqing Yang
- **机构**: Microsoft Research Asia
- **发表**: arXiv 预印本（2026-11-24）
- **arXiv / DOI**: [arXiv:2611.31794](https://arxiv.org/abs/2611.31794)
- **代码**: [microsoft/agent-lightning](https://github.com/microsoft/agent-lightning)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.31794`）

本文直接验证「用通用编码 Agent（Coding Harness）本身充当 Skill 优化器」的效果：把 Skill（包含可复用工作流、代码与提示词的文本表面）交给无需额外复杂搜索脚手架指导的 Coding Agent，只需给定明确的评测指标让其自主迭代修改并验分。在五个基准上的实验表明，这种“Coding Harness 直接当优化器”的极简方案在所有目标上都大幅提升基线，并全面超越此前专门设计的已发表 Skill 优化方法。

**与主题的关系**: 微软亚研院提出的「直接用强 Coding Agent 担任元优化器」极简基线，与 `Meta-Harness` 一脉相承并延伸至 `agent-lightning` 开源体系。

## 对我们的用处

- 提醒我们任何复杂的新 Skill/Harness 自进化算法在立项与发论文时，都必须把「**直接让 Claude Code / Codex 这类通用 Coding Harness 读错题日志与指标自己改**」当作强基线来打，否则很容易被审稿人质疑复杂度不值得。

## BibTeX

```bibtex
@article{tsui2026aglskill,
  title={AGL-SKILL: Coding Harnesses as Agentic Optimizers},
  author={Tsui, Ryan and Zhang, Yuge and Yang, Yuqing},
  journal={arXiv preprint arXiv:2611.31794},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
