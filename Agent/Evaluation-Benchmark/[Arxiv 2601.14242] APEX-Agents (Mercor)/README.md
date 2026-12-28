# APEX-Agents: AI Productivity Index for Agents

- **论文**: APEX-Agents
- **作者**: Bertie Vidgen, Austin Mann, Abby Fennelly, John Wright Stanly, Lucas Rothman 等 24 位作者
- **机构**: Mercor
- **发表**: arXiv 预印本（2026-01-20）
- **arXiv / 链接**: [arXiv:2601.14242](https://arxiv.org/abs/2601.14242) · [HF Dataset (mercor/apex-agents)](https://huggingface.co/datasets/mercor/apex-agents) · [GitHub (Mercor-Intelligence/archipelago)](https://github.com/Mercor-Intelligence/archipelago)

**APEX-Agents** 评测 AI Agent 在真实多文件、跨应用工作环境中执行**长程白领任务**的能力，题库由**投资银行分析师、管理顾问与公司律师**三类高价值职业专家撰写，开源全部 **480 道任务**（含 Prompt、Rubric、金标产出、附件与元数据）以及执行评测基础设施 **`Archipelago`**。论文在排行榜评测 8 个 Agent（`Pass@1`）：**`Gemini 3 Flash (Thinking=High)`** 取得最高 **24.0%**，其后依次为 `GPT-5.2 (Thinking=High)`、`Claude Opus 4.5 (Thinking=High)` 与 `Gemini 3 Pro (Thinking=High)`。

**与主题的关系**: 跨职业长程白领工作区评测代表作（Artificial Analysis 亦将其收录为 `APEX-Agents-AA`），其中投行分析师子集直接衔接 [Domain-Agent/Finance](../../Domain-Agent/Finance/) 与 [GDPval](../%5BICLR%202026%5D%20GDPval%20%28OpenAI%29%20%E2%AD%90/)。

## 对我们的用处

- 480 道全开源真实办公跨应用任务 + `Archipelago` 开源执行评测栈，适合作为通用知识工作长程 Agent 基准与多职业对照测试床。

## BibTeX

```bibtex
@article{vidgen2026apexagents,
  title   = {APEX-Agents},
  author  = {Vidgen, Bertie and Mann, Austin and Fennelly, Abby and Stanly, John Wright and Rothman, Lucas and Burstein, Marco and Benchek, Julien and Ostrofsky, David and Ravichandran, Anirudh and Sur, Debnil and Venugopal, Neel and Hsia, Alannah and Robinson, Isaac and Huang, Calix and Varones, Olivia and Khan, Daniyal and Haines, Michael and Bridges, Austin and Boyle, Jesse and Twist, Koby and Richards, Zach and Mahapatra, Chirag and Foody, Brendan and Nitski, Osvald},
  journal = {arXiv preprint arXiv:2601.14242},
  year    = {2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
