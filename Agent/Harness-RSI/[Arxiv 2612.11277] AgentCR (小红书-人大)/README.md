# AgentCR: Self-Improving Agentic Recommendation by Evolving Decision Competence

- **论文**: AgentCR: Self-Improving Agentic Recommendation by Evolving Decision Competence
- **作者**: Wei Yang, Zihan Lin, Yiqun Chen, Xiao Zhang, Rui Zhong, Jiaxin Mao, Cheng Chen, Huan Ren
- **机构**: Xiaohongshu Inc.（小红书）/ Renmin University of China（中国人民大学）
- **发表**: arXiv 预印本（2026-12-07）
- **arXiv / 链接**: [arXiv:2612.11277](https://arxiv.org/abs/2612.11277) · [GitHub (llm-ml/AgentCR)](https://github.com/llm-ml/AgentCR)

**AgentCR** 针对推荐场景中直接把 LLM Agent 叠加在强协同过滤上游排序（如 `SASRec`）之上时反而经常把原本排对的推荐改错的现象，揭示了**偏好认知（Preference Cognition）**与**决策能力（Decision Competence）**之间的鸿沟。在工业数据集上，`SASRec` 的 `R@1` 为 `29.39%`（`0.2939`），直接加未训练的 Agent 重排反而跌至 `25.38%`（`0.2538`）；在 `real retrieved-list` 协议下，`Qwen3-8B`、`Qwen3-14B`、`Llama-3.1-8B-Instruct` 三个基座的 prompt-only 版本全部低于 `SASRec`。

框架按时间顺序重放用户交互历史，先产出重排决策再揭晓真实选择，并沿两条互补路径形成自进化闭环：① **反思性经验留存（Reflective Experience Retention）**：由 Memory Agent 与 Reflection Agent 对比原排序与自身重排结果，提炼长期偏好、短期意图与可复用经验（非参数认知演化）；② **参数化经验内化（Parametric Experience Internalization）**：用真实选择构造**先验保持（Prior-Preserving）最小改动排序标签**（仅把用户实际命中项移至首位、其余候选保持原相对次序），对 Rank Agent（默认 `Qwen3-8B`）做 **LoRA SFT**，而非模仿未经验证的推理过程。

在 3 个 Amazon 公开集（`CDs & Vinyl`、`Kindle Store`、`Grocery and Gourmet Food`）和 1 个真实工业数据集（固定 Top-10 候选离线重排）上：
- 工业数据集 `R@1` 从 `25.38%` 升至 **`32.89%`**（`0.3289`），反超 `SASRec`（`29.39%`）；跨 `Qwen3-8B` / `Qwen3-14B` / `Llama-3.1-8B-Instruct` 三个基座，`R@1` 分别提升 **`+5.96` / `+5.28` / `+9.08` pp** 且全线超越原排序。
- **选择性干预（Selective Intervention / 学会什么时候不该改）**：行为分解表明净收益并非来自“改得更勤”，而是大幅压降**误伤（False Damage）**——`CDs & Vinyl` 上成功纠错从 `88 → 39`，误伤从 `120 → 10`（保留 `90.2%` 原 Top-1 决策，净收益从 `-32` 翻转为 `+29`）；`Industrial` 上成功纠错 `349 → 278`，误伤从 `484 → 160`。且成功纠错高度集中在原排第 2–3 名的近失样本（三数据集占比 `82.1% / 66.7% / 59.4%`，挽救率达第 6–10 名的 `7.95× / 4.72× / 2.71×`）。

**与主题的关系**: 归属「Harness × 权重协同演化」与「选择性干预 / 防退化门控」交叉代表作，与 [HarnessForge](../%5BEMNLP%202026%5D%20HarnessForge%20%28%E5%8C%97%E8%88%AA-NUS-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/)、[CoEvo-RSI](../%5BArxiv%202610.25078%5D%20CoEvo-RSI%20%28NUS%29/)、[GUARD](../%5BArxiv%202611.23476%5D%20GUARD%20%28Google%20Cloud%29%20%E2%AD%90/)、[Self-Regression-Test](../%5BArxiv%202611.36802%5D%20Self-Regression-Test%20%28%E4%B8%9C%E5%8D%97-%E5%A4%8D%E6%97%A6%29/)、[More-Memory-Worse-Agents](../%5BArxiv%202610.27406%5D%20More-Memory-Worse-Agents%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) 及 [Cortex](../../Memory/%5BArxiv%202610.20399%20TR%5D%20Cortex%20%28%E5%AD%97%E8%8A%82Seed-%E6%B5%99%E5%A4%A7%29%20%E2%AD%90/) 形成直接呼应。

## 对我们的用处

- 提出「强基线之上的克制型自进化（Selective Intervention）」范式：在已有强上游系统或强基座模型之上，自进化的关键指标应拆成 **净收益 = 纠错（Rescue）− 误伤（False Damage）**，用先验保持（Prior-Preserving）监督把外置反思内化为“何时不该动”的决策克制力。

## BibTeX

```bibtex
@article{yang2026agentcr,
  title   = {AgentCR: Self-Improving Agentic Recommendation by Evolving Decision Competence},
  author  = {Yang, Wei and Lin, Zihan and Chen, Yiqun and Zhang, Xiao and Zhong, Rui and Mao, Jiaxin and Chen, Cheng and Ren, Huan},
  journal = {arXiv preprint arXiv:2612.11277},
  year    = {2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
