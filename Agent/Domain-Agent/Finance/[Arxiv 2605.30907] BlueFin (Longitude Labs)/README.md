# BlueFin: Benchmarking LLM Agents on Financial Spreadsheets

- **论文**: BlueFin: Benchmarking LLM Agents on Financial Spreadsheets
- **作者**: Srivatsa Kundurthy, Clara Na, Colton Moraine, Anoushka Mohta, Case Winter, George Fang, John Ling, Emma Strubell, Zach Kirshner
- **机构**: Longitude Labs / CMU 等
- **发表**: arXiv 预印本（2026-05-29，26 页）
- **arXiv / 链接**: [arXiv:2605.30907](https://arxiv.org/abs/2605.30907) · [GitHub (Longitude-Labs/BlueFin)](https://github.com/Longitude-Labs/BlueFin)

**BlueFin** 专注评测 LLM Agent 在专业金融电子表格工作簿上的**合成（synthesis）、操控（manipulation）与理解（comprehension）**三类真实职业任务，共收录 **131 道复杂任务**与 **3,225 条细粒度 Rubric 细则**，并开源了评测 Harness 与代理框架。所有 Rubric 与 LLM 裁判均经人类专家共识校验（裁判与专家一致性 **$\alpha = 0.826$**，macro-F1 **0.839**）。实测前沿 LLM 整体均分仍低于 **50%**，尤其暴露在电子表格**动态公式正确性（dynamic correctness）**上的明显短板。

**与主题的关系**: 专业金融电子表格领域的重要专项基准，在 [Finance-Last-Exam](../%5BArxiv%202612.10511%20TR%5D%20Finance-Last-Exam%20%28MiniMax%29%20%E2%9C%85/) 与 [ATLAS-Finance](../%5BArxiv%202611.22085%5D%20ATLAS-Finance%20%E2%9C%85/) 的对比表里均作为核心电子表格基线出现。

## 对我们的用处

- 聚焦 Excel 活公式与动态重算正确性，可用于专门压测电子表格操控工具链与代码生成 Agent 在财务模型修改中的隐蔽静态硬编码问题。
- 其 LLM 裁判对专家共识的 $\alpha$ / macro-F1 校验口径可作为非纯脚本可验交付物的评分信度参照。

## BibTeX

```bibtex
@article{kundurthy2026bluefin,
  title   = {BlueFin: Benchmarking LLM Agents on Financial Spreadsheets},
  author  = {Kundurthy, Srivatsa and Na, Clara and Moraine, Colton and Mohta, Anoushka and Winter, Case and Fang, George and Ling, John and Strubell, Emma and Kirshner, Zach},
  journal = {arXiv preprint arXiv:2605.30907},
  year    = {2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
