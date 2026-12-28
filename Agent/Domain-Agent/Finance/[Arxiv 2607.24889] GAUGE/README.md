# GAUGE: One Analyst Is Not Ground Truth

- **论文**: One Analyst Is Not Ground Truth: Grading Agent-Built Financial Models Against Observed Professional Practice
- **作者**: Jiacheng Lu, Yiming Li, Sinuo Wang, Wentao Zhao, Rui Sun 等 16 位作者
- **机构**: 上海交通大学 / NTU / Adelaide / 清华 / StepFun / NUS / 北大 / Foresight Fund 等
- **发表**: arXiv 预印本（2026-07-27，55 页）
- **arXiv / 链接**: [arXiv:2607.24889](https://arxiv.org/abs/2607.24889)

现有金融建模基准普遍假设“单一专家参考答案即真值”，但 **GAUGE** 用真实从业实践直接证伪了该假设：当不同专业分析师为同一家公司独立构建的财务模型互相评分时，标准容差下的中位得分仅 **0.33**，说明单参考打分会把**合理的职业判断分歧**误判为错误。为此，作者基于横跨 **922 家公司、全部 25 个 GICS 行业组**的 **1,001 份真实专业估值模型**构建 GAUGE，将评测拆分为三层：① 机械结构属性的确定性校验；② 基于 Rubric 的定性判断；③ 将含判断成分的估值假设对比**观测到的专业实践分布区间**而非单一数值金标。实测表明当前 LLM Agent 搭出财务模型结构的能力远强于**推导驱动估值的公司特定假设**，且该差距在微调后依然存在。

**与主题的关系**: 从测量效度底层反思金融建模基准“单专家金标假设”的代表作，与 `ATLAS-Finance` / `Finance-Last-Exam` 的硬门控 Rubric 范式形成重要方法学互补。

## 对我们的用处

- 提醒我们在设计估值、预测或开放性经济分析基准时，须把“客观会计/机械约束”与“合理主观假设区间”解耦评估，避免误罚正当的专业分歧。
- 1,001 份跨行业估值分布可用于校准金融 Agent 的假设合理性校验器。

## BibTeX

```bibtex
@article{lu2026gauge,
  title   = {One Analyst Is Not Ground Truth: Grading Agent-Built Financial Models Against Observed Professional Practice},
  author  = {Lu, Jiacheng and Li, Yiming and Wang, Sinuo and Zhao, Wentao and Sun, Rui and Hua, Cheng and Song, Tao and Cai, Hui and Luan, Beidi and Ma, Tianyi and Yang, Qixuan and Wu, Zhengze and Li, Jing and Jiang, Daxin and Bai, Zuo and Guan, Haibing},
  journal = {arXiv preprint arXiv:2607.24889},
  year    = {2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
