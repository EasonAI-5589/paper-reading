# Hedge-Bench: Can Agents Reason Their Way to Better Predictions?

- **论文**: Hedge-Bench: Can Agents Reason Their Way to Better Predictions?
- **作者**: Mahesh Ramesh, Eric Cho, Alice Lu, Shawn Huang, Baiqing Lyu
- **机构**: Trata Inc.
- **发表**: arXiv 预印本（2026-06-02）
- **arXiv / 链接**: [arXiv:2606.03918](https://arxiv.org/abs/2606.03918) · [GitHub (Trata-Inc/trata-hedge-bench-verified)](https://github.com/Trata-Inc/trata-hedge-bench-verified)

**Hedge-Bench** 将评测视角从“检索已知文档/更新表格”推进到**不完全信息下的离散事件前瞻预测**：基于对冲基金分析师真实推理轨迹与随后揭晓的预测结果，构建 **92 个冻结时间点快照（point-in-time frozen snapshot）真实环境**，严防未来信息泄露。综合 11 个前沿模型（每环境 3 次试验），要求“预测正确 **且** 研究覆盖率 $>60\%$”的联合成功率仅介于 **2.54%–31.52%**。论文还进一步用带轮次级信用分配（turn-level credit assignment）的 **GRPO** 在 165 个环境上训练 `Muse-Glimmer`：在 22 个留出环境上，low effort 覆盖率从 **17.17%→33.36%**（甚至超过基座 xhigh 的 30.19% 并省 **47.9%** Token），高强度预测准确率提升 **+10.06 pp**，并在 `GDPval`（+3.94）、`GDP_pdf`（+2.29）、`Harvey LAB`（+7.07）与 `FrontierFinance`（+4.96）实现 OOD 泛化。

**与主题的关系**: 也是 [NovaHarness](../../../Harness-RSI/%5BArxiv%202612.07186%5D%20NovaHarness/) 的三大主评基准之一；兼顾冻结历史防泄漏预测评估与 RL 泛化训练环境价值。

## 对我们的用处

- **冻结快照 + 覆盖率联合门控**：把“蒙对方向”与“充分研究覆盖（$>60\%$）”捆绑计分，是评估概率预测与投研推理质量的有效防刷分机制。
- **跨基准正迁移信号**：说明面向真实不确定事件推理的轮次级 GRPO 训练，能向更广泛的专业知识工作（GDPval / LAB / FrontierFinance）泛化。

## BibTeX

```bibtex
@article{ramesh2026hedgebench,
  title   = {Hedge-Bench: Can Agents Reason Their Way to Better Predictions?},
  author  = {Ramesh, Mahesh and Cho, Eric and Lu, Alice and Huang, Shawn and Lyu, Baiqing},
  journal = {arXiv preprint arXiv:2606.03918},
  year    = {2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
