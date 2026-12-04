# ReplayRCA: Measuring Post-hoc Diagnosis and Live Oversight of Agent Failures by Counterfactual Replay

- **论文**: ReplayRCA: Measuring Post-hoc Diagnosis and Live Oversight of Agent Failures by Counterfactual Replay
- **作者**: Jeremy Canale, Fabien Soulis
- **机构**: Independent Researchers (OpsWorld)
- **发表**: arXiv 预印本（2026-10-29，29 页 10 图 16 表）
- **arXiv / DOI**: [arXiv:2610.41025](https://arxiv.org/abs/2610.41025)
- **代码 / 数据**: [jeremy1392/RCAreplay](https://github.com/jeremy1392/RCAreplay)
- **Zotero**: 待补录（Zotero 启动后 `zot.py add-arxiv 2610.41025`）

针对传统基于人工标签的失败归因基准易受「永远猜最后一步」结构性捷径污染（已有基准准确率可达 67–96%）且难以应对多处可修复节点争议的问题，本文提出完全摆脱标注与 LLM 裁判的干预式评测协议 **ReplayRCA**：将确定性可还原的后台运营模拟环境 **OpsWorld**（15 个工具、3 类业务、6 档难度含第 6 档多模态二维码与手写单据）恢复到步骤 $t$ 之前的状态 $s_{t-1}$，把诊断模型提出的单步替换动作 $a'$（剥离自由文本参数与计划指令，仅通过世界状态交互）注入执行并让原执行模型续跑 $k=5$ 次，定义核心指标 **Causal Repair（因果修复净增益）** $\hat{\rho}(t, a') = \bar{Y}(t, a') - \bar{Y}(t, a_t)$，显式减掉在同一步重放原动作 $a_t$ 的**配对安慰剂对照（Paired Placebo）**以扣除执行器随机自愈率。基于 **62 条校准后的系统性失败**（3 次至少失败 2 次且同一步原样重放成功率 $\le 20\%$，均值 3.5%；平均 66 步）与 **25 条校准成功对照**，构建事后尸检（Autopsy，62 题）与实时监督（Live Oversight，87 题、每次干预扣 $\lambda=5$ 惩罚）双赛道评测 13 个前沿模型：① **随机步原样重放（Placebo）裸修复率高达 27.7%**（Causal Repair `-0.6` `[−2, +0]`），印证未扣对照的“修回率”会严重高估方法效果；② **事后尸检（Table 1）** 榜首为 `Grok 4.7`（Causal Repair **+51.3 pp** `[+40, +63]`、裸修复率 `55.8%`、27/62 全修），随后为 `Kimi K3`（**+48.4** / `53.5%`）、`Gemini 4 Argon`（**+48.4** / `52.3%`）、`Gemini 3.8 Flash`（**+47.1** / `53.5%`，有效作答内 `+53.1`）、`GPT-6.1 Sol`（**+45.2** / `50.6%`）、`GLM 5.3`（**+45.2** / `49.0%`）、`Claude Opus 5.5`（**+42.9** / `45.5%`）、`GPT-6 Astra`（**+42.9** / `49.7%`），但 Top-8 之间 78 对两两比较经 Holm 校正无一显著；③ **强迫选最后一步（Table 6）** 让 `GPT-6.1 Sol` 从 `+45.2` 暴跌 **-17.1 pp** 至 `+28.1`（$p=0.004$），且共识步一致率与真实因果修复秩相关仅 `0.43`；④ **会事后解释不代表会实时拦截（Table 3 & 5）**：开源小模型 `DeepSeek V4.1 Flash`（`+27.5` 净防损）与 `Gemini 3.8 Flash`（`+29.1` 净防损）并列实时监督第一，而事后排第 5 的 `GPT-6.1 Sol` 实时监督垫底（`+18.1` 净防损；失败轨迹因果效应骤降 `-14.5 pp`, $p=0.002$），因过早干预（均值相对位置 0.31 且 81% 仅让重读文件）放任执行器后面继续犯错。

**与主题的关系**: 反事实重放评测中最严谨的统计学对照设计标杆，直接确立「只采系统性稳定失败 + 必扣同位置原样重放 Placebo + 区分标注共识与干预因果效应」的实验标准。

## 对我们的用处

- **直接提供三大反事实重跑实验硬约束**：① 必须在相同步骤或起始条件设置「无干预原样重跑 Placebo」对照（本文里纯随机重放即可靠随机采样救回 **27.7%** 的失败）；② 仅在多次采样均失败的「系统性稳定失败」上评估因果增量；③ 不允许诊断器借自由文本字段塞入多步作弊计划（除非专门研究文档式指导的作用）。
- **推理努力与可复现性警钟（Table 6）**：`Claude Haiku 5.5` 在 `max` 推理档比 `high` 档高 **+15.2 pp**（`+47.4` vs `+32.3`），而同配置二次独立采样与改写提示词即可造成 `3.5` 到 `6.5` 个百分点的波动，提示对比不同模型家族时必须注意推理预算对等与多重检验校正。

## BibTeX

```bibtex
@article{canale2026replayrca,
  title={ReplayRCA: Measuring Post-hoc Diagnosis and Live Oversight of Agent Failures by Counterfactual Replay},
  author={Canale, Jeremy and Soulis, Fabien},
  journal={arXiv preprint arXiv:2610.41025},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
