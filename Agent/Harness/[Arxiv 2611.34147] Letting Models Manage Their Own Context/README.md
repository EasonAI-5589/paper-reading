# Letting Models Manage Their Own Context: Where We Stand

| 元信息 | |
|---|---|
| **标题** | Letting Models Manage Their Own Context: Where We Stand |
| **作者** | Alessio Devoto, Avinash Vem, Tara Safavi, Sanjay Kariyappa, Yu-Hsuan Tseng, Paul Furgale, Ricardo Silveira Cabral |
| **机构** | NVIDIA |
| **发表** | NVIDIA Technical Report / arXiv preprint (2026-11-25) |
| **arXiv** | [arXiv:2611.34147](https://arxiv.org/abs/2611.34147) |
| **代码（NOOA Harness）** | [NVIDIA-NeMo/labs-OO-Agents](https://github.com/NVIDIA-NeMo/labs-OO-Agents) |
| **Zotero** | 待补录（2026-12-02 读论文时本地 Zotero 未运行） |

> 当前仅完成基础收录与通读讲解（Ordinary reading），尚未做逐节批读。

## 一句话总结

NVIDIA 在开源 Agent 框架 NOOA 中把上下文压缩控制权从「框架按阈值强制总结（harness-driven）」交给「模型通过 API 自主挑段压缩与按标签回查（model-driven）」，并在 8K–512K 预算扫频与 SGLang 后缀 KV Cache 复用实验中证明：**会用 API 的模型在紧预算下可大幅提分或省 token，且推理引擎复用未改后缀 KV Cache 可再省最高 15.1% 的 prefill 算力而不掉点。**

## 机制对比（Figure 1）

![Figure 1 编号红框标注](images/annotated/fig1-harness-vs-model-driven-boxes.png)

- **[1] 框架固定阈值触发**：Harness-driven 在上下文占满 80% 时自动触发，由框架替模型决定压缩时机。
- **[2] 机械压缩最旧历史**：仅保留初始指令和最近 10 条事件原文，其余较早历史统一总结，容易丢掉关键证据。
- **[3] 模型按需挑段压缩**：Model-driven 通过 NOOA Context API（`self.events.collapse(start, end, summary_text=...)`）配合实时用量指示器（默认提示 85% 后考虑压缩），由模型自主决定何时、对哪一段（如 `e3–e9`）写摘要。
- **[4] 原文按标签归档可回查**：被折叠事件不删除，而是按 tag 归档，后续需要时可用 `self.events["9"]` 取回；同时保留未改的前缀与后缀（`e1–e2`、`e10–e12`），为后缀 KV Cache 复用创造条件。

## 核心实验与关键数字

| 维度 | 评测设定 | 关键结果 |
|---|---|---|
| **主任务提分（紧预算）** | OfficeQA Pro v2（90 题），32K 预算，GPT-6.1 Sol | **21% → 56%**（接近 3×，Figure 3） |
| **Token 节省** | OfficeQA Pro v2，32K / 64K 预算，Kimi K3 | 32K 累计输入 token **−41%**（36M vs 62M）且得分 43% vs 41%（Figure 9）；64K 省 ~11% 且得分 57% vs 52% |
| **低上下文压力任务** | MLE-bench Lite（22 赛题），8K–512K | 差异极小，仅在最紧预算（8K/16K）略见优势（Figure 4） |
| **模型使用率分化** | 全预算下至少调用 1 次 API 的任务占比（Figure 5） | DeepSeek V4 Pro **53%** / Kimi K3 **45%** / GPT-6.1 Sol **42%** / Claude Opus 5.5 **4%** |
| **压缩力度与回查率** | 单次压缩中位数倍数 & 事后重开归档占比（Figure 6） | GPT-6.1 Sol **3.7×**（重开 18.6%） / Kimi K3 **2.1×**（6.9%） / DeepSeek **1.8×**（3.5%） / Opus **1.5×**（14.1%，样本少噪声大） |
| **高压下的第一反应** | 64K 首次收到上下文压力警告后行为（Figure 7） | Opus **88% 直接交答案收尾**；GPT **69% 先读 API 文档再压缩**；DeepSeek **46% 先查历史再压缩**；Kimi **49% 直接压缩** |
| **Context Anxiety（过早压缩）** | 去掉「85% 再考虑压缩」指令后的首次压缩中位占比（Figure 8） | Kimi（128K）：84% → **29%**；DeepSeek（256K）：83% → **40%**；Opus（128K）：几乎不压 → **16%**；去掉指令后 Kimi/DeepSeek 在 ≥128K 掉约 **8 分** |
| **Suffix KV Cache 复用** | Qwen3.6-27B @ 32K，SGLang 原型 vs 标准 prefix caching（Figure 13） | Prefill token 降幅：OfficeQA Pro **+15.1% ± 0.8**（model-driven）/ +12.6%；MLE-bench Lite **+5.6% ± 1.1**；DeepSWE **+4.3% ± 0.3**；三项任务 reward 均无显著变化 |

## 关键原图

- [Figure 1 原图](images/fig1-harness-vs-model-driven.png) · [Figure 1 红框标注图](images/annotated/fig1-harness-vs-model-driven-boxes.png)
- [Figure 3：OfficeQA Pro v2 四个模型预算扫频](images/fig3-officeqa-budget.png)
- [Figure 13：Suffix KV Reuse 算力降幅与精度对比](images/fig13-suffix-kv-reuse.png)

## 与 Agent 主线的关系

- **定位**：属于「显式文本工作记忆 / 主动上下文管理（Model-driven Context Management）」的实证研究报告，与 Memory 子方向的 [AgeMem](../../Memory/%5BArxiv%202601.01885%5D%20AgeMem/)（把 LTM/STM 操作做成 tool 并用 RL 训练）和文中引用的 `MEMENTO`、`AgentFold`、`Context-Folding`、`SelfCompact`、`Context Language Models`、`SideQuest` 同属一条演进路线。
- **差异点**：本文不新训练模型，而是直接用统一 API 横评 4 个前沿模型（GPT-6.1 Sol / Kimi K3 / DeepSeek V4 Pro / Claude Opus 5.5）的原生上下文管理能力与行为差异，并把视角打通到**推理引擎层（SGLang Suffix KV Reuse）**，明确提出「模型训练 × Harness API × KV Cache 编辑引擎」三方协同设计方向。

## 局限与说明

- **作者明确指出的局限（Section 8）**：评测集规模偏小（90 题 / 22 赛题）；用缩减预算模拟长程压力，且超限时的丢弃兜底会影响得分；不了解 4 个闭源/前沿模型的具体训练配方（关于 GPT-6.1 的归因仅是推测）；Suffix KV Reuse 仅在单开源模型 Qwen3.6-27B 上验证了 prefill token 算力降幅，未测端到端延迟与账单成本。
- **阅读分析**：文中 OfficeQA Pro v2 与 MLE-bench Lite 的强烈反差说明，model-driven compaction 并非在所有 agent 场景下都有收益——只有当工具返回大量长文本、任务需求显著超过当前窗口时收益才大；若模型存在 Context Anxiety 又没给清晰时机约束，反而会在大窗口下白丢信息掉分（−8 分）。

## BibTeX

```bibtex
@article{devoto2026letting,
  title={Letting Models Manage Their Own Context: Where We Stand},
  author={Devoto, Alessio and Vem, Avinash and Safavi, Tara and Kariyappa, Sanjay and Tseng, Yu-Hsuan and Furgale, Paul and Cabral, Ricardo Silveira},
  journal={arXiv preprint arXiv:2611.34147},
  year={2026}
}
```
