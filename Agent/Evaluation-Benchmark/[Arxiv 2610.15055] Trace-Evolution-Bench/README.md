# Trace Evolution Bench: Measuring Whether Agents Improve from Their Own Environment Traces

- **论文**: Trace Evolution Bench: Measuring Whether Agents Improve from Their Own Environment Traces
- **作者**: Fangfei Li, Chenyang Zhao, Long Wang, Feng Tian, Lv Guo
- **机构**: MatrixOrigin
- **发表**: arXiv 预印本（2026-10-10）
- **arXiv / 链接**: [arXiv:2610.15055](https://arxiv.org/abs/2610.15055)
- **代码 / 数据**: 论文 Reproducibility Statement 声明公开 runner（`teb/`）与三套冻结任务包（数据 CC BY 4.0、代码 MIT），正文未附外链 URL
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.15055`，见 [zotero/README.md](../../../zotero/README.md)）

MatrixOrigin 团队针对自进化 Agent 评测普遍只报“端到端 Gain（末轮减首轮）”却将真实演化与**冻结重评随机方差（frozen rescoring variance）**混为一谈的问题，提出**归因优先（attribution-first）的自进化评测契约 Trace Evolution Bench (TEB)**。TEB 用四重硬控把可归因改进从噪声和协议泄露中剥离出来：① **严格锁定留出题 ID**（绝不进入 `evolve()`）；② **验证集门控接受/回滚**（单轮收集独立进化批调用一次 `evolve()`，验证集不降 $\text{min\_delta}=0$ 才更新版本，否则回滚保留旧版，最后在留出集评分）；③ **同起点 4 遍冻结 `no_evolve` 噪声带** $B(a,e,s)$（同一模型、套件、种子在不做任何更新下连续重跑 4 遍留出集，取极差为该种子噪声带）；④ **同种子配对超额增益（paired excess）** $\text{Excess} = \text{Gain}_{\text{method}} - \text{Gain}_{\texttt{no\_evolve}}$，且必须先通过 $R_0$ 起跑差 `<10 pp` 的同起点校验，落入自身噪声带内不计作进化；同时将 B0（不改权重文本进化）与 B2（权重更新）设为不可跨类排名的独立预算槽。

基准包含 3 套 `80/20/40` 切分、140 题冻结环境包（`Coding` 主榜 142 真实 PR 改写单文件+隐藏单测，`Office` 10 族 20 步办公流+确定性终端核验，`Manufacturing` 12 真实业务表 SQL+问答），每轮进化 token 预算封顶 `500K`；先在独立 `Office` 6 题烟雾验证筛出 `gepa_llm`、`ace_llm`、`expel_llm`（该筛选上 5 个通过检查的方法均值 Gain 全 $\le 0$：`0 / -5.6 / -11.1 pp`），再跨越 `DeepSeek v4 Pro`、`GLM`、`MiniMax` × 3 种子 × 3 轮运行评测：
1. **即使温度设 `0`、策略零改动，冻结重评噪声带极大**：在 Coding（40 题）上，`DeepSeek v4 Pro` 保持 $M_0$ 四遍重评却产生 **`7.5 / 5.0 / 12.5 pp`** 的噪声带（且三颗种子 `no_evolve` Gain 全负：`-7.5 / -2.5 / -10.0 pp`，导致端到端涨分曲线容易误将对照下跌当方法上涨）；GLM 噪声带高达 `15.0 pp`，而 **Office DeepSeek 的最宽噪声带高达 `17.5 pp`**。
2. **三大代表文本进化方法无法跨模型、跨种子或跨场景稳定跑出噪声带**：在 Coding 主榜上，DeepSeek 虽有 `7/9` 单元超过自身噪声带，但 `gepa_llm` seed 44 却反向暴跌 **`-12.5 pp`**（最终退步率达 `0.481`）；到了 GLM（仅 `expel` 2 个配对单元超带，`ace` seed 42/43 均超 500K 预算）与 MiniMax（仅 `expel` seed 44 以 `+15.0 > 12.5` 超带且退步率 `0.304`），`7/9` 模式**未能复现**——**没有任何一种方法能在 3 个模型的所有种子上都站出噪声带**。而在 Office（DeepSeek **`0/9` 单元超带**，均值 `-2.5 / -3.3 / +4.2 pp`）与 Manufacturing（**没有任何正超额单元超过自身噪声带**）两个独立包上，同样未见可靠净增益。
3. **高回归（protected regression）普遍伴随文本进化与重评**：TEB 显式统计末轮在前一轮通过题上的失守比例：连冻结 `no_evolve` 在 Coding seed 42/44 自身就有 `0.231 / 0.308` 退步，而经过轨迹反思/经验注入后仍频现 `0.207–0.481` 的显著回归（如 MiniMax Manufacturing 全部 9 个单元最终退步率皆 `> 0.20`）。

**与主题的关系**: 与 [SkillsBench-Audit](../%5BArxiv%202611.33943%5D%20SkillsBench-Audit%20%28NUS%29%20%E2%9C%85/)、[Leaderboard-Harness-Audit](../%5BArxiv%202612.00693%5D%20Leaderboard-Harness-Audit%20%28UW%29%20%E2%9C%85/) 及 [RSI](../../Harness-RSI/README.md) 下的 [Where-Self-Evolving-Memory-Loses-Gains](../../Harness-RSI/%5BArxiv%202611.39847%5D%20Where-Self-Evolving-Memory-Loses-Gains%20%28%E4%B8%AD%E7%A7%91%E9%99%A2%29/)、[Self-Regression-Test](../../Harness-RSI/%5BArxiv%202611.36802%5D%20Self-Regression-Test%20%28%E4%B8%9C%E5%8D%97-%E5%A4%8D%E6%97%A6%29/)、[Rethinking-Harness-Evolution](../../Harness-RSI/%5BArxiv%202607.12227%5D%20Rethinking-Harness-Evolution%20%28UW-AI2%29/) 与 [ASSAY](../../Harness-RSI/%5BArxiv%202612.17171%5D%20ASSAY%20%28UChicago-MIT-Stanford%29/) 形成强互证。

## 对我们的用处

- **严苛自进化评测实验设计模板**：提示我们在冻结权重 Harness 进化实验（如 `GEPA` / `ExpeL` 类外部反思对照）中，绝不能只报单次端到端得分增量，必须同时配对同起点零进化重跑（或万次 bootstrap 区间与门控对照），并单独汇报此前已通过任务上的回归率。
- **文本自进化在复杂任务上的负向/不稳先行实证**：其跨 3 模型 × 3 包证实 `GEPA`、`ACE`、`ExpeL` 难以稳定跨出自身噪声带且经常导致 `0.21–0.48` 回归，为解释“为何仅靠环境轨迹文本演化难以攻克专业知识性难题”提供了直接同行旁证。

## BibTeX

```bibtex
@article{li2026traceevolutionbench,
  title={Trace Evolution Bench: Measuring Whether Agents Improve from Their Own Environment Traces},
  author={Li, Fangfei and Zhao, Chenyang and Wang, Long and Tian, Feng and Guo, Lv},
  journal={arXiv preprint arXiv:2610.15055},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
