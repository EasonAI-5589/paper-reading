# AutoHarness: Improving LLM Agents by Automatically Synthesizing a Code Harness

- **论文**: AutoHarness: improving LLM agents by automatically synthesizing a code harness
- **作者**: Xinghua Lou, Miguel Lázaro-Gredilla, Antoine Dedieu, Carter Wendelken, Wolfgang Lehrach, Kevin P. Murphy
- **机构**: Google DeepMind
- **发表**: arXiv 预印本（2026-02-10）
- **arXiv / DOI**: [arXiv:2603.03329](https://arxiv.org/abs/2603.03329)
- **代码**: 未见单独官方发布仓库
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2603.03329`）

针对 LLM Agent 在外部环境中频发「非法动作」（例如 Kaggle GameArena 国际象棋中 Gemini-2.5-Flash 有 78% 负场源于非法走法）的问题，AutoHarness 让模型基于环境反馈通过少量迭代自动合成可执行的代码 Harness（合法动作约束/环境护栏）乃至整套纯代码策略。在 145 个 TextArena 游戏上，自动合成的代码 Harness 消除了全部非法动作，使更小的 Gemini-2.5-Flash 反超 Gemini-2.5-Pro；进一步将整套策略合成为纯代码后，在 16 个单人游戏上平均奖励超过 Gemini-2.5-Pro 与 GPT-5.2-High，且推理期零 LLM 成本。

**与主题的关系**: Google DeepMind 用「自动合成代码 Harness 替代人手写护栏、甚至将动作策略蒸馏为确定性代码」的代表作。

## 对我们的用处

- 揭示了 Harness 的一条重要边界：对于规则明确、可判定的动作约束与高频决策路径，与其在 Prompt 里反复叮嘱，不如让模型自动生成确定性代码护栏或直接固化为可验证代码。
- 实证了「小模型 + 自动合成代码 Harness」在特定闭环环境里可以以极低推理成本反超更大基座。

## BibTeX

```bibtex
@article{lou2026autoharness,
  title={AutoHarness: improving LLM agents by automatically synthesizing a code harness},
  author={Lou, Xinghua and L{'a}zaro-Gredilla, Miguel and Dedieu, Antoine and Wendelken, Carter and Lehrach, Wolfgang and Murphy, Kevin P.},
  journal={arXiv preprint arXiv:2603.03329},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
