# HyperHarness: Learning to Generate Personalized Agent Harnesses from User Histories

- **论文**: HyperHarness: Learning to Generate Personalized Agent Harnesses from User Histories
- **作者**: Zhaoxuan Tan, Jiachen Zhao, Jingbo Yang, Zheyuan Liu, Chuhan Wang, Pei Zhou, Mengting Wan, Meng Jiang
- **机构**: University of Notre Dame、UC Santa Barbara、Microsoft
- **发表**: arXiv 预印本（2026-11-21）
- **arXiv / DOI**: [arXiv:2611.29062](https://arxiv.org/abs/2611.29062)
- **代码**: [TamSiuhin/hyperharness-code](https://github.com/TamSiuhin/hyperharness-code)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.29062`）

针对个性化 Agent 面临的「全员共用一套固定工作流无法适配差异化历史，而逐用户在线搜索定制 Harness 又太贵且受限于稀疏噪声日志」两难问题，HyperHarness 提出训练一个跨用户共享的「历史 → Harness 生成器」：输入用户历史后由构造模型直接合成可执行的用户专属检索与答题引导代码，并在训练用户集上用下游任务分数迭代优化该共享生成器（无需标准 Harness 或更新答题模型权重）；部署到未见用户时，冻结的生成器仅凭历史单遍合成专属 Harness，无需在线反复搜候选。在 PersonaMemv3、Mem-PAL、MemoryCD 与三款答题模型共 9 组设置中拿下 7 组第一，最高提升 5.95 分且相比长上下文提示词削减 90.32% 答题期 Token。

**与主题的关系**: 将 Harness 优化从「为单一任务集搜一套静态 Harness」推进到「学会按上下文/历史一次性合成定制 Harness（Amortized Harness Generation）」。

## 对我们的用处

- 「共享生成器跨分布学如何写检索/引导代码，部署期单遍按对象生成专属 Harness」思路非常优雅，能将昂贵的多轮试错搜索摊销到生成器上，推理期极省 Token。

## BibTeX

```bibtex
@article{tan2026hyperharness,
  title={HyperHarness: Learning to Generate Personalized Agent Harnesses from User Histories},
  author={Tan, Zhaoxuan and Zhao, Jiachen and Yang, Jingbo and Liu, Zheyuan and Wang, Chuhan and Zhou, Pei and Wan, Mengting and Jiang, Meng},
  journal={arXiv preprint arXiv:2611.29062},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
