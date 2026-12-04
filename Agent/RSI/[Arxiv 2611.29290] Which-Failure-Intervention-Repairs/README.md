# Which Failure Does an Intervention Repair? When Agent Interventions Help, and Where Self-Evolving Skills Stall

- **论文**: Which Failure Does an Intervention Repair? When Agent Interventions Help, and Where Self-Evolving Skills Stall
- **作者**: Zihan Jin, Gaoyuan Du, Jiate Li, Dongze Ye, Shawn Li, Yue Zhao, Defu Cao
- **机构**: University of Southern California (USC) 等
- **发表**: arXiv 预印本（2026-11-22）
- **arXiv / DOI**: [arXiv:2611.29290](https://arxiv.org/abs/2611.29290)
- **代码 / 数据**: [Zihan-Zoe/same-skill-different-harness](https://github.com/Zihan-Zoe/same-skill-different-harness) · [HF Dataset](https://huggingface.co/datasets/Zihan-Zoe/same-skill-different-harness)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.29290`）

作者在 9 个基准、4 个模型、4 种 Skill 条件、4 级 Harness 与 3 档预算上跑了近 90 万条单轴控制变量轨迹，回答「各种 Agent 干预究竟修好了哪类失败」。核心结论极其犀利：① 不同干预（Skill / Harness / 预算）之间存在非加性交互——强 Harness 既可能挽救 Skill 引发的失败，也可能吞掉 Skill 本来的增益；② 缺知识指向换更强模型，执行错误指向更强 Harness，但反馈型恢复主要只能修复「留下显式报错信号」的失败；③ **从 Agent 自身经验自进化出的 Skill 存在明显天花板**：很少能赢过简短的人手写 Skill，容易学到数据集捷径、换模型即失效，且无法凭空补足外部缺失事实；④ 先在 20 题小样本上选出合适模型再路由，比无脑全上最强模型同时做到更高分且更低成本。

**与主题的关系**: 近 90 万条轨迹的大规模控制变量审计，直接划清了 Skill 自进化、Harness 升级与换模型的真实能力边界。

## 对我们的用处

- 为「自进化 Skill 何时有效、何时卡死」提供了极硬的百万级轨迹证据（例如自进化 Skill 难赢简短手写 Skill、换模型易碎、无报错信号时恢复失效），做相关研究或方法设计时必引与必防。
- 「20 题小试点选模型/配置路由」策略简洁有效，可直接用于省算力路由实验。

## BibTeX

```bibtex
@article{jin2026whichfailure,
  title={Which Failure Does an Intervention Repair? When Agent Interventions Help, and Where Self-Evolving Skills Stall},
  author={Jin, Zihan and Du, Gaoyuan and Li, Jiate and Ye, Dongze and Li, Shawn and Zhao, Yue and Cao, Defu},
  journal={arXiv preprint arXiv:2611.29290},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
