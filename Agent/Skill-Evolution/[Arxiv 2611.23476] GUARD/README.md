# GUARD: Stabilizing Recursive Self-Improvement with Regret Guidance

- **论文**: GUARD: Stabilizing Recursive Self-Improvement with Regret Guidance
- **作者**: Minghe Zhang, Xuetao Kang, Yifei Ming, Yanfei Chen, Han Yu, Yufan Zhuang, Chen-Yu Lee
- **机构**: Google Cloud AI Research 等
- **发表**: arXiv 预印本（2026-11-17）
- **arXiv / DOI**: [arXiv:2611.23476](https://arxiv.org/abs/2611.23476)
- **代码**: 未见公开官方仓库
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.23476`）

针对无外部判分器（grader-free）的持续 Harness 自进化容易混淆「新改坏的行为」与「本就没解出的难题」、导致局部退步、技能遗忘和记忆膨胀的问题，GUARD 把每项任务拆解为执行前自检项（pre-execution self-checks），用方向性 Regret 引导更新：每轮用自检项给轨迹评分，锁定已掌握规则、优先修复新破坏的行为，并以无 critic 的组内相对适应度筛选并行候选编辑；随后通过 Soft-HURT 门控仅在净收益显著大于退步时才晋升，且对特化修复做作用域隔离以防过度触发，在门控缓冲区上严格保证不退步。测试期只用冻结后的单个 Harness 单遍执行，在记忆、技能演化与持续任务流基准上均显著降本提分。

**与主题的关系**: Google Cloud AI 继 `RRSI`（离线正则化）、`Harness²`（无判分器在线逐题演化）之后，面向「无外部真值判分器下的稳定持续 RSI」的最新门控方案。

## 对我们的用处

- 「任务拆成执行前自检项 + 锁定已掌握规则 + 净收益大于退步的 Soft-HURT 门控 + 特化补丁作用域隔离」，直接解决了日常 Skill/Harness 迭代中“修了一个 bug 搞坏三个老功能”和规则越堆越胖的问题。
- 强调测试期冻结单 Harness 单遍执行，避免把多路推理算力红利混算进进化收益。

## BibTeX

```bibtex
@article{zhang2026guard,
  title={GUARD: Stabilizing Recursive Self-Improvement with Regret Guidance},
  author={Zhang, Minghe and Kang, Xuetao and Ming, Yifei and Chen, Yanfei and Yu, Han and Zhuang, Yufan and Lee, Chen-Yu},
  journal={arXiv preprint arXiv:2611.23476},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
