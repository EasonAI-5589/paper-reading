# TransHarness: From Benchmark Overfitting to Transferable Harness Evolution

- **论文**: TransHarness: From Benchmark Overfitting to Transferable Harness Evolution
- **作者**: Tianze Xia, Zimo Wang, Heng Tong, Zhaoxiang Liu, Shiguo Lian, Fan Huang, Wenyu Liu, Yunchao Wei, Xinggang Wang
- **机构**: Huazhong University of Science and Technology (HUST) · China Unicom 等
- **发表**: arXiv 预印本（v1 2026-11-25，v2 2026-11-28）
- **arXiv / DOI**: [arXiv:2611.33757](https://arxiv.org/abs/2611.33757)
- **代码**: 未见公开官方仓库
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.33757`）

针对 Harness 演化容易死记来源基准细节、换到新分布任务即失效的问题，TransHarness 从「同题成败对比」中演化出一组**触发条件—诊断指导耦合**的 Harness 干预策略：通过跨任务回放与独立语义筛选，只保留能按当前任务证据选择性触发、不依赖原题特解的通用纠偏策略。仅用目标测试分布之外的 300 条源轨迹演化，即可跨基准、跨强模型持续提分，在 DeepSWE v1.1 上达 76.4%、Terminal-Bench 2.1 上达 95.5%（超最强基线 GPT-6 Astra 分别 +2.4 与 +5.6 个百分点）。

**与主题的关系**: 直面 `Rethinking Harness Evolution` 提出的跨分布泛化挑战，验证「同题成败对比 + 跨任务回放筛选」在 OOD 迁移上的有效性。

## 对我们的用处

- 将自进化产物设计为「明确的执行上下文触发条件 + 基于当前现场证据的诊断指南」，并用跨任务回放验证不误触发，可显著降低跨项目/跨基准迁移时的负优化。

## BibTeX

```bibtex
@article{xia2026transharness,
  title={TransHarness: From Benchmark Overfitting to Transferable Harness Evolution},
  author={Xia, Tianze and Wang, Zimo and Tong, Heng and Liu, Zhaoxiang and Lian, Shiguo and Huang, Fan and Liu, Wenyu and Wei, Yunchao and Wang, Xinggang},
  journal={arXiv preprint arXiv:2611.33757},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
