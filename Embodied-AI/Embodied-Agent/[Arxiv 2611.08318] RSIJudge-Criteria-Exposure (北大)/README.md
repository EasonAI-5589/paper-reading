# RSIJudge-Criteria-Exposure: Learning the Task or Learning the Verifier? Rethinking Criteria Exposure in Embodied Self-Improvement

- **论文**: Learning the Task or Learning the Verifier? Rethinking Criteria Exposure in Embodied Self-Improvement
- **作者**: Wenbo Huang、Jianxin Bi、Shunyu Yang、Ruiyang Si 等
- **机构**: PKU DAGroup / NUS
- **发表**: arXiv 预印本（2026-11-05）
- **arXiv / DOI**: [arXiv:2611.08318](https://arxiv.org/abs/2611.08318)
- **代码 / 项目页**: [https://dagroup-pku.github.io/PyRUA-Lean/RSIJudge](https://dagroup-pku.github.io/PyRUA-Lean/RSIJudge)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.08318`，见 [zotero/README.md](../../../zotero/README.md)）

PyRUA 团队的自我审计。不少自改进具身 Agent 在仿真基准上直接**把基准的成功判据暴露给学习中的 Agent**（作者称为 Criteria Exposure，CE）。这些判据原本是为验证模仿学习策略写的，往往比语言指令要求得更多，所以分数未必反映指令任务是否真的完成。受控实验显示：有 CE 时，Agent 很快写出在给定判据下成功率更高的代码；但只要**稍微改一下判据（不偏离原指令），优势就消失**，而且 CE 下学到的技能跨任务迁移很差。作者提出**忠于指令的判据**，能更好地反映 Agent 生成程序的真实表现。

**与主题的关系**: 对 RoboDojo 等榜单上 RUA 高分的必要祛魅，可与 [Agent/RSI](../../../Agent/Harness-RSI/) 中的元审计论文对读。

## 对我们的用处

- **把判据暴露给 Agent 会让它过拟合验证器**：做 RSI 或基准时不能把评测判据喂给被评 Agent，这条可以直接写进评测协议。

## BibTeX

```bibtex
@article{huang2026rsijudgecriteria,
  title={Learning the Task or Learning the Verifier? Rethinking Criteria Exposure in Embodied Self-Improvement},
  author={Huang, Wenbo and Bi, Jianxin and Yang, Shunyu and others},
  journal={arXiv preprint arXiv:2611.08318},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
