# Meta-Harness: End-to-End Optimization of Model Harnesses

- **论文**: Meta-Harness: End-to-End Optimization of Model Harnesses
- **作者**: Yoonho Lee, Roshen Nair, Qizheng Zhang, Kangwook Lee, Omar Khattab, Chelsea Finn
- **发表**: arXiv 预印本（2026-03-30，Stanford、KRAFTON 等）
- **arXiv / DOI**: [arXiv:2603.28052](https://arxiv.org/abs/2603.28052)
- **代码**: 待核实官方仓库链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2603.28052`）

Meta-Harness 针对「已有文本优化方法（OPRO、TextGrad、GEPA 等）把反馈过度压缩为分数或短摘要，丢失长程 Harness 早期失误线索」的问题，把每个候选 Harness 的完整源码、分数与全量原始执行轨迹保留在独立目录中，交由编码 Agent（如 Claude Code）自主 `grep`/`cat` 检索历史、定位根因并端到端改写整份 Harness 代码，最后取帕累托前沿候选在留出集评测。实验显示，提供完整原始轨迹比只给源码+分数（50.0 vs 34.6）或加摘要（34.9）显著更优。

**与主题的关系**: 端到端代码级 Harness 离线自进化的代表作，也是 `RRSI`、`MESH-Harness`、`Harness²` 等后续工作的核心基线。

## 对我们的用处

- 实证了**原始完整轨迹 >> 纯分数或短摘要**在长程 Agent 诊断中的决定性价值，启示我们在调试与演化 Agent Harness 时必须保留可检索的完整原始运行日志。
- 外层无正则自由改整份代码在开发集上强，但容易膨胀和过拟合，实战中需与 `RRSI` 的稀疏预算与成本门禁配合使用。

## BibTeX

```bibtex
@article{lee2026metaharness,
  title={Meta-Harness: End-to-End Optimization of Model Harnesses},
  author={Lee, Yoonho and Nair, Roshen and Zhang, Qizheng and Lee, Kangwook and Khattab, Omar and Finn, Chelsea},
  journal={arXiv preprint arXiv:2603.28052},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
