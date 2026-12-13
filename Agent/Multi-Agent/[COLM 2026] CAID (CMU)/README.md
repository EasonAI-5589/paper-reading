# CAID: Effective Strategies for Asynchronous Software Engineering Agents

- **论文**: Effective Strategies for Asynchronous Software Engineering Agents
- **作者**: Jiayi Geng, Graham Neubig
- **机构**: Carnegie Mellon University (Language Technologies Institute)
- **发表**: COLM 2026（arXiv 提交于 2026-03-23）
- **arXiv / DOI**: [arXiv:2603.21489](https://arxiv.org/abs/2603.21489)
- **代码**: [JiayiGeng/CAID](https://github.com/JiayiGeng/CAID) · [JiayiGeng/async-swe-agents](https://github.com/JiayiGeng/async-swe-agents)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2603.21489`）

针对长程软件工程任务在多智能体并发编辑时面临的写入互相干扰、依赖同步困难与局部成果整合失败问题，本文从成熟人类软件协作基础设施汲取灵感，提出 **CAID（Centralized Asynchronous Isolated Delegation）** 范式：由中心管理者构建依赖感知任务规划，在各自隔离工作区中异步并发执行子任务，并通过 `git worktree`、`git commit` 与 `git merge` 的 `branch-and-merge` 结构化合流与可执行测试验证来整合成果。在实证评测（Table 10）中，跨 `Claude Sonnet 4.5` / `GLM 4.7` / `MiniMax 2.5` 三个模型，CAID 相对单智能体基线在 `PaperBench` 上分别绝对提升 `+6.1 / +7.4 / +25.6 pp`，在 `Commit0-Lite` 上分别绝对提升 `+6.0 / +3.6 / +14.7 pp`（摘要引用 `MiniMax 2.5` 峰值提升 `+25.6%` 与 `+14.7%`）。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，是学术界最早系统论证「中心规划 + `git worktree` 异步隔离 + 测试门控合流」协同范式的代表工作。

## 对我们的用处

- 实证支撑了「工程编码控制面必须把 `git worktree` 与 `branch-and-merge` 隔离作为一等协同原语」的判断。
- 该工作主要在固定同构模型假设下验证异步拆解与合流，尚未解决无门控派生税、异构模型升降级路由与跨任务契约投影问题。

## BibTeX

```bibtex
@inproceedings{geng2026caid,
  title={Effective Strategies for Asynchronous Software Engineering Agents},
  author={Geng, Jiayi and Neubig, Graham},
  booktitle={Conference on Language Modeling (COLM)},
  year={2026},
  eprint={2603.21489},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
