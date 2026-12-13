# STORM: Multi-agent Collaboration with State Management

- **论文**: Multi-agent Collaboration with State Management
- **作者**: Mengyang Liu, Taozhi Chen, Zhenhua Xu, Xue Jiang, Yihong Dong
- **机构**: 上海交通大学、Cortices AI、Emory University、北京大学
- **发表**: NeurIPS 2026 Poster（arXiv 提交于 2026-05-19）
- **arXiv / DOI**: [arXiv:2605.20563](https://arxiv.org/abs/2605.20563)
- **代码**: [dreamyang-liu/STORM](https://github.com/dreamyang-liu/STORM)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2605.20563`）

针对多智能体并发编辑共享代码库时「事后 `git worktree` 合并往往触发高恢复代价的静默代码冲突与视图不一致」的问题，本文提出可即插即用的写时状态管理框架 **STORM（STate-ORiented Management）**：通过显式中介智能体与共享工作区的状态交互，保证各智能体始终基于一致的代码库视图作业，并在写入阶段实时检测和消解编辑冲突。跨多 LLM 评测显示，STORM 超越常规 `git-worktree` 多智能体基线，在 `Commit0-Lite` 上提升 `+18.7` 分、在 `PaperBench` 上提升 `+1.4` 分，与单智能体结合最高分别达到 `87.6` 和 `78.2` 分，证明写时状态管理相比单纯事后合并更适合复杂并发协作。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，直指传统事后 `git worktree` 合并盲区，代表「写时显式状态感知与冲突前置消解」路线。

## 对我们的用处

- 提醒我们单纯依赖「一代理一 Worktree + 事后 merge」在强耦合接口改写时仍存在语义冲突恢复税，派前读写足迹划分与写时状态协调可作为重要增强模块。
- 同样局限于同构底座代码编辑，未涉及父子最小上下文投影、跨模型路由或跨会话长程记忆防污染。

## BibTeX

```bibtex
@inproceedings{liu2026storm,
  title={Multi-agent Collaboration with State Management},
  author={Liu, Mengyang and Chen, Taozhi and Xu, Zhenhua and Jiang, Xue and Dong, Yihong},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026},
  eprint={2605.20563},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
