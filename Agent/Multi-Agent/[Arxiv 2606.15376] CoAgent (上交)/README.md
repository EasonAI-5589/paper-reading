# CoAgent: Concurrency Control for Multi-Agent Systems

- **论文**: CoAgent: Concurrency Control for Multi-Agent Systems
- **作者**: Hongtao Lyu, Dingyan Zhang, Mingyu Wu, Xingda Wei, Haibo Chen
- **机构**: 上海交通大学（IPADS）
- **发表**: arXiv 预印本（2026-06-13，14 页 7 图）
- **arXiv / DOI**: [arXiv:2606.15376](https://arxiv.org/abs/2606.15376)
- **代码**: 暂未见官方开源代码
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.15376`）

针对多智能体并发修改共享 Git 树、集群或文档时传统数据库并发控制失效（2PL 锁住分钟级 LLM 推理、乐观并发控制 OCC 回滚丢弃数分钟计算）的问题，SJTU IPADS 利用 LLM 自身能判断外部冲突写是否破坏原计划并局部修补的能力，提出咨询式并发控制协议 **MTPO（Monotonic Trajectory Pre-Order）** 与中间件 **CoAgent**：启动时预先确定串行化偏序，按偏序向读操作提供过滤视图并原地投机写入；一旦产生读后写冲突则单向通知受影响代理局部重修计划，同时利用预注册的 Saga 逆操作机械撤销重排错位写，并通过特权 `ToolSmith` 在线生成声明读写足迹且可回滚的工具库。在 10 个高竞争负载上以 `1.4×` 加速保持在串行正确率 `5%` 以内，在纯 bash 目标上在线构建 25 个工具将通过率从 `45/71` 提至 `63/71`（`0.80×` 时间、`0.86×` 成本）。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，将数据库事务可串行化与 Saga 补偿引入共享状态多智能体系统层控制。

## 对我们的用处

- 「ToolSmith 显式声明工具读写足迹 + 咨询式冲突重修通知」为无法使用 Worktree 隔离的共享外部环境（如集群、DB、单一分支状态）提供了事务化协同原语。
- 专注于同构系统层并发事务，未解决多智能体异构能力选型、父子上下文契约投影与跨会话记忆防毒化。

## BibTeX

```bibtex
@article{lyu2026coagent,
  title={CoAgent: Concurrency Control for Multi-Agent Systems},
  author={Lyu, Hongtao and Zhang, Dingyan and Wu, Mingyu and Wei, Xingda and Chen, Haibo},
  journal={arXiv preprint arXiv:2606.15376},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
