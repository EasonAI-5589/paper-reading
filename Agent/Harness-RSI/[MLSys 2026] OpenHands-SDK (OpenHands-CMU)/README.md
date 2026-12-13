# OpenHands-SDK: The OpenHands Software Agent SDK

- **论文**: The OpenHands Software Agent SDK: A Composable and Extensible Foundation for Production Agents
- **作者**: Xingyao Wang, Simon Rosenberg, Juan Michelini, Calvin Smith, Hoang Tran, Engel Nyst, Rohit Malhotra, Xuhui Zhou, Valerie Chen, Robert Brennan, Graham Neubig
- **机构**: OpenHands、Carnegie Mellon University
- **发表**: MLSys 2026（arXiv 提交于 2025-11-05，v2 更新于 2026-04-22）
- **arXiv / DOI**: [arXiv:2511.03690](https://arxiv.org/abs/2511.03690)
- **代码 / 基准**: [OpenHands/software-agent-sdk](https://github.com/OpenHands/software-agent-sdk) · [OpenHands/benchmarks](https://github.com/OpenHands/benchmarks)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2511.03690`，见 [zotero/README.md](../../../zotero/README.md)）

针对早期软件工程智能体框架在生产部署中面临的扩展耦合、状态回放困难与本地/云端执行割裂问题，OpenHands V1 SDK 对智能体核心运行时进行了彻底重构：以**不可变追加式强类型事件流（Immutable Event Sourcing）**作为单一状态真值来源支撑无损恢复与离线重放，围绕无状态 `step()` 变换器解耦工具与模型无关的多 LLM 路由，通过 `AgentDelegateAction` / `AgentDelegateObservation` 实现上下文隔离的子代理派生，并配合非破坏性 `Condenser`（追加摘要遮蔽事件而非覆写历史）及原生产沙盒/Docker/Kubernetes 无缝迁移接口。生产部署与多基准验证表明，V1 在可忽略的事件溯源开销下大幅压低系统归因故障率。

**与主题的关系**: 归属 [Agent/Harness-RSI](../) 方向 0a「静态 / 运行时 Harness 与上下文工程基线」，是兼顾本地与云端沙盒移植、事件溯源与子代理上下文隔离的代表性生产级运行时底座（并支撑了 [Subagents vs Agent Skills](../../Skills/%5BNeurIPS%202026%5D%20Subagents-vs-Agent-Skills%20%28Microsoft-Cornell%29%20%E2%9C%85/) 等受控评测）。

## 对我们的用处

- 「不可变事件流 + 非破坏性 Condenser 遮蔽事件 + 无状态 `step()`」为构建可断点续跑、防上下文覆写失真且支持事后回放审计的多智能体控制底座提供了成熟工程范式。
- `AgentDelegateAction` 提供了隔离上下文派生原语，但其与父子契约投影、异构模型门控及跨工作树冲突消解的结合仍需上层控制流算法补齐。

## BibTeX

```bibtex
@inproceedings{wang2026openhands,
  title={The OpenHands Software Agent SDK: A Composable and Extensible Foundation for Production Agents},
  author={Wang, Xingyao and Rosenberg, Simon and Michelini, Juan and Smith, Calvin and Tran, Hoang and Nyst, Engel and Malhotra, Rohit and Zhou, Xuhui and Chen, Valerie and Brennan, Robert and Neubig, Graham},
  booktitle={Proceedings of Machine Learning and Systems (MLSys)},
  year={2026},
  eprint={2511.03690},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
