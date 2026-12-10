# TideSand: Performance-Accurate Sandbox Multiplexing for LLM Agents

- **论文地址**: https://arxiv.org/abs/2611.31118
- **代码 / 项目主页**: [GitHub (`TideSand/tidelet`)](https://github.com/TideSand/tidelet)
- **发布日期 / 机构**: 2026-11，UC Berkeley / Harbor Framework / Georgia Tech / Stanford University
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Training-RL-Infra](../README.md) 中专攻**高性能评测/自动科研 Agent 沙盒的「高密度超分复用与测量保真（Tool-Call Fidelity）」**工作，与 `DSec` 形成互补。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

解决传统沙盒超分并发时 CPU/内存争抢扭曲编译/基准计时信号、导致性能调优与 RL 奖励失真的痛点，提出工具级感知调度 + 推测换出 + 选择性回滚，比独占预留高 **3.8×–10×** 吞吐且将 AlgoTune 评测误差压低 **19×**。

## 核心机制与主要结论

- **定义 Tool-Call Fidelity**：揭示当 Agent 在 LLM 推理空闲期静默等待时独占沙盒浪费极高，但粗糙超分并发会污染基准测试等时延敏感工具调用的耗时与结果甚至双向篡改 RL 奖励。
- **Agent-Aware 三件套机制**：（1）在工具调用粒度错峰排程避免突发编译竞争；（2）**Speculative Swapping**：当沙盒切回等 LLM 响应时预先把内存换出并在下次工具调用前抢先恢复；（3）**Selective Rollback**：一旦探测到突发争抢，精准对受影响沙盒在关键点恢复重跑而非放任噪声污染观测。
- **6 组模型–负载评测**：在 `AlgoTune`、`Terminal-Bench 4.0` 与 `Terminal-Bench Science` 上相比严格预留提升 **3.8×–10×** 吞吐并保持测量保真，对比普通超分基线提升 **7%–44%** 保真度，且在 AlgoTune 将评估偏差缩减 **19×**。

## 对我们的用处

- 对于运行自动化系统调优、Kernel Agent 评测及端到端 Coding Benchmark 集群极具指导价值：不仅要看 pass@1，更要防沙盒资源争抢污染延迟 reward。

## BibTeX

```bibtex
@article{li2026tidesand,
  title={TideSand: Performance-Accurate Sandbox Multiplexing for LLM Agents},
  author={Li, Shulu and Li, Hanchen and Chen, Xiaokun and Mang, Qiuyang and Chen, Hanfei and Kwok, Jacky and Yu, Hanfei and Cheung, Alvin and Lee, Edward A. and Gonzalez, Joseph E. and Stoica, Ion},
  journal={arXiv preprint arXiv:2611.31118},
  year={2026}
}
```
