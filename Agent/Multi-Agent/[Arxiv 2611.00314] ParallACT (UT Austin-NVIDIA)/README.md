# ParallACT: Decentralized Multi-Agent Coordination and Communication in Shared Codebases

- **论文**: Decentralized Multi-Agent Coordination and Communication in Shared Codebases
- **作者**: Rishabh Mediratta, Lingyun Xiao, Peter Stone, Joydeep Biswas, Elias Stengel-Eskin
- **机构**: The University of Texas at Austin、NVIDIA
- **发表**: arXiv 预印本（2026-10-30）
- **arXiv / DOI**: [arXiv:2611.00314](https://arxiv.org/abs/2611.00314)
- **主页**: [ParallACT Project Page](https://lingyunxiao18.github.io/ParallACT/)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.00314`）

当不同人类开发者在共享代码仓库中同时向各自编码代理下发独立请求时，多个智能体在无中心编排器情形下并行改写同一仓库，单各自测可能通过、合入时却发生接口错配或逻辑对冲。本文构建了无中心编排多智能体编码基准 **ParallACT**，涵盖**互补任务对**（需共享一致接口方能协同）与**冲突任务对**（需以不兼容方式改写同一块代码），系统对照了联合单代理 Oracle 与不同执行顺序、仓库可见性、队友感知与通信通道设置下的多代理表现。实测揭示并行多智能体性能显著低于单代理 Oracle，尤其在冲突任务上 `Claude Code (Claude Opus 4.8)` 通过率从 `62%` 暴跌至 `16%`（合并代码往往只满足单一需求），且在另外两套 Harness × 三款开源权重模型的全 6 组配置中均复现同款暴跌；仅告知队友存在几乎无效，开放自由通信通道也仅能以额外 Token 代价换回极少部分性能。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，定量诊断无中心多智能体共享代码库并发协作在互补与冲突场景下的失效悬崖。

## 对我们的用处

- 为「无结构化协调的并行代码代理会在冲突修改下雪崩（`62% → 16%`）且自由自然语言聊天通信无法解决冲突」提供了极强实证基准。
- 直接支撑「派发前读写足迹分区 + 接口契约预锁定 + 必要时退化为串行/中心序列化」控制门控的必要性。

## BibTeX

```bibtex
@article{mediratta2026parallact,
  title={Decentralized Multi-Agent Coordination and Communication in Shared Codebases},
  author={Mediratta, Rishabh and Xiao, Lingyun and Stone, Peter and Biswas, Joydeep and Stengel-Eskin, Elias},
  journal={arXiv preprint arXiv:2611.00314},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
