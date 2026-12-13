# DeLM: Decentralized Multi-Agent Systems with Shared Context

- **论文**: Decentralized Multi-Agent Systems with Shared Context
- **作者**: Yuzhen Mao, Jerry Gu, Aadi Chauhan, Qizheng Zhang, Hangoo Kang, Azalia Mirhoseini
- **机构**: Stanford University
- **发表**: arXiv 预印本（2026-06-09）
- **arXiv / DOI**: [arXiv:2606.10662](https://arxiv.org/abs/2606.10662)
- **代码 / 主页**: [DeLM 项目主页](https://yuzhenmao.github.io/DeLM/)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.10662`）

针对中心化多智能体编排中主代理阻塞等待子代理产生的**并行气泡（bubbles）**、同步轮次空转与信息中转损耗，Stanford 提出运行在现有编码代理 Harness 之上的去中心框架 **DeLM（Decentralized Language Models）**：用**全局共享上下文（Shared Context）与异步任务队列**取代阻塞式中心主代理，使并行智能体能够异步认领任务、即时发布阶段性发现并彼此修正补充。在 `Terminal-Bench 4.0`、`DeepSWE v1.1` 与 `SWE-bench Verified` 长程基准上，DeLM 全面超越 `Codex`、`Claude Code` 及其原生子代理和 `AOrchestra`，相对最强基线最高提分 `+17.5` 分且提速达 `2.49×`；在 120 分钟预算的 `ProgramBench` 从零建库任务上测试通过率领先 `Claude Code` 最高 `+19.9` 分。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，代表以「异步任务队列 + 去中心共享上下文」消除中心编排阻塞气泡的前沿架构。

## 对我们的用处

- 是检验「中心化契约编排 vs 去中心共享上下文」效率与冲突边界的重要新基线（已覆盖 `Terminal-Bench 4.0` 并直接击败 `AOrchestra`）。
- 去中心全员可见共享上下文在跨任务持续演进或存在噪声/冲突输入时缺乏作用域隔离与不变量约束投影，与控税与防污染控制面形成互补对照。

## BibTeX

```bibtex
@article{mao2026delm,
  title={Decentralized Multi-Agent Systems with Shared Context},
  author={Mao, Yuzhen and Gu, Jerry and Chauhan, Aadi and Zhang, Qizheng and Kang, Hangoo and Mirhoseini, Azalia},
  journal={arXiv preprint arXiv:2606.10662},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
