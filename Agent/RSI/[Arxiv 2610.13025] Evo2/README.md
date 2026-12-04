# Evo^2: Evolving the Evolver through Weight-Harness Co-Evolution

| 元信息 | |
|---|---|
| **标题** | Evo^2: Evolving the Evolver through Weight-Harness Co-Evolution |
| **作者** | Chejian Xu, Shujian Zhang, Wenxuan Zhou, John Lambert, Beck Chen, Bo Li, Andrew Hard, Rajiv Mathews |
| **机构** | UIUC · **Google** 等 |
| **发表** | arXiv 预印本（2026-10-09） |
| **arXiv** | [arXiv:2610.13025](https://arxiv.org/abs/2610.13025) |
| **代码 / 资源** | 原文摘要未列代码仓 |
| **类型** | 权重 × Harness 共演化（单策略双角色 + EvoTIDE） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-03 基于 arXiv 官方元数据与完整摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

提出权重与 Harness 协同演化框架 **Evo^2**：单个策略模型同时承担 **Proposer（写 Harness 补丁）** 与 **Reflector（诊断改动效果并指导修订）** 双角色；再用 Harness 改动及其执行结果反哺训练两角色——配套 **EvoTIDE** 训练流水线（通过 edit extraction 与 prefix continuation 回收可用轨迹，再结合 SFT 与双角色交错 GRPO）。在 Polyglot 达 **`82.1%`**（最强基线 `62.6%`）、SWE-bench Verified 达 **`48.3%`**（最强基线 `41.0%`），跨基准迁移排名第一；双角色框架也适用于闭源模型（`GPT-5-mini` `24.4% → 48.3%`）。

## 对我们的用处

- **进化“进化器”本身**：不只用固定强模型搜 Harness，而是用交错 GRPO 同步把 Proposer 和 Reflector 自身练强，是权重-Harness 闭环的代表架构。

## BibTeX

```bibtex
@article{xu2026evo2,
  title={Evo^2: Evolving the Evolver through Weight-Harness Co-Evolution},
  author={Chejian Xu and Shujian Zhang and Wenxuan Zhou and John Lambert and Beck Chen and Bo Li and Andrew Hard and Rajiv Mathews},
  journal={arXiv preprint arXiv:2610.13025},
  year={2026},
  url={https://arxiv.org/abs/2610.13025}
}
```
