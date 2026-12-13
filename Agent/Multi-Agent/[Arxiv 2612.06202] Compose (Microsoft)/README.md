# Compose: Orchestrating Coding Agents for Large-Scale Multi-Repository Code Migrations

- **论文**: Compose: Orchestrating Coding Agents for Large-Scale Multi-Repository Code Migrations
- **作者**: Pantazis Deligiannis, Rahee Ghosh Peshawaria, Gabriela Martinez Sanchez, Galen Hunt
- **机构**: Microsoft CoreAI
- **发表**: arXiv 预印本（2026-12-03）
- **arXiv / DOI**: [arXiv:2612.06202](https://arxiv.org/abs/2612.06202)
- **代码**: 暂未见官方开源代码
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2612.06202`）

针对平台与依赖演进引发的大规模跨仓库代码迁移高人力重复成本问题，Microsoft CoreAI 提出中心化多仓库编码智能体编排系统 **Compose**：先将用户指令编译为记录迁移目标与全局不变量约束的**迁移契约（Contract）**，由各仓库内的编码智能体结合本地上下文执行具体改写，同时收集每座仓库的变更差分与验证证据（构建与回归检查），再对高频共现编辑按模式聚类分批呈报人类集中审阅，并将人工审批反馈带入后续受授权迭代轮次。在 10 项历史开源迁移评测中 6 项首轮即满足全部核心要求、其余 4 项经审阅反馈迭代完成；在微软内部跨 `350` 座仓库的 Parser SDK 迁移实战中，首轮即有 `285` 座仓库通过构建与语料库回归检查，再经两轮迭代全部收官（`4,036` 处编辑自动收敛为 `11` 类模式组）。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，展示「显式全局迁移契约 + 分布式证据收集 + AST/模式聚类人机协同迭代」的大规模工业编排控制面实践。

## 对我们的用处

- 将全局约束编译成不可变迁移契约、并强制子智能体回传可核验构建/回归证据再进入人工或下轮反馈，与父子契约投影和有界证据回执设计高度共鸣。

## BibTeX

```bibtex
@article{deligiannis2026compose,
  title={Compose: Orchestrating Coding Agents for Large-Scale Multi-Repository Code Migrations},
  author={Deligiannis, Pantazis and Peshawaria, Rahee Ghosh and Sanchez, Gabriela Martinez and Hunt, Galen},
  journal={arXiv preprint arXiv:2612.06202},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
