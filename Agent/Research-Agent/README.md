# 自主科研与科学发现智能体（Research Agent）

本目录收录 **自主科研（Autonomous Research / AI Scientist）** 方向的代表性论文，涵盖科研构想（Research Ideation）、领域文献知识压缩与表示、假说生成、端到端实验与论文写作闭环系统。纯科研/RL 栈评测与基准见 [Evaluation & Benchmark](../Evaluation-Benchmark/)，纯代码/Harness 递归自改进见 [Skill-Evolution](../Skill-Evolution/)，纯通用记忆系统见 [Memory](../Memory/)。

## 已收录论文

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| [InsightPro](./%5BArxiv%202611.40962%5D%20InsightPro/) | arXiv 2611.40962 (2026-11) | Navers Lab, Einsia.AI / Tsinghua | 将 256,227 篇十年 AI 论文离线压缩为 856 域的 `insights`（53,301）与 `problems`（51,858），单域 ~116k tokens（约 137× 体积压缩），使 1M 窗口容 ~8 完整域；38 域×5 模型领先 9 基线，37 域历史重建机制命中率近翻倍 | 已通读（含红框图解） |

## 跨子方向关联

- 与 [Memory](../Memory/) 强相关：InsightPro 的「按研究对象跨论文归并、保留适用/失败边界与冲突双方、源论文降级为溯源指针」本质是一种面向科研推理的离线结构化外部记忆表示，可与通用 Agent 记忆架构（如 G-Memory、MemEvolve）对照。
- 与 [Harness](../Harness/) 强相关：聚焦 1M 有限上下文窗口下的知识密度优化，同时在消融中通过 `Idea Card → Research Blueprint` 机制分离“核心想法价值”与“表述详略度”。
