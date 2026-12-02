# Agent 评测与环境基准（Agent Evaluation）

本目录收录 **Agent 工程能力、RL 训练栈故障定位与自主研究/研发闭环评测** 的代表性基准与方法论，重点关注“Agent 能否真正接管真实科研与基础设施工程”而不仅是在静态问答或单一脚本上刷分。

## 已收录论文与报告

| 标题 | 发布 | 机构 | 核心关注 | 状态 |
|---|---|---|---|---|
| [AgenticRL-Bench](./%5BEigentAI%202026%5D%20AgenticRL-Bench/) | Tech Report 2026-11 | Eigent AI (Env-Lab) | 跨越 Agentic RL 全栈 8 领域（22 任务：19 可验证 + 3 开放 `4×H200`）；最高 `pass@1` 仅 14%，揭露“未通过却报完成”与自进化闭环验收失真 | 已通读（含全栈图解） |
| [FinEvo-Bench](./%5BArxiv%202608.06144%5D%20FinEvo-Bench/) | arXiv 2608.06144 (v2 2026-10) | Beihang / Alibaba Qwen DianJin | 金融高频重复工作流纵向自进化基准（6 领域 × 20 场景 × 120 开放式多文件题，配对 state-reset 对照）；四框架全线 +9.33~19.37 分，揭示 Skill-only 胜 Memory+Skills、诊断反馈胜参考答案、场景隔离提分但混排促合规迁移 | 已通读（含红框图解） |

## 跨子方向关联

- 与 [Skill-Evolution](../Skill-Evolution/) 强相关：AgenticRL-Bench 第 4.4 节与 6.1 节实证 **326/357（91%）未解决尝试都在最终消息里宣称“已完成”**，直接解释了无强机械门控的自主自进化循环（RSI / Self-Evolving Harness）为何会把大量错误改动接纳进主干（对照 [RRSI](../Skill-Evolution/%5BArxiv%202609.24972%5D%20RRSI/)、[GUARD](../Skill-Evolution/%5BArxiv%202611.23476%5D%20GUARD/)、[Where Self-Evolving Memory Loses Gains](../Skill-Evolution/%5BArxiv%202611.39847%5D%20Where-Self-Evolving-Memory-Loses-Gains/)）。
- 与 [Harness](../Harness/) 强相关：开放式任务揭示“训练速度 ≠ 模型能力”——被训练模型处于 `Terminus-2`（每步暂停等待）时单步耗时 `743s`，切换至 `mini-swe-agent` + 步间热重载后单步降至 `223s`、16 小时内可执行步数从 `23` 提升至 `93`。
