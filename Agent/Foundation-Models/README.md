# 大厂旗舰模型与架构技术报告（Foundation Models & Architecture）

本目录收录 **大厂旗舰底座模型的架构级论文与系统技术报告**（如 DeepSeek、Kimi / Moonshot、Qwen、ByteDance Seed、Tencent Hunyuan、Anthropic、OpenAI、Google DeepMind 等），重点关注真正改变能力上限与成本曲线的底层设计：

- **模型架构创新**：稀疏注意力（MLA / NSA / MoBA 等）、MoE 路由与负载均衡、线性/混合注意力、长上下文与 KV Cache 架构、残差与归一化改进；
- **系统级预训练与 Agentic 后训练配方**：大规模 RL（GRPO / DAPO / Verifiable RL）、工具调用与长程推理内化、训练-推理基础设施协同（FP8 / 异步 RL 流水线）。

> 纯外部记忆与测试时参数化记忆（TTT / Fast Weights）见 [Memory](../Memory/)；运行时上下文框架见 [Harness](../Harness/)；Skill / Harness 自改进见 [RSI](../RSI/)；通用评测基准见 [Evaluation-Benchmark](../Evaluation-Benchmark/)。

## 已收录论文（1 篇）

| 标题 | 发布 | 机构 | 核心架构 / 技术亮点 | 状态 |
|---|---|---|---|---|
| ⭐ [Seed2.0 Model Card](./%5BArxiv%202607.00248%5D%20Seed2.0%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2607.00248 (2026-06) | **ByteDance Seed** | **前瞻性评测牵引的旗舰底座**：聚焦真实复杂场景，重点攻克**长尾知识**与**复杂指令遵循**，统筹推理、视觉与搜索能力以支撑长程真实任务 | 基础收录 |
