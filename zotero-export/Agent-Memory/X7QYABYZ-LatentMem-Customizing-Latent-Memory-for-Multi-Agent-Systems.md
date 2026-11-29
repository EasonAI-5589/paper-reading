# LatentMem: Customizing Latent Memory for Multi-Agent Systems

| Field | Value |
|---|---|
| Zotero item | `X7QYABYZ` |
| Authors | Fu, Xue, Li, He, Huang, Qu |
| Date | 2026-02-03 |
| URL | https://arxiv.org/abs/2602.03036 |
| Tags | paper-reading, read |
| Exported | 2026-11-29 |

## Note

# LatentMem: Customizing Latent Memory for Multi-Agent Systems

**作者**: Muxin Fu, Guibin Zhang, Xiangyuan Xue, Yafu Li, Zefeng He, Siyuan Huang, Xiaoye Qu, Yu Cheng, Yang Yang
**机构**: Tongji University, Shanghai AI Laboratory, NUS, CUHK, Nanjing University, SJTU
**链接**: [arXiv 2602.03036](https://arxiv.org/abs/2602.03036) | [GitHub](https://github.com/KANABOON1/LatentMem)

## 一句话总结

提出 LatentMem，一个可学习的多智能体 latent memory 框架：用 memory composer 将历史轨迹压缩为角色感知的固定长度 latent token，并通过 LMPO（基于 GRPO 的强化学习）端到端优化 memory 质量，在 6 个 benchmark、4 个 MAS 框架上取得最高 19.36% 的提升。

## 核心贡献

1. **LatentMem 框架**：experience bank + memory composer，将原始轨迹压缩为角色感知、固定长度的 latent memory，注入 agent 推理过程
2. **LMPO 优化算法**：基于 GRPO 的 token-level 策略优化，通过 latent memory 的可微性将任务反馈反传到 memory composer
3. **高效 + 泛化**：token 用量减少 50%，推理时间降至 2/3；在 unseen MAS 框架和 OOD 数据集上仍有显著提升
4. **即插即用**：不修改底层 MAS 框架架构，直接通过 latent token 注入增强 agent

## 📖 批读导航

| Section | 内容 |
| [00 - Abstract](https://github.com/EasonAI-5589/paper-reading/tree/main/Agent-Memory/%5BArxiv%202602.03036%5D%20LatentMem/sections/00-abstract.md) | 摘要：问题定义 + 方法概览 + 主要结果 |
| [01 - Introduction](https://github.com/EasonAI-5589/paper-reading/tree/main/Agent-Memory/%5BArxiv%202602.03036%5D%20LatentMem/sections/01-introduction.md) | 动机：memory homogenization + information overload |
| [02 - Related Works](https://github.com/EasonAI-5589/paper-reading/tree/main/Agent-Memory/%5BArxiv%202602.03036%5D%20LatentMem/sections/02-related-works.md) | LLM-based MAS + Multi-agent memory 相关工作 |
| [03 - Preliminary](https://github.com/EasonAI-5589/paper-reading/tree/main/Agent-Memory/%5BArxiv%202602.03036%5D%20LatentMem/sections/03-preliminary.md) | 符号定义 + 问题形式化 |
| [04 - Methodology](https://github.com/EasonAI-5589/paper-reading/tree/main/Agent-Memory/%5BArxiv%202602.03036%5D%20LatentMem/sections/04-methodology.md) | LatentMem 框架：Experience Bank + Memory Composer + LMPO |
| [05 - Experiments](https://github.com/EasonAI-5589/paper-reading/tree/main/Agent-Memory/%5BArxiv%202602.03036%5D%20LatentMem/sections/05-experiments.md) | 6 benchmarks × 4 MAS 框架，主实验 + 消融 + Case Study |
| [06 - Conclusion](https://github.com/EasonAI-5589/paper-reading/tree/main/Agent-Memory/%5BArxiv%202602.03036%5D%20LatentMem/sections/06-conclusion.md) | 总结 + Impact Statement |
| [07 - Appendix](https://github.com/EasonAI-5589/paper-reading/tree/main/Agent-Memory/%5BArxiv%202602.03036%5D%20LatentMem/sections/07-appendix.md) | 实验细节、额外结果、Prompt 模板、示例轨迹 |

## 📊 Citation Landscape

>

数据来源: [Semantic Scholar](https://www.semanticscholar.org/paper/dfd9cf2191e91dbd6ceb683831d0d554916b0b56) | [Connected Papers](https://www.connectedpapers.com/main/2602.03036)

### TLDR (Semantic Scholar 自动生成)

>

LatentMem proposes a learnable multi-agent memory framework that customizes agent-specific memories in a token-efficient manner, introducing Latent Memory Policy Optimization (LMPO) which propagates task-level optimization signals through latent memories to the composer, encouraging it to produce compact and high-utility representations.

### 引用统计

| 指标 | 数值 |
| 参考文献数 | 71 |
| 被引次数 | 0 (2026-02 新论文) |
| Influential Citations | 0 |

### 参考文献分组 (Top 5 per category, by citations)

#### Multi-Agent Systems

- **MetaGPT: Meta Programming for Multi-Agent Collaborative Framework** (2023) — 1,367 citations [arXiv](https://arxiv.org/abs/2308.00352)
- **Improving Factuality and Reasoning in Language Models through Multiagent Debate** (2023) — 1,275 citations [arXiv](https://arxiv.org/abs/2305.14325)
- **CAMEL: Communicative Agents for "Mind" Exploration of Large Language Model Society** (2023) — 1,047 citations [arXiv](https://arxiv.org/abs/2303.17760)
- **AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation** (2023) — 1,045 citations [arXiv](https://arxiv.org/abs/2308.08155)
- **Encouraging Divergent Thinking in Large Language Models through Multi-Agent Debate** (2023) — 871 citations [arXiv](https://arxiv.org/abs/2305.19118)

#### Agent Memory

- **A-MEM: Agentic Memory for LLM Agents** (2025) — 250 citations [arXiv](https://arxiv.org/abs/2502.12110)
- **Memory in the Age of AI Agents** (2025) — 55 citations [arXiv](https://arxiv.org/abs/2512.13564)
- **From Human Memory to AI Memory: A Survey on Memory Mechanisms in the Era of LLMs** (2025) — 52 citations [arXiv](https://arxiv.org/abs/2504.15965)
- **Agent KB: Leveraging Cross-Domain Experience for Agentic Problem Solving** (2025) — 31 citations [arXiv](https://arxiv.org/abs/2507.06229)
- **MemGen: Weaving Generative Latent Memory for Self-Evolving Agents** (2025) — 19 citations [arXiv](https://arxiv.org/abs/2509.24704)

#### LLM Reasoning & RL

- **DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models** (2024) — 4,490 citations [arXiv](https://arxiv.org/abs/2402.03300)
- **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** (2025) — 1,214 citations [arXiv](https://arxiv.org/abs/2503.14476)
- **A Survey of Efficient Reasoning for Large Reasoning Models** (2025) — 109 citations [arXiv](https://arxiv.org/abs/2503.21614)

#### Benchmarks & Datasets

- **TriviaQA: A Large Scale Distantly Supervised Challenge Dataset** (2017) — 3,440 citations [arXiv](https://arxiv.org/abs/1705.03551)
- **LiveCodeBench: Holistic and Contamination Free Evaluation of LLMs** (2024) — 1,109 citations [arXiv](https://arxiv.org/abs/2403.07974)
- **AgentBoard: An Analytical Evaluation Board of Multi-turn LLM Agents** (2024) — 142 citations [arXiv](https://arxiv.org/abs/2401.13178)

### 🔗 推荐论文 (Semantic Scholar Recommendations)

| 论文 | 年份 | 引用数 |
| [StackPlanner: Centralized Hierarchical MAS with Task-Experience Memory](https://arxiv.org/abs/2601.05890) | 2026 | 1 |
| [AMA: Adaptive Memory via Multi-Agent Collaboration](https://arxiv.org/abs/2601.20352) | 2026 | 0 |
| [UMEM: Unified Memory Extraction and Management Framework](https://arxiv.org/abs/2602.10652) | 2026 | 0 |
| [MemEvolve: Meta-Evolution of Agent Memory Systems](https://arxiv.org/abs/2512.18746) | 2025 | 12 |
| [Agent Primitives: Reusable Latent Building Blocks for MAS](https://arxiv.org/abs/2602.03695) | 2026 | 0 |
| [E-mem: Multi-agent based Episodic Context Reconstruction](https://arxiv.org/abs/2601.21714) | 2026 | 0 |
| [MemBuilder: Reinforcing LLMs for Long-Term Memory Construction](https://arxiv.org/abs/2601.05488) | 2026 | 0 |
| [Fine-Mem: Fine-Grained Feedback Alignment for Long-Horizon Memory](https://arxiv.org/abs/2601.08435) | 2026 | 0 |
| [ProcMEM: Learning Reusable Procedural Memory via Non-Parametric PPO](https://arxiv.org/abs/2602.01869) | 2026 | 0 |
| [MAGMA: Multi-Graph based Agentic Memory Architecture](https://arxiv.org/abs/2601.03236) | 2026 | 0 |

## 关键数字

| 指标 | 数值 |
| 最大性能提升 (vs vanilla) | 19.36% (PopQA, MacNet) |
| 最大性能提升 (vs SOTA memory) | 16.20% (TriviaQA, AutoGen) |
| Token 节省 | ~50% fewer tokens |
| 推理时间 | ~2/3 of mainstream memory |
| Latent memory 长度 | L'=8 tokens |
| OOD 提升 (PDDL) | +7.10% |
| Unseen MAS 提升 (CAMEL) | +7.90% |
| vs MARTI (multi-agent finetuning) | +11.73% on TriviaQA |

完整批读笔记（逐节原文 + 批注）：[Agent-Memory/[Arxiv 2602.03036] LatentMem](https://github.com/EasonAI-5589/paper-reading/tree/main/Agent-Memory/%5BArxiv%202602.03036%5D%20LatentMem)
