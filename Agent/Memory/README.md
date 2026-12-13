# Agent 记忆机制（Memory）

本目录统一收录 **Agent 记忆系统与长程状态保持** 三条技术路线（2026-12-03 由原 `Memory`、`Parametric-Memory`、`Latent-Memory` 合并归拢，论文目录名保持不变）：

1. **外置与架构记忆（External / Agentic Memory）**：记忆记什么、怎么存取和演化（文本/图/多模态/工具化管理与元进化）；
2. **参数化记忆与测试时训练（Parametric Memory & TTT）**：把知识、反思或长上下文写进模型权重 / Fast Weights / 记忆池；
3. **隐式空间记忆与推理（Latent Memory & Reasoning）**：在连续 latent 空间中维护记忆或思考状态，不落成自然语言。

> 纯上下文压缩与运行框架见 [Harness](../Harness-RSI/)；大厂旗舰模型底层架构与注意力机制见 [Foundation-Models](../../Foundation-Models/)；Agent Skill 构造、优化与检索见 [Skills](../Skills/)；Harness/权重递归自改进见 [RSI](../Harness-RSI/)。

## 1. 外置与架构记忆（25 篇）

| 论文 | 发表 | 机构 | 核心机制 |
|---|---|---|---|
| [Survey: Memory in the Age of AI Agents](./%5BArxiv%202512.13564%5D%20Memory%20in%20the%20Age%20of%20AI%20Agents%20%28NUS-%E4%BA%BA%E5%A4%A7-%E5%A4%8D%E6%97%A6%29%20%E2%9C%85/) | arXiv 2512.13564 | NUS / 人大 / 复旦 / 北大 / NTU / OPPO 等 | **综述** - Forms × Functions × Dynamics 三维分类框架，400+ 文献 |
| ⭐ [Coconut](./%5BICLR%202025%5D%20Coconut%20%28Meta%29%20%E2%9C%85%E2%AD%90/) | ICLR 2025 | **Meta FAIR** / UC San Diego | Chain of Continuous Thought，hidden state 直接反馈做 latent reasoning，涌现 BFS |
| ⭐ [MA-LMM](./%5BCVPR%202024%5D%20MA-LMM%20%28Meta%29%20%E2%9C%85%E2%AD%90/) | CVPR 2024 | UMD / **Meta** / UCF | Dual memory bank (visual+query) + MBC 压缩，在线逐帧处理，plug-and-play |
| [G-Memory](./%5BNeurIPS%202025%20Spotlight%5D%20G-Memory%20%28NUS-%E5%90%8C%E6%B5%8E-NTU%29%20%E2%9C%85/) | NeurIPS 2025 Spotlight | NUS / 同济 / UCLA / A*STAR / NTU | 三层图记忆（Query → Insight → Interaction），双向遍历 + agentic update |
| ⭐ [MemAgent](./%5BICLR%202026%20Oral%5D%20MemAgent%20%28%E5%AD%97%E8%8A%82Seed-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | ICLR 2026 Oral (`2507.02259`) | **ByteDance Seed** / 清华 AIR | **工作记忆 RL**：固定长度覆写槽 + Multi-Conv DAPO，8K 窗口外推至 3.5M tokens（衰退 <5%） |
| [VisMem](./%5BArxiv%202511.11007%5D%20VisMem%20%28NUS-%E5%A4%8D%E6%97%A6-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) | arXiv 2511.11007 | NUS / 复旦 / 清华 / 浙大 / 中科大 / vivo | 短期（视觉）+ 长期（语义）latent vision memory，特殊 token 按需调用，两阶段 GRPO |
| ⭐ [Mirage](./%5BArxiv%202506.17218%5D%20Mirage%20%28MIT%29%20%E2%9C%85%E2%AD%90/) | arXiv 2506.17218 | UMass Amherst / **MIT** | Machine Mental Imagery，hidden state 重铸为 latent visual token，两阶段 SFT+RL |
| ⭐ [MemEvolve](./%5BArxiv%202512.18746%5D%20MemEvolve%20%28OPPO-NUS%29%20%E2%9C%85%E2%AD%90/) | ICML 2026 | OPPO AI Agent Team / LV-NUS | EvolveLab 四组件统一记忆库（12 套系统）+ 双层元进化（Diagnose-and-Design），完整批读 |
| ⭐ [AgeMem](./%5BArxiv%202601.01885%5D%20AgeMem%20%28%E9%98%BF%E9%87%8C-%E6%AD%A6%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) | arXiv 2601.01885 | Alibaba Group / 武汉大学 | 统一 LTM+STM 为 tool action，三阶段渐进 RL + step-wise GRPO |
| [Mem-T](./%5BArxiv%202601.23014%5D%20Mem-T%20%28%E5%8C%97%E5%A4%A7-NUS-NTU%29%20%E2%9C%85/) | arXiv 2601.23014 | PKU / NUS / NTU | 层次化记忆数据库 + 密集化奖励训练 Memory Agent |
| [MemSkill](./%5BNeurIPS%202026%5D%20MemSkill%20%28NTU%29%20%E2%9C%85/) | NeurIPS 2026 (`2602.02474`) | NTU Singapore 等 | **外置（已精读）** - 将内存读写抽象为可学习进化 Skill：Controller（PPO）+ Executor + Designer 闭环自进化 |
| [AutoMem](./%5BNeurIPS%202026%5D%20AutoMem%20%28Stanford%29/) | NeurIPS 2026 (`2607.01224`) | **Stanford** | **外置（基础收录）** - 元记忆双外环进化文件系统读写原语，冻结任务策略 + LoRA 专训记忆技能 |
| [LatentMem](./%5BArxiv%202602.03036%5D%20LatentMem%20%28%E5%90%8C%E6%B5%8E-%E4%B8%8A%E6%B5%B7AI%20Lab-NUS%29%20%E2%9C%85/) | arXiv 2602.03036 | 同济 / Shanghai AI Lab / NUS / CUHK / 南大 / 上交 | 可学习多智能体 latent memory，Memory Composer + LMPO，角色感知 + token 高效 |
| [MemGen](./%5BICLR%202026%5D%20MemGen%20%28NUS%29%20%E2%9C%85/) | ICLR 2026 | NUS | 生成式隐式记忆，推理-记忆交织，超 ExpeL/AWM 38% |
| ⭐ [Hy-Memory-30B-A3B](./%5BArxiv%202610.22196%5D%20Hy-Memory-30B-A3B%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2610.22196 | **Tencent Hunyuan** | （基础收录）Memory OPD + Attributed RL 专训 30B-A3B MoE 记忆写入器，全胜 Mem0/MemOS/EverMemOS（`55.49%` 胜 Opus 5） |
| [State-Contamination](./%5BArxiv%202605.16746%5D%20State-Contamination%20%28UIUC%29/) | arXiv 2605.16746 | **UIUC** | （基础收录）揭示 **Memory Laundering（记忆洗白）**与亚阈值传播缺口（SPG），证实清洗必须前置在摘要写入前 |
| [MIMPA](./%5BArxiv%202611.31307%5D%20MIMPA%20%28KoreaU%29/) | arXiv 2611.31307 | Korea University | （基础收录）内部人仅凭普通协作参与权将载荷写入成功经验记录，跨任务持续误导后续良性代理（`ahnji0520/MIMPA-code`） |
| [Repeated-Handoff-Compression](./%5BArxiv%202611.18642%5D%20Repeated-Handoff-Compression%20%28%E5%8C%97%E9%82%AE%29/) | arXiv 2611.18642 | 北邮 | （基础收录）分离换人、压缩和逐轮压缩造成的信息损失 |
| [Invalidation-Contracts](./%5BArxiv%202609.00243%5D%20Invalidation-Contracts%20%28South%20Dakota%20State%20University-Siemens%29/) | arXiv 2609.00243 | South Dakota State University-Siemens | （基础收录）用服务端版本与依赖范围决定跨轮缓存的修复建议何时失效 |
| [ERRAND](./%5BArxiv%202609.29545%5D%20ERRAND%20%28South%20Dakota%20State%20University%29/) | arXiv 2609.29545 | South Dakota State University | （基础收录）在固定动作额度中选择最值得复查的旧知识 |
| [Concord](./%5BArxiv%202610.05281%5D%20Concord%20%28%E9%A6%99%E6%B8%AF%E5%A4%A7%E5%AD%A6%29/) | arXiv 2610.05281 | 香港大学 | （基础收录）把上下文中的工具观察与随后会变化的文件来源连接起来 |
| [Dependency-Aware-Context-Graphs](./%5BArxiv%202611.19859%5D%20Dependency-Aware-Context-Graphs%20%28Scale%20AI%29/) | arXiv 2611.19859 | Scale AI | （基础收录）依赖图定位受变化影响的输出，再判断哪些决定真的需要重算 |
| [The-Memory-Trust-Gap](./%5BArxiv%202609.01852%5D%20The-Memory-Trust-Gap%20%28PayPal%20AI%29/) | arXiv 2609.01852 | PayPal AI | （基础收录）在确需记忆与旧记忆冲突两种条件下区分有益使用和盲目信任 |
| [Learning-to-Share](./%5BICML%202026%5D%20Learning-to-Share%20%28UCF%29/) | [ICML 2026](https://proceedings.mlr.press/v306/fioresi26a.html) | UCF | 学习选择哪些中间结果应写入跨团队共享记忆 |
| [Grounded-Cache-Routing](./%5BArxiv%202605.27494%5D%20Grounded-Cache-Routing/) | [arXiv 预印本](https://arxiv.org/abs/2605.27494v1) | 未列机构 | 在检索问答中用当前证据判断旧答案是否仍适用 |

## 2. 参数化记忆与 TTT（9 篇）

| 论文 | 发表 | 机构 | 核心机制 |
|---|---|---|---|
| [MemoryLLM](./%5BICML%202024%5D%20MemoryLLM%20%28UCSD-Amazon%29%20%E2%9C%85/) | ICML 2024 | UCSD / Amazon / UCLA | Transformer 隐空间 memory pool（1B params），免反传自更新，百万次更新无退化 |
| ⭐ [M+](./%5BICML%202025%5D%20M-Plus%20%28UCSD-MIT%29%20%E2%9C%85%E2%AD%90/) | ICML 2025 | UCSD / **MIT-IBM Watson AI Lab** / IBM / USTC / AI2 | MemoryLLM + CPU 端 Long-Term Memory + 联合训练检索器，知识保留 20k → 160k+ |
| ⭐ [Titans](./%5BArxiv%202501.00663%5D%20Titans%20%28Google%29%20%E2%9C%85%E2%AD%90/) | arXiv 2501.00663 | **Google Research** | Neural long-term memory（surprise metric + momentum + weight decay），MAC/MAG/MAL，2M+ context |
| ⭐ [Nested Learning](./%5BNeurIPS%202025%5D%20Nested-Learning%20%28Google%29%20%E2%9C%85%E2%AD%90/) | NeurIPS 2025 | **Google Research** | 嵌套优化范式，优化器 = 联想记忆，Continuum Memory System + Hope 架构 |
| ⭐ [ParamMem](./%5BArxiv%202602.23320%5D%20ParamMem%20%28CMU%29%20%E2%9C%85%E2%AD%90/) | arXiv 2602.23320 | MBZUAI / **CMU** 等 | 参数化 reflection 记忆，LoRA 编码跨样本反思模式，~500 样本即有效 |
| ⭐ [In-Place TTT](./%5BICLR%202026%5D%20In-Place%20TTT%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) | ICLR 2026 | **ByteDance Seed** / PKU | MLP $W_{\text{down}}$ 复用为 fast weights，NTP 对齐目标 + chunk-wise 更新 |
| ⭐ [LaCT (TTT Done Right)](./%5BArxiv%202505.23884%5D%20TTT-Done-Right%20%28MIT%29%20%E2%9C%85%E2%AD%90/) | arXiv 2505.23884 | **MIT** / Adobe Research | **Large Chunk TTT** - chunk size 2K~1M，GPU 利用率 <5%→70%，SwiGLU+Muon，三模态 |
| ⭐ [TTT-E2E](./%5BArxiv%202512.23675%5D%20E2E-TTT-LongContext%20%28NVIDIA-Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/) | arXiv 2512.23675 | Astera / NVIDIA / **Stanford** / **UC Berkeley** / UCSD | 标准 SWA Transformer + inner-loop NTP TTT + outer-loop meta-learning，128K prefill 2.7× 加速 |
| ⭐ [Cortex](./%5BArxiv%202610.20399%20TR%5D%20Cortex%20%28%E5%AD%97%E8%8A%82Seed-%E6%B5%99%E5%A4%A7%29%20%E2%AD%90/) | arXiv 2610.20399 | **ByteDance Seed** × 浙大 | （基础收录）前瞻性查询蒸馏为结构化 FFN 更新，50 次连续编辑恢复 `88.9%` 增益并保留 `99.8%` 非目标能力 |

## 3. 隐式空间推理（1 篇）

| 论文 | 发表 | 机构 | 核心机制 |
|---|---|---|---|
| ⭐ [DMLR](./%5BArxiv%202512.12623%5D%20DMLR%20%28Stanford%29%20%E2%9C%85%E2%AD%90/) | arXiv 2512.12623 | UCSB / **Stanford** / UCSC | **Test-time + Training-free** 多模态 latent 推理，$L=4$ 可优化 latent think tokens + Dynamic Visual Injection |

## 跨子方向关联

- **结构化技能超图对照**：[Agent/Skills](../Skills/) 的 [HyperSkill (NeurIPS 2026)](../Skills/%5BNeurIPS%202026%5D%20HyperSkill%20%28Northwestern-USC%29%20%E2%9C%85/) 用 $n$-元超图同时建模子任务节点与正/负技能节点并周期剪枝合并，直接与本目录图记忆（[G-Memory](./%5BNeurIPS%202025%20Spotlight%5D%20G-Memory%20%28NUS-%E5%90%8C%E6%B5%8E-NTU%29%20%E2%9C%85/)、`HippoRAG`、`PlugMem`）和 [MemSkill](./%5BNeurIPS%202026%5D%20MemSkill%20%28NTU%29%20%E2%9C%85/) 构成跨方向对照。
- **测试时强化学习极值搜索 vs 序列自监督 TTT**：本目录第 2 节（[LaCT](./%5BArxiv%202505.23884%5D%20TTT-Done-Right%20%28MIT%29%20%E2%9C%85%E2%AD%90/)、[TTT-E2E](./%5BArxiv%202512.23675%5D%20E2E-TTT-LongContext%20%28NVIDIA-Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/)、[In-Place TTT](./%5BICLR%202026%5D%20In-Place%20TTT%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/)）通过自监督 Next-Token Prediction / KV 绑定损失在推理期更新 fast weights 以处理长上下文记忆；而 [RSI/TTT-Discover](../Harness-RSI/%5BArxiv%202601.16175%5D%20TTT-Discover%20%28Stanford-Berkeley%29%20%E2%9C%85%E2%AD%90/)（Yu Sun 等同门团队新作）则不改架构与预训练，直接在测试时以**外部可验证连续奖励**和自适应熵效用目标 $J_\beta$ 对单题做在线 `LoRA` 强化学习 + `max`-`PUCT` 状态复用，专门冲刺单次最优解而非平均泛化。
