# Multi-Agent 专题地图（31 篇）

> 收录通用**多智能体协作、任务派发（Dispatch）、动态通信拓扑、异构路由、Worktree 并发与状态协同、多轮交互与跨会话交接机制**相关研究工作（共 **31 篇**，其中 3 篇全文精读、28 篇基础收录）。
>
> 与周边子方向的边界：
> - 围绕单份 `SKILL.md` 过程知识包优化、组合与子代理对比的论文保留在 [Agent/Skills](../Skills/)；
> - 以单代理运行时 Harness、上下文工程与跨边界安全隔离或全仓 RSI 为主的工作保留在 [Agent/Harness-RSI](../Harness-RSI/)；
> - 专门以 Agent 记忆读写与污染防线为核心的论文保留在 [Agent/Memory](../Memory/)；
> - 面向宏观经济与社会市场仿真的多智能体系统保留在 [Agent/Economic-World-Model](../Economic-World-Model/)；
> - 纯评测基准、失败分类学与审计（如 `Rethink-MAS`、`MAST`、`ChainSWE`、`SWE-TaskFlow`、`MemoryDojo`）保留在 [Agent/Evaluation-Benchmark](../Evaluation-Benchmark/) 并在此建立互链。

## 1. 动态拓扑、工作流搜索与异构路由（15 篇）

| 论文 | 发表 / ID | 机构 | 核心机制与账单要点 | 状态 |
|---|---|---|---|---|
| [MetaGPT](./%5BICLR%202024%20Oral%5D%20MetaGPT%20%28DeepWisdom-%E6%B8%AF%E4%B8%AD%E6%B7%B1%29/) | **ICLR 2024 Oral** (`2308.00352`) | DeepWisdom / KAUST / 厦大 / 港中深等 | 将软件工程 SOP 编入固定角色流水线与结构化工件消息池（`geekan/MetaGPT`） | 基础收录 |
| [AgentSquare](./%5BICLR%202025%5D%20AgentSquare%20%28%E6%B8%85%E5%8D%8E%29/) | **ICLR 2025 Poster** (`2410.06153`) | 清华大学 | 抽象 Planning/Reasoning/Tool/Memory 四模块统一 I/O 与演化重组（`tsinghua-fib-lab/AgentSquare`） | 基础收录 |
| [AFlow](./%5BICLR%202025%20Oral%5D%20AFlow%20%28DeepWisdom-%E6%B8%AF%E7%A7%91%E5%B9%BF%29/) | **ICLR 2025 Oral** (`2410.10762`) | DeepWisdom / 港科广 / 人大 / 南大 / 复旦等 | 代码化工作流 MCTS 离线搜索（任务级静态图；主帕累托表未计 20 轮搜索开销，`FoundationAgents/AFlow`） | 基础收录 |
| [G-Designer](./%5BICML%202025%20Spotlight%5D%20G-Designer%20%28%E5%90%8C%E6%B5%8E-%E6%B8%AF%E4%B8%AD%E6%96%87-NUS%29/) | **ICML 2025 Spotlight** (`2410.11782`) | 同济 / 港中文 / NUS / Emory / 中科大 / UNC | VGAE 变分图自编码器按任务编码动态生成稀疏通信拓扑（`yanweiyue/GDesigner`） | 基础收录 |
| [MaAS](./%5BICML%202025%20Oral%5D%20MaAS%20%28NUS-%E5%90%8C%E6%B5%8E-NTU%29/) | **ICML 2025 Oral** (`2502.04180`) | **NUS** / 同济 / **NTU** / 上海 AI Lab / 中科大 | $L=4$ 概率超网按单题采样算子 DAG + `Early-Exit`；完整拆分训练/推理 Prompt/Completion Token、USD 与总时间（`bingreeky/MaAS`） | 基础收录 |
| [MasRouter](./%5BACL%202025%5D%20MasRouter%20%28%E5%90%8C%E6%B5%8E-%E6%AD%A6%E5%A4%A7-NTU%29/) | **ACL 2025 Main** (`2502.11133`) | 同济 / 武大 / **NTU** / IDEA | 级联控制器联合决策协作模式、角色分配与异构 LLM 路由（`yanweiyue/masrouter`） | 基础收录 |
| [Puppeteer](./%5BNeurIPS%202025%5D%20Puppeteer%20%28%E6%B8%85%E5%8D%8E-%E4%B8%8A%E4%BA%A4%29/) | **NeurIPS 2025 Poster** (`2505.19591`) | 清华 / 上交 / 北邮 / 西门子 / Tencent Robotics X | REINFORCE 逐轮序列激活单个 `(m,r,t)` Agent 并学习 `Terminator` 早停（`OpenBMB/ChatDev` `puppeteer` 分支） | 基础收录 |
| [MAS-ZERO](./%5BArxiv%202505.14996%5D%20MAS-ZERO%20%28Salesforce-MIT%29/) | arXiv 2505.14996 (SEA@NeurIPS 2025 Oral) | **Salesforce** / **MIT** | 零验证集推理期元反馈自设计并支持退化简化配置（`SalesforceAIResearch/MAS-Zero`） | 基础收录 |
| [AgentOrchestra](./%5BArxiv%202506.12508%5D%20AgentOrchestra%20%28Skywork-NTU%29/) | arXiv 2506.12508 | Skywork AI / **NTU** | TEA（Tool-Environment-Agent）资源生命周期协议 + 分层规划多代理框架 | 基础收录 |
| [Scaling-Agent-Systems](./%5BNature%20Machine%20Intelligence%202026%5D%20Scaling-Agent-Systems%20%28Google-MIT%29%20%E2%9C%85/) | ***Nature Machine Intelligence* 2026** (`2512.08296`) | **Google Research** / **DeepMind** / **MIT** | 260 个配置，45% 是域内经验线。BrowseComp-Plus 的 7 个集中式异构配置平均 −12.57 个百分点，去中心化 6 个平均 +2.00 | ✅ 全文精读 |
| [MAS-Orchestra](./%5BICML%202026%5D%20MAS-Orchestra%20%28Salesforce-MIT%29%20%E2%9C%85/) | **ICML 2026 Poster** (`2601.14652`) | **Salesforce Research** / **MIT** / UW-Madison | 一次生成代理与边，子代理可多轮执行。对照人工指定的协作程度、五轴数据版本及全节点计费范围 | ✅ 全文精读 |
| [AOrchestra](./%5BICML%202026%5D%20AOrchestra%20%28DeepWisdom-%E6%B8%AF%E7%A7%91%E5%B9%BF%29%20%E2%9C%85/) | **ICML 2026 Poster** (`2602.03786`) | DeepWisdom / 港科广 / 人大 / 华东师大 / Mila | 逐轮选择指令、上下文、工具和模型。比对正式版费用、连续派发时的工作区及统一判分 | ✅ 全文精读 |
| [DyTopo](./%5BArxiv%202602.06039%5D%20DyTopo%20%28%E5%8C%97%E5%A4%A7-Gatech-%E4%B8%9C%E5%8D%97-%E6%B8%85%E5%8D%8E%29/) | arXiv 2602.06039 | 北大 / Georgia Tech / 东南 / 清华 | 零训练按轮生成 `Query/Key` 短描述做余弦匹配稀疏路由（16 格均胜；作者官方代码暂未公开） | 基础收录 |
| [AgentConductor](./%5BICML%202026%5D%20AgentConductor%20%28%E4%B8%8A%E4%BA%A4-%E7%BE%8E%E5%9B%A2%29/) | **ICML 2026 Poster** (`2602.17100`) | 上海交通大学 / 美团 | SFT + GRPO 生成难度校准 YAML 分层 DAG 并结合沙盒报错演化（硬截断 $K=2$ 轮；作者官方代码暂未公开） | 基础收录 |
| [AgentRouter](./%5BArxiv%202609.22951%5D%20AgentRouter%20%28BostonU-UT%20Austin%29/) | arXiv 2609.22951 (ICML 2026 AgenticUQ Workshop, non-archival) | Boston Univ. / UT Austin | `12M` 参数轻量步级分类器（`<5ms`）按轨迹步复杂度路由 4 档模型，降本 `72%` 且保质 `97.3%` | 基础收录 |

## 2. 共享代码库并发、Worktree 隔离与跨会话交接（8 篇）

| 论文 | 发表 / ID | 机构 | 核心机制与关键发现 | 状态 |
|---|---|---|---|---|
| [CodeCRDT](./%5BArxiv%202510.18893%5D%20CodeCRDT/) | arXiv 2510.18893 | Independent | 用 CRDT 强最终一致性实现无锁观测驱动并发编码（0% 语法冲突，仍遗留 `5%–10%` 语义冲突） | 基础收录 |
| [CAID](./%5BCOLM%202026%5D%20CAID%20%28CMU%29/) | **COLM 2026** (`2603.21489`) | **CMU** (LTI) | 中心依赖规划 + 异步执行 + `git worktree/commit/merge` 测试验证合流（跨三模型 `PaperBench +6.1/+7.4/+25.6 pp`、`Commit0-Lite +6.0/+3.6/+14.7 pp`，`JiayiGeng/CAID`） | 基础收录 |
| [STORM](./%5BNeurIPS%202026%5D%20STORM%20%28%E4%B8%8A%E4%BA%A4-%E5%8C%97%E5%A4%A7%29/) | **NeurIPS 2026 Poster** (`2605.20563`) | 上交 / Cortices AI / Emory / **北大** | 写时状态导向管理（write-time state management）在编辑期实时消解冲突（跨三模型 `Commit0-Lite` 超 `GitWorktree` `+18.7/+13.1/+19.2`、`PaperBench +1.4/+3.4/+10.7`，`dreamyang-liu/STORM`） | 基础收录 |
| [DeLM](./%5BArxiv%202606.10662%5D%20DeLM%20%28Stanford%29/) | arXiv 2606.10662 | **Stanford** | 以异步任务队列 + 全局共享上下文取代阻塞式中心主代理，`TB 4.0`/`DeepSWE`/`SWE-bench` 击败 `AOrchestra`（最高 `+17.5` 分、`2.49×` 加速） | 基础收录 |
| [CoAgent](./%5BArxiv%202606.15376%5D%20CoAgent%20%28%E4%B8%8A%E4%BA%A4%29/) | arXiv 2606.15376 | 上海交通大学 (IPADS) | MTPO 单调轨迹预序咨询式并发控制 + Saga 逆操作工具库，10 竞争负载达 `1.4×` 加速 | 基础收录 |
| [ICL-Handover](./%5BArxiv%202608.14528%5D%20ICL-Handover%20%28%E4%B8%9C%E4%BA%AC%E5%A4%A7%E5%AD%A6-RIKEN%29/) | arXiv 2608.14528 | Mizuho-DL / 东京大学 / RIKEN | 跨会话 ICL 交接预测等价理论与最优三元组记录（精确决策约束 + 充分统计量 + 未覆盖原始观测）与有限比特界 | 基础收录 |
| [ParallACT](./%5BArxiv%202611.00314%5D%20ParallACT%20%28UT%20Austin-NVIDIA%29/) | arXiv 2611.00314 | UT Austin / **NVIDIA** | 无中心共享仓库并发互补/冲突对基准；冲突任务致 `Claude Code (Opus 4.8)` `62% → 16%` 且自由聊天改善极微 | 基础收录 |
| [Compose](./%5BArxiv%202612.06202%5D%20Compose%20%28Microsoft%29/) | arXiv 2612.06202 | **Microsoft CoreAI** | 全局迁移契约 + 分布式构建回归证据收集 + 跨 350 座微软仓库的大规模迁移模式聚类协同 | 基础收录 |

## 3. 中断恢复、接手路由与约束传递（8 篇）

| 论文 | 发表 / ID | 机构 | 核心机制与关键发现 | 状态 |
|---|---|---|---|---|
| [Handoff-Debt](./%5BEMNLP%202026%5D%20Handoff-Debt%20%28UT%20Knoxville%29/) | EMNLP 2026 | UT Knoxville | 固定中断时刻的工作区，对比四种交接方式以及重复探索的代价 | 基础收录 |
| [SWE-Router](./%5BArxiv%202607.00053%5D%20SWE-Router%20%28UCL-UNIST%29/) | arXiv 2607.00053 | UCL-UNIST | 观察早期轨迹后再决定继续还是换用另一模型重开 | 基础收录 |
| [The-Handoff-Tax](./%5BArxiv%202608.24358%5D%20The-Handoff-Tax%20%28AWS%29/) | arXiv 2608.24358 | AWS | 比较升级和降档时，保留、压缩或舍弃推理历史的不同后果 | 基础收录 |
| [Routed-Graph-Handoff](./%5BFindings%20of%20EMNLP%202026%5D%20Routed-Graph-Handoff%20%28Amazon%29/) | Findings of EMNLP 2026 | Amazon | 按派发选择自然语言或类型化依赖图 | 基础收录 |
| [Attention-Tax-Handoff-Tax](./%5BArxiv%202610.06069%5D%20Attention-Tax-Handoff-Tax%20%28University%20of%20Amsterdam-Northeastern%20University%29/) | arXiv 2610.06069 | University of Amsterdam-Northeastern University | 用简化模型比较长上下文负担和交接损失 | 基础收录 |
| [AgentBaton](./%5BArxiv%202610.35959%5D%20AgentBaton%20%28HKUST-UIUC%29/) | arXiv 2610.35959 | HKUST-UIUC | 学习何时把任务从较强模型交给较便宜的模型 | 基础收录 |
| [Signed-but-Not-Safe](./%5BArxiv%202611.07483%5D%20Signed-but-Not-Safe%20%28UMass%20Amherst-Duke-UIUC%29/) | arXiv 2611.07483 | UMass Amherst-Duke-UIUC | 将用户要求转换成可核对的清单，再验证合并结果 | 基础收录 |
| [C2-FAIC](./%5BREALM%202026%20Workshop%5D%20C2-FAIC%20%28%E5%9B%9B%E5%B7%9D%E5%A4%A7%E5%AD%A6%29/) | REALM 2026 Workshop | 四川大学 | 用上下文之外的契约账本核查多智能体交接 | 基础收录 |

## 周边子方向互链

- **受控评测、失效归因与多轮连续基准**：[Rethink-MAS](../Evaluation-Benchmark/%5BEMNLP%202026%5D%20Rethink-MAS%20%28Rice%29%20%E2%9C%85/)（EMNLP 2026，`2609.05933`：全节点真账单 + 结构匹配随机对照 + 图坍塌率）· [Harbor-Index](../Evaluation-Benchmark/%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)（NeurIPS 2026，`2609.04298`：82 题清洗容器元基准）· [MAST](../Evaluation-Benchmark/%5BNeurIPS%202025%20Spotlight%5D%20MAST%20%28Berkeley%29/)（NeurIPS 2025 Spotlight，`2503.13657`：14 类 MAS 失效模式）· [ChainSWE](../Evaluation-Benchmark/%5BEMNLP%202026%5D%20ChainSWE%20%28NVIDIA-Gatech-Stanford%29/)（EMNLP 2026，`2607.02606`：不重置仓库连续修复暴跌 70%）· [SWE-TaskFlow](../Evaluation-Benchmark/%5BArxiv%202610.09633%5D%20SWE-TaskFlow%20%28JetBrains%29/)（`2610.09633`）· [MemoryDojo](../Evaluation-Benchmark/%5BArxiv%202611.09721%5D%20MemoryDojo%20%28RPI-Microsoft%29/)（`2611.09721`）
- **运行时底座、边界安全与隔离执行**：[OpenHands-SDK](../Harness-RSI/%5BMLSys%202026%5D%20OpenHands-SDK%20%28OpenHands-CMU%29/)（MLSys 2026，`2511.03690`）· [Isolation-First-Class](../Harness-RSI/%5BEMNLP%202026%20Findings%5D%20Isolation-First-Class%20%28%E6%B8%AF%E7%A7%91%E5%A4%A7-NYU%29/)（Findings of EMNLP 2026，`2607.12406`）· [Subagents vs Agent Skills](../Skills/%5BNeurIPS%202026%5D%20Subagents-vs-Agent-Skills%20%28Microsoft-Cornell%29%20%E2%9C%85/)（NeurIPS 2026，`2609.09233`）
- **记忆协同与防污染**：[State-Contamination](../Memory/%5BArxiv%202605.16746%5D%20State-Contamination%20%28UIUC%29/)（`2605.16746`，Memory Laundering）· [MIMPA](../Memory/%5BArxiv%202611.31307%5D%20MIMPA%20%28KoreaU%29/)（`2611.31307`，内部人记忆投毒）· [G-Memory](../Memory/%5BNeurIPS%202025%20Spotlight%5D%20G-Memory%20%28NUS-%E5%90%8C%E6%B5%8E-NTU%29%20%E2%9C%85/)（`2506.07398`）
- **Harness / 自演化近邻**：[MASH](../Harness-RSI/%5BArxiv%202611.38998%5D%20MASH%20%28NUS-%E4%B8%AD%E7%A7%91%E5%A4%A7-CMU%29/)（`2611.38998`）· [MASS](../Harness-RSI/%5BArxiv%202610.12176%5D%20MASS%20%28Berkeley-Sakana%20AI%29%20%E2%AD%90/)（`2610.12176`）· [Harmony Harness](../Harness-RSI/%5BArxiv%202610.15150%5D%20Harmony-Harness%20%28Google%20Cloud-DeepMind%29%20%E2%AD%90/)（`2610.15150`）
