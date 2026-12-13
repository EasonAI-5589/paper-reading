# Multi-Agent 专题地图（7 篇）

> 收录通用**多智能体协作、任务派发（Dispatch）、动态通信拓扑、异构路由、多轮交互与上下文/跨会话/记忆协同机制**相关研究工作（当前共 **7 篇**基础收录卡片，覆盖开环/闭环编排、多智能体缩放规律、动态拓扑、代码工作流搜索与超网架构）。
>
> 与周边子方向的边界：
> - 围绕单份 `SKILL.md` 过程知识包优化、组合与子代理对比的论文保留在 [Agent/Skills](../Skills/)；
> - 以单代理运行时 Harness 或整仓级递归自改进为主的工作保留在 [Agent/Harness-RSI](../Harness-RSI/)；
> - 专门以 Agent 记忆读写与参数/隐式记忆架构为核心的论文保留在 [Agent/Memory](../Memory/)；
> - 面向宏观经济与社会市场仿真的多智能体系统保留在 [Agent/Economic-World-Model](../Economic-World-Model/)；
> - 纯评测基准与审计（如 `Rethink-MAS`）保留在 [Agent/Evaluation-Benchmark](../Evaluation-Benchmark/) 并在此建立互链。

## 论文列表（按发表 / 收录整理）

| 论文 | 发表 / ID | 机构 | 核心机制与账单要点 | 状态 |
|---|---|---|---|---|
| [MAS-Orchestra](./%5BICML%202026%5D%20MAS-Orchestra%20%28Salesforce-MIT%29/) | **ICML 2026 Poster** (`2601.14652`) | **Salesforce Research** / **MIT** / UW-Madison | `Qwen-7B` 经 GRPO 单步开环生成全局函数调用图（配合人工预设 `Low/High DoM`）+ `MASBench`（`SalesforceAIResearch/MAS-Orchestra`） | 基础收录 |
| [Scaling-Agent-Systems](./%5BNature%20Machine%20Intelligence%202026%5D%20Scaling-Agent-Systems%20%28Google-MIT%29/) | ***Nature Machine Intelligence* 2026** (`2512.08296`) | **Google Research** / **DeepMind** / **MIT** | *Capable language models can outgrow the benefits of collaboration*：6 基准 × 260 配置实证单代理 `>~45%` 饱和、协调税 `58%–515%`、`BrowseComp-Plus` 朴素中心异构反输强同构 `-12.6 pp`（`ybkim95/agent-scaling`） | 基础收录 |
| [Puppeteer](./%5BNeurIPS%202025%5D%20Puppeteer%20%28%E6%B8%85%E5%8D%8E-%E4%B8%8A%E4%BA%A4%29/) | **NeurIPS 2025 Poster** (`2505.19591`) | 清华 / 上交 / 北邮 / 西门子 / Tencent Robotics X | REINFORCE 逐轮序列激活单个 `(m,r,t)` Agent 并学习 `Terminator` 早停；仅画训练期 Token 曲线、缺精确测试集账单与 P90 延迟（`OpenBMB/ChatDev` `puppeteer` 分支） | 基础收录 |
| [MaAS](./%5BICML%202025%20Oral%5D%20MaAS%20%28NUS-%E5%90%8C%E6%B5%8E-NTU%29/) | **ICML 2025 Oral** (`2502.04180`) | **NUS** / 同济 / **NTU** / 上海 AI Lab / 中科大 | $L=4$ 概率超网按单题采样算子 DAG + `Early-Exit`；7 篇中唯一主表完整拆分训练/推理 Prompt/Completion Token、USD 与总时间（`bingreeky/MaAS`） | 基础收录 |
| [AFlow](./%5BICLR%202025%20Oral%5D%20AFlow%20%28DeepWisdom-%E6%B8%AF%E7%A7%91%E5%B9%BF%29/) | **ICLR 2025 Oral** (`2410.10762`) | DeepWisdom / 港科广 / 人大 / 南大 / 复旦等 | 代码化工作流 MCTS 离线搜索（任务级静态图；主帕累托表未计 20 轮搜索开销，`FoundationAgents/AFlow`） | 基础收录 |
| [DyTopo](./%5BArxiv%202602.06039%5D%20DyTopo%20%28%E5%8C%97%E5%A4%A7-Gatech-%E4%B8%9C%E5%8D%97-%E6%B8%85%E5%8D%8E%29/) | arXiv 2602.06039 | 北大 / Georgia Tech / 东南 / 清华 | 零训练按轮生成 `Query/Key` 短描述做余弦匹配稀疏路由（16 格均胜；作者官方代码暂未公开） | 基础收录 |
| [AgentConductor](./%5BICML%202026%5D%20AgentConductor%20%28%E4%B8%8A%E4%BA%A4-%E7%BE%8E%E5%9B%A2%29/) | **ICML 2026 Poster** (`2602.17100`) | 上海交通大学 / 美团 | SFT + GRPO 生成难度校准 YAML 分层 DAG 并结合沙盒报错演化（硬截断 $K=2$ 轮；作者官方代码暂未公开） | 基础收录 |

## 周边子方向互链

- **受控评测与防坑基线**：[Rethink-MAS](../Evaluation-Benchmark/%5BEMNLP%202026%5D%20Rethink-MAS%20%28Rice%29%20%E2%9C%85/)（EMNLP 2026，`2609.05933`：全节点真账单 + 结构匹配随机对照 + 图坍塌率）· [Harbor-Index](../Evaluation-Benchmark/%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)（NeurIPS 2026，`2609.04298`：82 题清洗容器元基准）
- **隔离执行与分层混合路由**：[Subagents vs Agent Skills](../Skills/%5BNeurIPS%202026%5D%20Subagents-vs-Agent-Skills%20%28Microsoft-Cornell%29%20%E2%9C%85/)（NeurIPS 2026，`2609.09233`）
- **Harness / 自演化近邻**：[MASH](../Harness-RSI/%5BArxiv%202611.38998%5D%20MASH%20%28NUS-%E4%B8%AD%E7%A7%91%E5%A4%A7-CMU%29/)（`2611.38998`，Node × Edge × Graph 共享信息缺口）· [MASS](../Harness-RSI/%5BArxiv%202610.12176%5D%20MASS%20%28Berkeley-Sakana%20AI%29%20%E2%AD%90/)（`2610.12176`）· [Harmony Harness](../Harness-RSI/%5BArxiv%202610.15150%5D%20Harmony-Harness%20%28Google%20Cloud-DeepMind%29%20%E2%AD%90/)（`2610.15150`）
