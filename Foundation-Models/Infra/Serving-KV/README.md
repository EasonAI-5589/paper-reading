# Serving & KV-Cache（推理引擎、PD 分离、前缀复用与 Agent 自适应服务）

> 本目录归属 [Foundation-Models / Infra](../README.md)，集中收录 LLM 推理前端原语、Radix/分层 KV 缓存管理、Prefill-Decode（PD）与 Attention-FFN（AF）分离调度、多轮 Agent 上下文自适应服务与投机解码线上调度（共 **9 篇**，含 **1 篇精读 `✅`**）。

## 收录论文（9 篇）

| 标题 | 发布 / 会议 | 机构 | 核心机制与实测收益 | 状态 |
|---|---|---|---|---|
| [Evolving Infra](./%5BArxiv%202611.12304%5D%20Evolving-Infra%20%28GIT-UIUC-Berkeley-MIT%29%20%E2%9C%85/) | arXiv 2611.12304 (2026-11) | GaTech / UIUC / **UC Berkeley** / **NVIDIA** / **OpenAI** / **MIT** | **Agent 自适应动态 PD 服务**（已开源）：对称无重启 **6.2 s** 切相 + 在线 NNLS 迭代模型 + 排队异步预取 + 分支引用计数淘汰；36–256×GB300 较 Dynamo 吞吐 **2.73×**、CC P95 TTFT 降 **13.92×**、KV 复用丢损减 **81%–95%** | **已通读（含红框图解）`✅`** |
| [TideCache](./%5BArxiv%202611.26619%5D%20TideCache%20%28MIT-ETH-UCSD%29/) | arXiv 2611.26619 (2026-11) | **MIT** / ETH / UCSD | **混合注意力透明缓存与按层流式预取**（基于 SGLang）：虚拟地址冻结物理重分 + 借线性/SWA 层计算窗走 NVLink-C2C 异步预取全局 KV；Agent 轮次最高 **2.04×**、P50 TTFT 快 **1.40×–3.05×** | 基础收录 |
| [Agent-Harness-SysOpt (Agency)](./%5BArxiv%202611.12122%5D%20Agent-Harness-SysOpt%20%28Berkeley%29/) | arXiv 2611.12122 (2026-11) | **UC Berkeley** / Northwestern / UIUC | **Agent Harness 成本剖析与中间层**：揭示重读上下文占总账单 **73%** 且 Agent 仅用 **27%** 工具输出；透明插桩 `Agency` 不掉点砍掉高达 **35%** 费用 | 基础收录 |
| [DSpark](./%5BArxiv%202607.05147%5D%20DSpark%20%28DeepSeek-%E5%8C%97%E5%A4%A7%29/) | arXiv 2607.05147 (2026-07) | **DeepSeek** / **PKU** | **半自回归草稿 + 置信度调度校验**：依前缀存活概率与吞吐曲线动态裁定验证长度；`DeepSeek-V4` 线上高并发较 `MTP-1` 提速 **60%–85%** | 基础收录 |
| [Prefill-as-a-Service](./%5BArxiv%202604.15039%5D%20Prefill-as-a-Service%20%28Kimi-%E6%B8%85%E5%8D%8E%29/) | arXiv 2604.15039 (2026-04) | **Moonshot AI (Kimi)** / **Tsinghua** | **跨数据中心 PrfaaS-PD 解耦**：利用混合/稀疏模型 KV 密度骤降将 Prefill 外包至 100Gbps 以太网异构集群；总吞吐 **+54%**、P90 TTFT **-64%** | 基础收录 |
| [DualPath](./%5BArxiv%202602.21548%5D%20DualPath%20%28DeepSeek-%E5%8C%97%E5%A4%A7-%E6%B8%85%E5%8D%8E%29/) | arXiv 2602.21548 (2026-02) | **PKU** / **Tsinghua** / **DeepSeek** | **双路径 KV-Cache 加载突破存储 NIC 瓶颈**：借闲置 Decode 存储网卡读 3FS 再 RDMA 直写 Prefill；1,152 卡验证离线吞吐 **1.87×**、在线 Agent **1.96×** | 基础收录 |
| [MegaScale-Infer](./%5BSIGCOMM%202025%5D%20MegaScale-Infer%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29/) | SIGCOMM 2025 (`2504.02263`) | **ByteDance Seed** / **PKU** | **MoE 细粒度 Attention–FFN 分离服务**：Attention 与稀疏专家异构部署 + 乒乓 PP + 自研 M2N 通信库；单卡吞吐最高 **1.90×** | 基础收录 |
| [Mooncake](./%5BFAST%202025%5D%20Mooncake%20%28Kimi-%E6%B8%85%E5%8D%8E%29/) | FAST 2025 Best Paper (`2407.00079`) | **Moonshot AI (Kimi)** / **Tsinghua** | **KVCache 为中心 PD 分离奠基架构**（已开源）：跨节点 CPU/DRAM/SSD KV 池 + 预测式早拒；SLO 仿真有效吞吐 **+525%**、Kimi 线上 **+75%** | 基础收录 |
| [SGLang](./%5BNeurIPS%202024%5D%20SGLang%20%28Berkeley-Stanford%29/) | NeurIPS 2024 (`2312.07104`) | **Stanford** / **UC Berkeley** / SJTU / TAMU | **RadixAttention 前缀树复用与结构化解码**（已开源）：基数树自动化 KV 共享 + Compressed FSM 跳跃解码；最高 **6.4×** 吞吐提升 | 基础收录 |

## 演化脉络

- **前缀树与静态 PD 分离 → 存储旁路与混合状态 → 语义感知 Agent 服务**：从 `SGLang`、`Mooncake` 与 `MegaScale-Infer` 解决单轮前缀共享、KVCache 分离与 MoE 异构瓶颈，发展到 `DualPath`（破解多轮 ≥95% 命中存储带宽墙）、`Prefill-as-a-Service` 与 `TideCache`（顺应混合线性注意力模型特征），直至 `Evolving Infra` 与 `Agency` 直接围绕多分支、Sub-agent 挂起与 Compaction 上下文生命周期重构整机数据面与控制面。
- **关联主线**：与 [Training-RL-Infra](../Training-RL-Infra/README.md) 中的 RL 采样端 PD 动态切换（`Prorsa`）以及 [Agent/Harness](../../../Agent/Harness-RSI/) 上下文管理直接衔接。
