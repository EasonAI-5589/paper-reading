# Evolving Infra: Agent-Adaptive LLM Serving at Scale

- **论文地址**: https://arxiv.org/abs/2611.12304
- **代码主页**: [GitHub (`mit-han-lab/EvolvingInfra`)](https://github.com/mit-han-lab/EvolvingInfra)
- **发布日期 / 机构**: 2026-11（Georgia Tech / UIUC / UC Berkeley / NVIDIA / OpenAI / MIT，Hao Kang*、Weili Xu*、Ziyang Li*、Zheng Du*、Hanchen Li、Tian Xia、Song Bian、Tushar Krishna、Huizi Mao、Ion Stoica、Song Han）
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Serving-KV](../README.md) 方向的**面向多轮 Agent 上下文生命周期动态自适应的 PD 分离服务引擎**：直接补足了静态/粗信号 PD 调度器（NVIDIA Dynamo / Arrow / SGLang Model Gateway）以及「只增不减」假设（ThunderAgent / Continuum）在复杂分支、Compaction 压缩与混杂 Agent 负载漂移下的短板，并扩展了同目录 [SGLang](../%5BNeurIPS%202024%5D%20SGLang%20%28Berkeley-Stanford%29/) 的调度与 HiCache 内存层次。

> [!NOTE]
> 本文已完成全文逐节批读与图件裁剪（Pre-experiment 原文图表 + §6/附录 D 评测图 + 图 1 / 图 6 红框导读）。

## 一句话总结（TL;DR）

**Evolving Infra** 打破了现有 PD 分离系统「计算角色与本地 KV 缓存索引强耦合」以及「规划/路由/淘汰依赖队列深度与最近访问等粗糙信号」的两大瓶颈：通过构建同时能服务 Prefill 与 Decode 的**对称引擎（Symmetric Engine）**与**跨节点共享主机内存 KV 池**，将节点阶段切换延迟从 NVIDIA Dynamo 的平均 **754 秒**（重启重加载模型）压缩到 **6.2 秒（超 100× 加速）** 且不丢节点已有 KV；在此数据面上叠加**在线无离线 Profile 迭代时间模型（Online Iteration-Time Models）**指导统计显著（$>2\sigma/\sqrt{m}$）的 PD 配比重规划、**排队期异步预取（Async Fetch）下的最短预测 TTFT 路由**，以及追踪 **Branch ID / Compaction Version / 跨节点搬运**的**集群级分支引用计数目录（`Rb,n = 0` 优先淘汰）**。在 36–256 张 GB300（ serving GLM-5.2 与 Kimi K2.6 跨越 PutnamBench / Claude Code / OSWorld 2.0）上相比 NVIDIA Dynamo 实现最高 **2.73×** 吞吐、降低 **81%–95%** 可复用 KV 丢失、减少平均端到端延迟 **1.15–4.12×** 与 P95 TTFT 最高 **13.92×**（接近图 1 标注 14×）。

---

## 核心全景与架构红框导读（§1 & §4 · Figure 1）

![Figure 1 系统总览红框导读](images/annotated/fig1-overview-boxes.png)

*Figure 1（原文 p.1，标注副本）：左半展示 Evolving Infra 的计算与 KV 解耦核心架构，右半展示 90 并发 Claude Code 负载下的代表性端到端加速比。关键信息：红框 [1]–[4] 将 Agent 上下文信号入口、对称节点实时切相、跨主机引用计数共享池及最终 P95 TTFT 14×/E2E 4.1× 收益串成闭环。*

- **`[1]` 携带分支与上下文信号的统一路由器（Agent-Aware Router, §4.3 & §5.3）**：接收 Harness 标注分支 ID（`branch ID`）与隐含版本轨迹的请求，不再死守缓存局部性造成热点堆排队，而是查询全网 KV 目录并在「排队预计耗时 + 未被排队掩盖的异步搬运暴露耗时」最小原则下分发至最短预测 TTFT 的 Prefill 节点（并在预填真正启动瞬间再迟绑定 Decode 节点，防止预填排队占死 Decode 显存，详见 Appendix D.1）。
- **`[2]` 对称无重启实时切相算力池（Symmetric Engine & Compute Adaptation, §4.1 & §5.2）**：每个节点以统一调度循环兼备 P/D 能力并复用 Mooncake RDMA 协议互相搬运 KV；当在线 Planner 依据滑窗请求平均工作量统计显著（`mean gain > 2 SE`）判定需要扩充 P 或 D 时，只迁移待排队列并等运行中 batch 排空后原位切换（均值 **6.2 s**，CC 90 并发下低至 **0.7 s**），并借助融合重量视图平滑支持跨节点 TP/ADP 及 Wide-EP 异构并行切相（Appendix D.4）。
- **`[3]` 去重共享主机内存池与分支引用计数回收（Shared L2 Pool & Ref-Count Eviction, §4.2 & §5.3）**：各节点通过 NVLink-C2C（Grace Blackwell 上单卡约 1 TB 主机内存）汇成全局可读 KV 池并对 TP Rank 共享唯一 MLA 潜向量副本（容量翻 **4×**）；每个 KV 块记录活跃引用计数 $R_{b,n}$。被 Compaction 替换的旧版本块、已结束 sub-agent 块以及同阶段迁移后源节点冗余拷贝计数实时清零并优先于等待工具的阻塞分支被驱逐。
- **`[4]` 实测碾压级收益（Claude Code 90 Agents on 36×GB300）**：平均端到端延迟相对 Dynamo 降低 **4.1×**（32.2 s → 7.87 s），P95 TTFT 降低 **14×**（精确 13.92×，142 s → 10.2 s）。

---

## 一、论文结构与逐节核心脉络（§1 – §7 & Appendix A–E）

### §1–§3 动机拆解：为什么 Agentic Workload 专治既有 PD 分离架构的三大痛点？

![Figure 2 Agent 工作负载的三大异构特征](images/fig2-agent-workloads.png)

*Figure 2（原文 p.2）：PutnamBench（数学推理）、Claude Code（多轮交互编程）与 OSWorld 2.0（GUI 多模态操作）三种典型 Agent 的工作负载特征、时变漂移及上下文复用非线性规律。关键信息：(a) 三者最佳静态配比跨度极宽——偏解码 Putnam 为 `2P7D`，均衡 CC 为 `4P5D`，高截屏输入重预填 OSWorld 为 `6P3D`；(b) 从 Putnam 渐变为 Mixed 再到 OSWorld 时，单找最佳全局静态 `5P4D` 在两头分别亏损 **24%** 与 **23%** 吞吐；(c) CC 中等待 Sub-agent 长达 **359 s** 后下步仍有 **97.9%** KV 复用，而短短 **12 s** 触发 Compaction 后却仅剩 **14.3%** 复用——**访问近期性（LRU）完全无法预测 KV 复用价值！***

![Figure 3 既有系统三大瓶颈量化剖面](images/fig3-motivation-gaps.png)

*Figure 3（原文 p.5）：36×GB300 集群运行 GLM-5.2 回放 CC 90 并发下已有线上系统（Dynamo v1.5.1 / Arrow / SGLang Gateway）的问题实测剖面。关键信息：(a) Dynamo 重启式切相平均黑盒离线 **681 s**，Arrow 原位切相丢弃节点 KV 在 34 次高频抖动中错失 **55.5%** 可复用 hits（Evolving Infra 仅丢 **0.3%**）；(b) Dynamo 误读长上下文滞留解码内存飘向 `2P7D`、Arrow 误把已缓存前缀算进预填耗时加子代理突发抖动飘向 `8P1D`，吞吐仅为 Evolving Infra（5.4 req/s）的一半不到；(c) 死磕缓存局部性导致热点节点 P95 TTFT 达 27–34 s，不顾搬运硬分散导致重算或阻塞在 Prefill 启动加载上甚至恶化至 65–95 s。*

### §4 基础设施层解耦：对称引擎、直读 L2 共享池与全局分支计数目录

1. **Symmetric Engine（§4.1 & Appendix D.4）**：打通统一调度循环支持双向动态 P/D 与全节点 RDMA 通信，且支持 Pre-allocate **TP8/ADP8 权重并集**（FP8 仅增 ~10 GB 即 ~6% B200 显存）及**双倍专家拷贝**（约占 3%–7% 显存），解决跨节点异构并行切换重传权重问题（Appendix D.4 表 D.3 中切换耗时由 Dynamo 的 913 s 缩减至 **27 s**）。
2. **Direct L2 Peer Fetch & 排队期全预取（§4.2 & Appendix A.2 / A.5 / D.6）**：拒绝 Mooncake Store 需经 L3 中转造成「源 L2 → L3 → 目的 L2」三重副本占用以及层内同步阻塞广播拖累 prefill（表 D.5 揭示上游 SGLang 93% prefill iteration 需等待加载且耗时高达 GPU 时间的 8%），改为一旦请求进队列，节点立刻经 ~52 GB/s RDMA 直接从邻居 L2 拉回整块并提前搬入显存与组内 NVLink 广播——利用 **0.7–2.2 s** 的排队间隔完全盖过 **7 ms（<16K tokens 占 92%）~129 ms（64–128K）** 的传输（Figure D.3）。同时 Decode 节点对共享池「只写不从 L2 回读」（因回读会阻塞全批，实测导致 decode GPU 58.7% 空等平均 82 ms ≈ 19 倍 TPOT）。

![Figure 4 全局 KV 目录的分支引用计数演化机制](images/fig4-kv-directory.png)

*Figure 4（原文 p.8）：Router 内核维护的全局前缀树在 4 类典型上下文管理与缓存搬运事件下的分支计数 $R_{b,n}$ 与版本刷新规则（对应 Appendix Algorithm E.1–E.2）。关键信息：(a) 同一分支追加新 token 仅增量加新块计数，前缀共享块保持计数不重加；(b) **Compaction 触发分支版本 $v_\beta$ 递增**时立即对被截掉的旧历史历史块 `-1` 使其 $R_{P1}=0$（虚线块立即进入最高优先淘汰队列）；(c) 同相迁移（P2P/D2D）后源节点随即释放对应分支计数清掉多余副本；(d) 跨相接力（P2D/D2P）同时保住 Prefill 与 Decode 节点双方计数且每次仅搬运增量新 KV。*

![Table 1 请求负载与集群符号表](images/table1-notation.png)

*Table 1（原文 p.8）：核心建模符号定义。关键信息：显式将单条请求工作量刻画为四元组 $w = (t_{\text{uc}}, t_c, t_{\text{out}}, t_{\text{acc}})$，彻底把「真实待算的未命中 Token $t_{\text{uc}}$」与「仅产生 Attention 扫读 $A = t_{\text{uc}} t_c + t_{\text{uc}}(t_{\text{uc}}+1)/2$ 和轻微 H2D 还原开销的已命中前缀 $t_c$」分拆开。*

### §5 在线自适应计算—缓存联合算法（Models, Planner & KV Eviction/Routing）

![Figure 5 在线拟合迭代时间模型精度验证](images/fig5-iteration-models.png)

*Figure 5（原文 p.9）：GLM-5.2 在 4×GB300 上在线非负最小二乘（NNLS）拟合的 Prefill/Decode Roofline 迭代耗时模型对比真实硬件测量。关键信息：仅在 Warmup 期共用极少量点拟合即获得全未见区间内 **4.2%–6.3%** 的预测误差；并严谨推导 MoE 路由活跃专家期望占比 $\phi(B) = 1 - (1 - k/E)^{t_{\text{fwd}} B}$ 与超紧凑 MLA+稀疏索引下 KV 上下文长度对 decode 耗时仅占 2–7%（1M context 在 GB300 仅增 ~1 ms，详见 Appendix B.1–B.4 及 H200 DeepSeek-V4-Flash 1.9–3.6% 交叉验证）。*

1. **抗突发窗口统计检验 Planner（§5.2 & Algorithm E.3）**：以 $T_{\text{win}}=600\text{ s}$（分 $m=10$ 个 60s 切片）测量每片请求平均工作量 $\bar{w}_i$ 与解码并行深度 $\bar{q}_i$，计算双相瓶颈吞吐 $\Theta(P, D; \bar{w}, \bar{q}) = \min(\sum_P \mu_P, \sum_D \mu_D)$。仅当净增益超出 **两倍标准误**（$\bar{g} > 2\sigma_g/\sqrt{m}$ 且过 120 s 冷却期）才执行切相，屏蔽短促子代理爆发噪声同时免去 256 卡上重跑一遍二进制搜索动辄 **10,752 GPU-hours**（全搜 56,448 GPU-hours）的离线 Profile 成本。
2. **语义感知驱逐与无热点排队路由（§5.3 & Algorithm E.2–E.3）**：
   - 主机 L2 驱逐排序键：按字典序最小 $\arg\min (1[R_{b,n} > 0],\ T_b)$——**严格先淘汰无活跃分支引用的「死历史/源节点迁移拷贝/已完结子代理上下文」，其次才动正等待外部工具返回的活跃分支缓存**。
   - 预填选点估计：综合运行余量 $\hat{W}_n$、本体执行时间、未被排队时间完全遮住的超额拉取时延 $\max(0, \tau(x_n) - \hat{W}_n)$（$\tau(x)=0.45\text{ s}+1\mu\text{s}\cdot x$）与跨节点产生冗余拷贝惩罚 $\kappa x_n$，全局最优拉平所有 Prefill 节点排队（Table C.2 显示 CC 最忙/平均排队比由 Dynamo 的 2.29–2.61× 降至 **1.75–1.85×**，队列等待暴降 2.6–7.6×）。

---

## 二、§6 & Appendix D 全面评测分析（GB300 / H200 / B200 / 3,072 卡仿真）

### §6.2 稳态三类 Agent 基准对比（Figure 6 红框导读 & Table C.1–C.3）

![Figure 6 稳态三种 Agent 评测红框导读](images/annotated/fig6-stationary-boxes.png)

*Figure 6（原文 p.11，标注副本）：36 张 GB300 上（9 节点×4 卡 TP4，初始统一 6P3D，30min warmup + 1h 稳态采样）横跨三大真实 Agent 基准的 Lost KV Reuse、Mean E2E Latency 与 P95 TTFT。关键信息：红框 [1]–[3] 清楚区分了解码型、上下文折腾型与重预填视觉型三类 Agent 负载下的分化优势。*

- **`[1]` Putnam（GLM-5.2，Decode 密集型，224–288 并发）**：KV 复用丢失削减高达 **-93%**（0.17%–0.48% vs 2.47%–2.63%），平均 E2E 延迟压低 **1.15–1.23×**（15.5–18.6 s vs 19.1–21.7 s），吞吐升至 **8.81–10.15 req/s**（vs 7.72–9.12）。注意在 224/288 并发时为换取更高集群吞吐而仅配 1–2 个 P 节点（1P8D/2P7D），故意小幅让渡了单点 P95 TTFT（6.24/18.7 s vs 1.13/9.46 s）从而赢得整体 E2E 与吞吐最佳。
- **`[2]` Claude Code（GLM-5.2，Fork/Sub-agent/Compaction 极其高频，90–126 并发）**：核心统治场景！Lost KV Reuse 暴降 **-87% ~ -94%**（0.32%–1.01% vs 4.89%–7.78%；Dynamo 丢失中有 **34–46%** 源于 LRU 错删等待中分支），平均 E2E 加速 **3.80–4.12×**（7.87–13.2 s vs 32.2–54.4 s），P95 TTFT 加速 **10.65–13.92×**（10.2–21.4 s vs 117–228 s），吞吐提升至 **2.18–2.73×**（5.40–5.85 req/s vs 2.14–2.48）。
- **`[3]` OSWorld 2.0（Kimi K2.6，截屏视觉重 Prefill 型，128–160 并发）**：通过将 P/D 迅速拉向 `8P1D` 并避免队列占死 Decode 内存，Lost KV Reuse 暴降 **-95%**（0.17%–0.21% vs 1.85%–4.00%），平均 E2E 提速 **2.34–2.69×**（24.5–31.4 s vs 57.4–84.4 s），P95 TTFT 提速 **3.25–4.59×**（35.5–42.6 s vs 127–192 s）。

### §6.3–§6.4 时变漂移切换、消融研究与千卡扩展性

![Figure 7 时变负载轨迹与端到端收益](images/fig7-shifting-eval.png)

*Figure 7（原文 p.12）：三小时连续混合负载漂移（Hour 1: 288 Putnam → Hour 2: 144 Putnam + 72 OSWorld → Hour 3: 144 OSWorld）。关键信息：Evolving Infra 动态从 `3P6D → 4P5D → 5P4D → 6P3D → 8P1D` 贴着全局窗口最优点切相（Dynamo 则多次在重拉期间掉线 8 卡并偏向 `2P7D`）；整轮 Mean E2E **38.7 s**（较 Dynamo 83.1 s 快 **2.15×**、较事后oracle最优静态 `5P4D` 51.5 s 快 **1.33×**），P95 TTFT **36.3 s**（快 **3.58× / 1.88×**），总吞吐 **4.16 req/s**（快 **2.14× / 1.28×**，Table C.4）。*

![Figure 8 初值不敏感、消融与一分钟收敛曲线](images/fig8-ablation-converge.png)

*Figure 8（原文 p.13）：CC 126 并发消融实验。关键信息：(a) 无论初始从 `3P6D` 还是 `6P3D` 起跑，均收敛至 `4P5D`，E2E 极差 <= **1.8%**；(b) 即使冻结在静态最优 `4P5D`，单靠解耦池 + 异步预取 + 引用计数回收与排队感知路由已达 **6.27 req/s**（超最佳静态 SGLang 基线 **1.37×**），开启在线 Planner 仅付出 **0.3%** 微小自适应税（6.25 vs 6.27 req/s），相比之下暂停 Agent 方案 **ThunderAgent** 因 GB300 共享去重 L2 后容量并不触发 thrashing 反而仅得 `4.43 req/s`（**0.95×** 劣于 cache-aware 基线，Table D.4）；(c) 模型参数在 **~1 分钟**内迅速收敛到低误差区。*

![Figure D.1 256卡GB300实机扩展](images/figd1-scaling-256gpu.png)

*Figure D.1（原文 p.31）：从 36 卡扩展到 256 张 GB300（2,560 并发 Claude Code Agents）实机压力测试。关键信息：静态 PD 的 P95 TTFT 从 142 s 恶性恶化近 3 倍至 **418–427 s**（全网节点越多，缓存亲和路由器把流量全堵死在极少数热门前缀节点上的倾斜越严重），而 Evolving Infra 凭借异步拉取全网均衡调度将 256 卡 P95 TTFT 稳稳锁在 **10.2–13.7 s**、均值 E2E 仅增长 **16%**（7.86→9.13 s）。*

![Figure D.2 3072卡分层分区仿真调度](images/figd2-hierarchical-3072.png)

*Figure D.2（原文 p.31）：Frontier 模拟器构建的 3,072 卡（8 个 384-GPU 分区）多用户绑定环境仿真。关键信息：全集群总体看似平静（整体 P/D 仅波动 7%），但有 2 个本地分区因局部任务漂移出现高达 **42.4%** 的 PD 比例位移和最高 **13.9×** 排队飙升；分区分权自主演进 Planner 使系统总体吞吐提升 **1.42×**。*

---

## 三、核心洞察与局限性

1. **打破两大过时直觉**：在 Grace Hopper/Blackwell 一代配高带宽主机内存 + 紧凑 MLA/FP8 KV 后，「L2 主机层不够装只能靠暂停 Agent 防 thrashing」已不再是首因，**真正流失 KV hit 与拉爆长尾 TTFT 的元凶是「按访问近期度 LRU 错删挂起长分支而滞留已 Compaction 死历史/搬运冗余副本」以及「只按前缀命中做局部粘滞路由引起的热点堵塞」**。
2. **「排队窗 = 异步搬运掩盖窗」**：只要将 KV 远端 fetch + GPU 恢复广播前移到入队等待时刻执行，在 0.7–2.2 s 队列窗口里 7–129 ms 的 52 GB/s RDMA 恢复几乎完全免费。
3. **局限与待解边界**：(a) 对齐版本更新需由 Agent Harness 配合显式透传 `branch ID` 及分支结束通知；(b) 目前解码节点采取「不从主机 L2 回读 KV、只靠 P2D 直推新块」的保守策略以保 Decode 连续性，在极端长时延挂起后跨多天冷重启恢复方面需依赖 Prefill 重灌入或更精细调度；(c) 开放到达率压测在极个别切换边界点（Table D.2 中的 0.75/min）若遇切完后紧邻短暂排队波峰，也会有短暂队列抖动。

---

## 对我们的用处

- **多轮工具/子代理集群服务设计**：可直接借鉴 **Branch-ID + Version 对齐的 `Rb,n=0` 优先淘汰规则** 来改造 SGLang HiCache / Mooncake 淘汰算法——即使单靠前端上下文统计不改引擎切相，只凭这一项结合入队异步预取就能带来 37%（1.37×）纯吞吐增益与 P95 TTFT 数量级降幅。
- **Agent Eval 吞吐优化思路**：做大规模多环境并行评估与 Coding/OSWorld 混跑集群时，优先用静态轻量在线 Roofline 模型动态配比 P/D 算力（避免每换任务重跑上万卡时离线 sweep），并用迟绑定 Decode 节省长队列占卡。

## BibTeX

```bibtex
@article{kang2026evolvinginfra,
  title={Evolving Infra: Agent-Adaptive LLM Serving at Scale},
  author={Kang, Hao and Xu, Weili and Li, Ziyang and Du, Zheng and Li, Hanchen and Xia, Tian and Bian, Song and Krishna, Tushar and Mao, Huizi and Stoica, Ion and Han, Song},
  journal={arXiv preprint arXiv:2611.12304},
  year={2026}
}
```
