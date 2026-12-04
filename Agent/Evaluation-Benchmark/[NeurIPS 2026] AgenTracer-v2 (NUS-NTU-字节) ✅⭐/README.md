# AgenTracer-v2: Agentic Failure Tracer for LLM Agentic Systems

| 元信息 | |
|---|---|
| **标题** | AgenTracer-v2: Agentic Failure Tracer for LLM Agentic Systems |
| **作者** | Guibin Zhang¹\*, Haoyu Lu²\*, Junhao Wang³†（非通讯）, He Zhu⁴, Kun Wang⁵, Wangchunshu Zhou⁶†, Shuicheng Yan¹† |
| **机构** | ¹NUS · ²NJU · ³CUHK · ⁴OPPO · ⁵NTU · ⁶ByteDance Inc. |
| **发表** | NeurIPS 2026 Poster（[OpenReview `HyejvL5c6c`](https://openreview.net/forum?id=HyejvL5c6c) · [NeurIPS Virtual `poster/153890`](https://neurips.cc/virtual/2026/poster/153890)，Camera-Ready PDF 全文 38 页） |
| **代码** | 论文首页链接指向 [GitHub: bingreeky/AgenTracer](https://github.com/bingreeky/AgenTracer/)（注：截至 2026-12-03 该仓库仅含 v1 数据管线代码，v2 源码、8K 数据与 4B 权重尚未上传） |
| **前作** | [AgenTracer (ICLR 2026, arXiv:2509.03312)](../%5BICLR%202026%5D%20AgenTracer%20%28NUS-%E6%B8%AF%E4%B8%AD%E6%96%87-NTU%29/) |
| **类型** | 方法与数据引擎论文（主动多跳工具诊断归因智能体 + 确定性虚拟状态回滚数据飞轮） |
| **Zotero** | 待补录（2026-12-03 阅读时本地 Zotero 未启动，`Connection refused`；见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整通读 + 全核心图表视觉核验（2026-12-03 通读 NeurIPS 2026 Camera-Ready 全文 38 页，覆盖主文 Sec 1–5、Appendix A 状态分解与确定性虚拟回滚、Appendix B 17 类错因先验、Appendix C 8,396 轨统计、Appendix D RLOO 超参 / MARTI RL 接入 / 基准重叠与 Held-Out / 同工具 16 步对照、Appendix E–K 案例、算法伪代码、对比表与扩展相关工作）。

---

## 一句话总结

针对既有失败归因方法只能作为“被动阅读者（passive readers）”一次性吞入整条长轨迹、在超长及动态演化轨迹上快速退化（如 `GPT-5.2` 在 `>300K tokens` 仅剩 **2.3%**）的瓶颈，**AgenTracer-v2** 将失败归因重构为「**分段增量全局摘要（chunk size $d=3$）→ `InspectStep` 定向向内钻取 → `OnlineSearch`/`CodingTest` 主动向外求证**」的多跳工具调用智能体，并构建支持跨框架**确定性虚拟状态级回滚**的数据飞轮 **Tracer-Flywheel**（覆盖 5 套脚手架 × 9 个基准，合成 **$|\mathcal{D}|=8,396$** 条 1–400K tokens 归因轨迹），以 **RLOO** 训练紧凑的 **`Qwen3-4B-Instruct`** 骨干。在 `Who&When`（Hand `70.19%/28.17%`、Algo `74.17%/52.80%`）、`AgentErrorBench`（`GAIA 33.67%`、`ALFWorld 20.33%`、`WebShop 28.33%`）与 `TRAIL`（`GAIA 46.02%`、Held-Out `SWE-Bench 32.26%`）上全面超越 `GPT-5.2`、`Gemini-3-Pro`、`Claude-Sonnet-4.5` 与 v1 `AgenTracer-8B`（`TRAIL-GAIA` 较 `GPT-5.2` 高 **+21.83 pp**，`>300K` 超 `GPT-5.2` **+17.0 pp**）；即便将 `GPT-5.2` 与 `DeepSeek-V3.2` 挂上完全相同的工具与 16 步预算依然领先，并能为下游 `OpenHands`/`Smolagents` 带来最高 **+21.2%** 多轮修复增益及为 `MARTI` 多 LLM RL 带来约 **+4.28%** 性能提升。

---

## 核心贡献

1. **确定性虚拟状态级回滚引擎 `Tracer-Flywheel`（Sec 3.2, App A–C, Fig 2, Tables 4–5）**：将系统全局状态分解为环境、Agent、工具、记忆与外部工件五元组 $s_t \triangleq (x_t^{\text{env}}, x_t^{\text{agent}}, x_t^{\text{tool}}, x_t^{\text{mem}}, x_t^{\text{ext}})$，通过非侵入式 I/O 拦截钩子 $\mathcal{I}_{\text{hook}} = \{\texttt{reset}, \texttt{step}, \texttt{observe}, \texttt{tool\_call}, \texttt{artifact\_sync}\}$ 执行硬状态同步前缀重演（Eq. 15–16），消除 v1 观测相似度重放的不等价风险（Eq. 19–21），联合反事实回滚 $\mathcal{D}_{\text{cf}}$ 与基于 `AgentErrorBench` 17 类错因先验的故障注入 $\mathcal{D}_{\text{inj}}$，跨 5 框架 × 9 基准采集 **`8,396`** 条带精确 $(n^\star, t^\star)$ 标注的轨迹。
2. **三阶段主动多跳归因架构与 `RLOO` 端到端训练（Sec 3.3–3.4, Fig 3, Alg 1, Table 11）**：`Qwen3-4B-Instruct` 先以固定窗口 $d=3$ 分段扫描轨迹并**不可逆丢弃原片段**，维持恒定上下文开销形成全局记忆 $\mathcal{M}_L$；再最多用 $T_{\max}=16$ 步交替调 `InspectStep(T_\tau)` 细查原始状态/工具 I/O，以及在隔离上下文中调 `OnlineSearch`（Web + Jina）/ `CodingTest`（E2B 沙盒）核验外部事实；用 **RLOO**（$K=8$）配格式门控 + 高斯步距代理奖励 + 精确命中奖励（$\gamma=2$）联合优化。
3. **跨长上下文、同工具控制对照与下游闭环验证（Sec 4, Figs 1, 4–7, Tables 1–3, 9–10）**：在 `>300K tokens` 超长轨迹保持稳健（超 `GPT-5.2` `+17.0 pp`、超 `Gemini-3-Pro` `+14.5 pp`）；在严格留出基准（`ALFWorld`/`WebShop`/`TRAIL SWE-Bench`）及同脚手架 16 步对照（`Table 10`）中均稳居第一；将诊断反馈回注执行器可实现 4 轮自改进（最高 `+21.2%`），作为失败步负奖励嵌入 `MARTI`（`MaPoRL`）可带来 `~4.28%` RL 增益。

---

## 对我们的用处

- **超长轨迹归因架构范式（`Sec 3.3 & Alg 1`）**：对于超越模型上下文窗口的 Agent 日志审计，「分段摘要且不可逆丢弃原文（固定内存）+ 按步索引回查工具 `InspectStep` + 外部检索/沙盒实证」显著优于一次性全文输入或盲目关键词 RAG，可直接用于设计超长评测轨迹的自动质检器与错因分诊器。
- **同脚手架对照实验写法（`App D.6 Table 10`）**：当提出专训小模型配合诊断工具击败大模型时，必须在实验设计中加入「让强基线模型配备完全相同的工具接口与步数预算」对照；`Table 10` 证明未专训的 `GPT-5.2` 挂上工具反而从 `26.67% → 24.67%`，极具说服力地排除了“收益仅来自特权工具访问”的质疑。
- **状态同步回滚与不可逆外部副作用边界（`App A & H`）**：构建反事实重放流水线时，显式检查环境、记忆与外部工件的五元组隔离；对于含实时外部状态变更的任务，需结合快照/外部效应围栏（如论文 Appendix H 讨论的 `DeltaBox`/`Crab`/`ACRFence`）评估标签保真度。

---

## 1. 动机与问题定义（Sec 1–3.1 & Fig 1）

复杂 Agent 脚手架（记忆、多模态、MCP、Skills）在提升自主性的同时放大了系统级脆弱性（如 OpenHands 与 MetaGPT 在真实复杂任务中失败率可达 `86.7%`）。既有工作（无论是 `Who&When` 一次性/二分/分层读取，还是 v1 `AgenTracer`、`Aegis`）本质上都是**被动读者（passive readers）**：一旦轨迹长至数十万 tokens，上下文腐化与单次遍历限制使准确率断崖下跌。

![Figure 1: Failure attribution comparison between AgenTracer-v2 and proprietary LLMs](images/fig1-teaser.png)

*Figure 1（原文 p.1）：首页对比图。在 `Who&When`（实为 `Algorithm-gen` 子集 Step 准确率，`52.8%`）与 `AgentErrorBench`（实为 `GAIA` 子集 Step 准确率，`33.67%`）上，4B 专训的 `AgenTracer-v2` 均显著高于 `GPT-5.1-Codex-Max`、`GPT-5.2`、`DeepSeek-V3.2`、`Gemini-3-Pro` 与 `Claude-Sonnet-4.5`。*

形式化上（Sec 3.1, Eq. 1），多智能体执行轨迹 $\xi = \langle s_0, a_0, \dots, s_L \rangle$ 在每步 $t$ 由激活智能体 $\phi(t) \in \mathcal{N}$ 产生动作 $a_t$，由终局验证器 $Z(\xi) \in \{0,1\}$ 判定成败。通过反事实干预算子 $\mathcal{I}_{\text{cf}}(\xi, t, a^*)$ 替换第 $t$ 步动作并重演后续转移，**最早决定性错误步**定义为：
$$t^\star = \min \left\{ t \in [0, L] \;\middle|\; \exists a^* \neq a_t : Z(\mathcal{I}_{\text{cf}}(\xi, t, a^*)) = 1 \right\}, \quad n^\star = \phi(t^\star)$$

---

## 2. Tracer-Flywheel 数据飞轮与主动多跳归因器（Sec 3.2–3.4 & App A–C, F–G）

![Figure 3 编号红框标注](images/annotated/fig3-overview-boxes.png)

*Figure 3（原文 p.5，编号红框标注版；[原图](images/fig3-overview.png)）：`AgenTracer-v2` 端到端系统总览。*

- **`[1]` 多样化数据源与执行脚手架（Sec 3.2, App C Table 5）**：联合 3 个单智能体脚手架（`ReAct`、`OpenHands`、`Flash-Searcher`）与 2 个多智能体脚手架（`Cognitive-Kernel Pro`、`AgentOrchestra`），由 `GPT-5-mini` 与 `DeepSeek-V3.1` 实际执行采集轨迹。*（注：图中左下角出现 `Agenda`、`Airbnb`、`Flight`、`GPQA` 等与正文 9 基准不符的示意标签，详见文末批判节。）*
- **`[2]` 成功与失败双轨轨迹采集**：同时收集成功轨迹（`PASS`）与失败轨迹（`FAIL`），分别送入故障注入与反事实回滚两条注解通路。
- **`[3]` `Tracer-Flywheel` 确定性回滚与双源合成（8,396 条，Eq. 2–4 & App A Eq. 12–21）**：
  - **状态五元组硬同步**：将系统状态分解为 $s_t \triangleq (x_t^{\text{env}}, x_t^{\text{agent}}, x_t^{\text{tool}}, x_t^{\text{mem}}, x_t^{\text{ext}})$。与 v1 仅靠观测文本相似度 $\text{sim}(\pi_{\text{obs}}(s_k), \pi_{\text{obs}}(s_t)) \ge \varepsilon$ 近似定位不同，v2 的虚拟回滚算子 $\mathcal{R}(\xi, t)$ 通过五元钩子 $\mathcal{I}_{\text{hook}} = \{\texttt{reset}, \texttt{step}, \texttt{observe}, \texttt{tool\_call}, \texttt{artifact\_sync}\}$ 强制每步 $k<t$ 覆写同步所有内部记忆、工具与文件/数据库状态（Eq. 15–16），确保到达 $t$ 步时 $\tilde{s}_t \equiv s_t$。
  - **反事实回滚集 $\mathcal{D}_{\text{cf}}$ vs. 故障注入集 $\mathcal{D}_{\text{inj}}$**：两路均以 `DeepSeek-V3.2` 作为 Oracle 修正策略 $\pi^\star$ 与注入代理 $\psi$。对失败轨按时间扫描找最早可反转结局步（Eq. 3）；对成功轨则按直接复用自 `AgentErrorBench` 的 **17 类错因先验（Table 4）** 采样模式 $p \in \mathcal{P}$ 在第 $t$ 步注入错误动作 $\tilde{a}_t$，验证导致失败（$Z=0$）后即获得精确标签 $(\phi(t), t)$（Eq. 4）。
- **`[4]` `AgenTracer-v2` 三阶段主动多跳诊断（Sec 3.3, Alg 1）**：
  1. **Phase I 全局概览（Global Overview, Eq. 5–7）**：以固定块长 $d=3$ 步分段读入 $\xi_{[id:(i+1)d)}$ 并更新诊断记忆 $M_{(i+1)d}$，随后**不可逆丢弃原片段**，确保工作上下文占用与轨迹总长 $L$ 无关，最终得到紧凑摘要 $M_L$。
  2. **Phase II 内向钻取（Iterative Inward Inspection, Eq. 8）**：基于 $M_L$ 与交互历史 $h_{\tau-1}$，自主调用 `InspectStep(T_\tau)` 跳跃调阅指定步集合的完整状态、动作与工具 I/O。
  3. **Phase II 外向探索（Active Outward Exploration）**：按 **agent-as-tool** 范式在独立上下文中调用 `OnlineSearch`（搜索引擎 + Jina 爬虫）与 `CodingTest`（E2B 沙盒），最多 $T_{\max}=16$ 轮，补充真实世界事实与代码执行校验信号 $e_\tau$。
- **`[5]` `RLOO` 策略优化（Sec 3.4, Eq. 9–11, Table 6）**：在 `Qwen3-4B-Instruct` 上使用无值网络的 `RLOO`（每题采样 $K=8$ 条诊断轨迹，batch `32`，lr `1e-6`，max prompt `10,240`），以格式门控 $\mathbb{I}_{\text{fmt}}(\varpi)$ 乘以「步距高斯平滑代理奖励 + 精确命中奖励（$\gamma=2$）」优化：
  $$R(\varpi) = \mathbb{I}_{\text{fmt}}(\varpi) \cdot \left[\exp\left(-\frac{\|\hat{t} - t^\star\|^2}{2\sigma^2}\right) + \gamma \cdot \mathbb{I}(\hat{t} = t^\star)\right]$$

![Figure 2: Data distribution curated by Tracer-Flywheel](images/fig2-data-dist.png)

*Figure 2（原文 p.4）：`Tracer-Flywheel` 8K 数据集的框架/数据集构成旭日图与长度直方图（1–400K tokens，长尾峰值约在 $3\times 10^3\text{–}10^4$ tokens 区间；具体 9 基准精确数量见 Table 5）。*

![Algorithm 1: Inference Procedure of AgenTracer-v2](images/alg1-inference.png)

*Algorithm 1（原文 p.29，Appendix F）：`AgenTracer-v2` 两阶段推理伪代码，清晰展示 Phase I 分段压缩丢弃机制与 Phase II 三分支动作空间（`InspectStep` / `OnlineSearch` or `CodingTest` / `Conclude`）。*

| 支撑规范图表（原文位置） | 原图链接 | 核心内容与关键数字 |
|---|---|---|
| Table 11（p.29, App G） | [方法六维对比表](images/table11-method-comparison.png) | 对比 `CORRECT` / `CausalMAS` / `AEGIS` / `AgenTracer` / `AgenTracer-v2` 六维能力，唯有 v2 同时具备训练驱动、确定性回滚、非固定流、多跳自适应与执行落地验证 |
| Table 4（p.19, App B） | [17 类智能体错因分类表](images/table4-error-taxonomy.png) | 直接复用 `AgentErrorBench` 体系：Memory（3 类）、Reflection（4 类）、Planning（3 类）、Action（3 类）、System（4 类），共 17 类作为 $\mathcal{D}_{\text{inj}}$ 注入先验 |
| Table 5（p.20, App C） | [8,396 条合成集明细](images/table5-dataset-stats.png) | `OpenHands` 4,345（`KodCode` 2,614 + `Birds` 1,206 + `ToolQA` 525）+ `Flash-Searcher` 2,619 + `CK-Pro` 965 + `ReAct` 437 + `AgentOrchestra` 30 = **8,396** |
| Table 6（p.20, App D.1） | [RLOO 训练超参表](images/table6-hyperparams.png) | Batch 32、Val 512、Max prompt 10,240、lr `1e-6`、temp 1.0、$K=8$ rollouts、Max steps 16（`8× NVIDIA H20 96GB`，`rLLM` + `verl`） |
| Table 8（p.22, App D.4） | [训练/评测源与脚手架隔离表](images/table8-train-eval-overlap.png) | 全部评估轨迹与标签不进训练；任务源上 507/8,396（6.0%）来自 `GAIA`/`AssistantBench`，而 `ALFWorld`/`WebShop`/`SWE-Bench` 为完全未见任务域 |

---

## 3. 实验结果与控制对比（Sec 4 & App D–E）

### 3.1 主归因表现、超长上下文与严格留出验证（Sec 4.2, App D.5–D.6）

![Table 1 编号红框标注](images/annotated/table1-main-results-boxes.png)

*Table 1（原文 p.7，编号红框标注版；[原表图](images/table1-main-results.png)）：在 `Who&When`、`AgentErrorBench` 与 `TRAIL` 上与 15 套基线的 3 次随机运行均值对比（单智能体基准的 Agent 列饱和故原文置灰）。*

- **`[1]` 专有与开源大模型一次性（all-at-once）表现**：即使 `GPT-5.2`、`DeepSeek-V3.2`、`Gemini-3-Pro`、`Claude-Sonnet-4.5` 等前沿模型在 `AgentErrorBench-ALFWorld` 上 Step 准确率仅 `10.00%–17.67%`；在 `TRAIL-GAIA` 上 `GPT-5.2` 仅 `24.19%`，唯有 `Gemini-3-Pro` 达到 `45.13%`。
- **`[2]` 前作 `AgenTracer` (v1, 8B)**：在 `Who&When-Algo`（`37.30%`）和 `AgentErrorBench-ALFWorld`（`13.67%`）显著落后于部分前沿模型与 v2。
- **`[3]` `AgenTracer-v2` (4B) 全线登顶**：`Who&When-Hand` 达 **`70.19% / 28.17%`**（Agent / Step），`Who&When-Algo` 达 **`74.17% / 52.80%`**（超最强基线 `DeepSeek-V3.2` `+3.59 pp`，超 `GPT-5.2`/`Gemini-3-Pro` `+5.97 pp`）；`AgentErrorBench` 三库达 **`33.67% / 20.33% / 28.33%`**；`TRAIL-GAIA` 达 **`46.02%`**（较 `GPT-5.2` 的 `24.19%` 高出 **`+21.83 pp`**——即摘要最大涨幅来源，但对同列次优 `Gemini-3-Pro` `45.13%` 领先为 `+0.89 pp`）。

![Figure 4: Performance across different trajectory length](images/fig4-length-scaling.png)

*Figure 4（原文 p.8）：不同轨迹长度区间（`Full`、`>10K`、`>100K`、`>300K`）Step 准确率退化曲线。`GPT-5.2` 从 `23.0%` 跌至 `2.3%`（`-20.7 pp`），`DeepSeek-V3.2` 在 `>300K` 归近于零，`Gemini-3-Pro` 跌至约 `5%`；而 `AgenTracer-v2` 仍维持约 `19.3%–19.5%`，领先 `GPT-5.2` `+17.0 pp`、领先 `Gemini-3-Pro` `+14.5 pp`。*

![Table 9: Held-out TRAIL SWE-Bench](images/table9-trail-swebench.png)

*Table 9（原文 p.22，Appendix D.5）：完全未见任务源 `TRAIL SWE-Bench` 留出测试。`AgenTracer-v2` Step 准确率达 **`32.26%`**，高于 `Claude-Sonnet-4.5`（`25.81%`, `+6.45 pp`）、`GPT-5.2`（`19.35%`）与 `DeepSeek-V3.2`（`12.90%`）。*

![Table 10 编号红框标注](images/annotated/table10-matched-harness-boxes.png)

*Table 10（原文 p.23，Appendix D.6，编号红框标注版；[原表图](images/table10-matched-harness.png)）：同诊断脚手架（`InspectStep` + `OnlineSearch` + `CodingTest`）与同 `16-step` 预算控制对照。*

- **`[1]` `GPT-5.2 + diagnostic harness`**：平均用 `8.4` 步，在 `GAIA`（`26.67% → 24.67%`）与 `ALFWorld`（`17.67% → 16.33%`）上**双双掉点**。
- **`[2]` `DeepSeek-V3.2 + diagnostic harness`**：平均用 `12.9` 步，`GAIA` 小幅升至 `31.33%`，`ALFWorld` 反降至 `9.67%`。
- **`[3]` `AgenTracer-v2`**：平均仅 `9.3` 步即在同接口同预算下取得 **`33.67%`（GAIA）与 `20.33%`（ALFWorld）**，直接证明未经 RL 训练的大模型并不能靠“白给同套工具”获得同等级定位能力。

### 3.2 下游赋能、消融与效率/案例分析（Sec 4.3–4.7）

![Figure 5: Multi-round self-improvement of OpenHands and Smolagents](images/fig5-self-improvement.png)

*Figure 5（原文 p.8）：基于 `GLM-4.5` 底座的 4 轮多智能体自我修复实验（`CoSQL` 与 `TaskCraft` 为完全留出测试集）。`AgenTracer-v2` 反馈带来 `OpenHands + CoSQL` **`+13.4%`**、`Smolagents + GAIA (L1)` **`+21.2%`** 涨幅，终局较 v1 `AgenTracer` 在 `GAIA`/`TaskCraft` 上高出 `+11.6%` / `+8%`，并持续领先 `DeepSeek-V3.2` 驱动的 `Self-refine` 与 `CRITIC`。*

![Figure 6: Integration of AgenTracer-v2 into MARTI multi-LLM RL](images/fig6-marti-rl.png)

*Figure 6（原文 p.9）：嵌入 `MARTI`（`MaPoRL` 3 智能体辩论训练，`Qwen2.5-3B-Instruct`，训练于 `1,000` MATH L4/5 + `1,000` KodCode，在 `GSM8K`/`MATH500`/`MBPP`/`HumanEval` 留出测试）后，按 Eq. (24) 仅对失败步 $t^\star$ 对应智能体施加负惩罚 $-\lambda_{\text{fault}}$，带来约 **`4.28%`** 一致增益。*

| 消融与效率原表 | 链接 | 关键数值与结论 |
|---|---|---|
| Table 2（p.9） | [组件消融表](images/table2-ablation.png) | 在 `AgentError-GAIA` / `Who&When-algo` 上，`Full` `33.7 / 52.8`；去多跳自主决策（`w/o agentic`）暴跌至 `28.0 (-5.7) / 42.1 (-10.7)`；去 `InspectStep`（`w/o internal`）跌至 `28.0 / 44.4 (-8.4)`；去外探（`w/o external`）温和降至 `32.0 / 49.2 (-3.6)` |
| Table 3（p.9） | [Token 与耗时表](images/table3-efficiency.png) | `Who&When-algo` 上 v2 均耗时 **`42.7s`**（摘要 `14.3s` + 内查 `19.6s` + 外探 `8.8s`）、均值 **`53.6K tokens`**（`22.4K + 24.8K + 6.4K`），约为 `Gemini-3-Pro`（`41.2K`, `34.8s`）的 `1.30×` token 与 `GPT-5.2`（`38.7K`, `31.4s`）的 `<1.5×` token，换取 `46.83% → 52.80%`（`+5.97 pp`）且部署成本远低于闭源大模型 |

![Figure 7: Case study of proactive multi-hop diagnosis](images/fig7-case-study.png)

*Figure 7（原文 p.23，原文图题误印为 `Tracer-Flywheel`，实为 `AgenTracer-v2` 诊断案例）：从全局压缩轨迹先定位到第 30 步（`InspectStep<28,29,30>`），发现搜索线索含糊后调用 `OnlineSearch` 核实游戏内容，再回查前序第 17、21 步（`InspectStep<17,21>`），最终坐实 Agent 在第 30 步放弃基于证据的检索并编造 `"Rainbow Road"`。*

---

## 4. 读者批判与局限分析（分析，非原文主张）

1. **摘要“最高 +21.83%”的精确锚点与强基线实际分差**：核对 `Table 1`（p.7）全部数值可知，`21.83%` 精确来自 `TRAIL-GAIA` 上 `AgenTracer-v2 (46.02%)` 减去 `GPT-5.2 (24.19%)` 的差值；而在同一列中次优基线 `Gemini-3-Pro` 已达 **`45.13%`**，两者实际相差仅 **`+0.89 pp`**（`AgentErrorBench-GAIA` 对次优 `Qwen3-Coder 32.67%` 亦为 `+1.00 pp`）。阅读宣传指标时应区分「对单一指定模型最大差值」与「对同列最强基线净增量」。
2. **Camera-Ready 仍未补全多项 Rebuttal 承诺与排版细节**：① `OpenReview` 评审明确指出并要求补充的 **$\mathcal{D}_{\text{cf}}$ vs. $\mathcal{D}_{\text{inj}}$ 各自比例与单独训练消融**、**`OnlineSearch` 与 `CodingTest` 的分离消融**，在 38 页定稿 PDF 中仍未单列；② Eq. (11) 奖励高斯核带宽 $\sigma$ 与 Eq. (24) 惩罚系数 $\lambda_{\text{fault}}$ 均未披露具体取值；③ 正文 `Figure 2`/`Figure 3` 带有与 Table 5 不一致的基准名字（`Airbnb`/`Flight`/`GPQA`）及拼写错字（`Trajactory`、`Grond-truth`、`Guassian Proxy`、`E2B sanboxes`、`CasualMAS`），`Figure 7` 图题把主体印成 `Tracer-Flywheel`；④ 首页代码链接仍指向仅有 v1 管线的 `bingreeky/AgenTracer`，4B 权重与 8,396 条数据集暂未开源。
3. **训练–评测任务源分布暴露与外网检索风险**：虽然 `Appendix D.4` 透明披露 507/8,396（`6.0%`）训练轨迹来自 `GAIA`/`AssistantBench` 且 `ALFWorld`/`WebShop`/`TRAIL SWE-Bench` 为严格留出集，但故障注入先验直接取自 `AgentErrorBench` 的 17 类错因体系（Table 4），客观上向模型注入了该基准的错因分布先验；此外 `OnlineSearch` 在公开网页问答基准上难以完全隔离对测试题在线答案页的间接检索。
4. **奖励函数与“效率”目标的非显式对齐**：Sec 3.4 奖励（Eq. 11）只度量步数距 $|\hat{t}-t^\star|$ 与格式合法性，既未显式监督责任智能体 $\hat{n}$（靠 $\hat{n}=\phi(\hat{t})$ 隐含绑定），也未对诊断轮数 $T_\tau$、检索步数或 Token 开销施加惩罚，且 raw step distance 未按不同框架轨迹总长 $L$ 归一化；此外在多错误耦合、单步 Oracle 不可逆的真实开放任务中，Eq. (1) 单步归因定义本身会遇到表达上限（App H `ACRFence` 讨论亦承认外部不可逆副作用限制）。

---

## BibTeX

```bibtex
@inproceedings{zhang2026agentracerv2,
  title     = {AgenTracer-v2: Agentic Failure Tracer for {LLM} Agentic Systems},
  author    = {Zhang, Guibin and Lu, Haoyu and Wang, Junhao and Zhu, He and Wang, Kun and Zhou, Wangchunshu and Yan, Shuicheng},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=HyejvL5c6c}
}
```
