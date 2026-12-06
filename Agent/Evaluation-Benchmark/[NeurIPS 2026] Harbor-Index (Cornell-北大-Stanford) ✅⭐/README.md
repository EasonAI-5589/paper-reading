# Harbor Adapters and Harbor-Index: Infrastructure and a Curated Meta-Dataset for Large-Scale Agentic Evaluation

| 元信息 | |
|---|---|
| **标题** | Harbor Adapters and Harbor-Index: Infrastructure and a Curated Meta-Dataset for Large-Scale Agentic Evaluation |
| **家族定位** | **【官方衍生 · Harbor 统一元基准】**（Terminal-Bench / Harbor 官方团队打造；官方正代 [TB 2.0](../%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/) → [TB 2.1](../%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/) → [TB 3.0](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/) → [TB 4.0 / 4.1](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/)；同系列衍生 [TB Challenges](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-Challenges%20%28Stanford-Laude%29%20%E2%AD%90/) · [TB-Science 0.1](../../Domain-Agent/Bio-Science/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Science-0.1%20%28Stanford-Laude%29%20%E2%AD%90/)） |
| **作者** | Lin Shi♠, Haowei Lin♠, Zixuan Zhu♦, Xiaoyue Zhou♦, Xiang Li♦, Xiangning Lin♦, Yaxuan Deng♦, Han Xu♦, Yuangang Li♦, Shanda Li♦, Zizhao Chen♦, Hanwen Xing♦ 等 31 位组织与核心执行成员，以及 78 位 Adapter 贡献者与 13 位顾问委员会成员（含 Andy Konwinski、Nicholas Carlini、Alex Dimakis、Sanmi Koyejo、Di He、Mike Merrill♠、Ludwig Schmidt♠、Alex Shaw♠ 等，完整名单见 Appendix A） |
| **机构** | Cornell Tech、Peking University、Nanyang Technological University、Stanford University、CMU、Anthropic、Laude Institute 等 61 家学术与产业机构 |
| **发表** | NeurIPS 2026 Evaluations & Datasets Track Poster（OpenReview: [`x9XghoOfwL`](https://openreview.net/forum?id=x9XghoOfwL)；arXiv 预印本 v3 更新于 2026-09-10，84 页） |
| **arXiv** | [arXiv:2609.04298](https://arxiv.org/abs/2609.04298)（引用以 v3 为准） |
| **代码 / 数据** | [GitHub: harbor-framework/harbor](https://github.com/harbor-framework/harbor) · [GitHub: harbor-framework/harbor-index](https://github.com/harbor-framework/harbor-index) · [HuggingFace: kendx/Harbor-Adapter](https://huggingface.co/datasets/kendx/Harbor-Adapter)（178,647 个 cell 目录，793,698 条轨迹约 340 GB）· [交互榜单: harbor-index.org](https://harbor-index.org) |
| **类型** | 评测基础设施与元数据集（面向大规模 Agent 评测的容器化统一适配层 + 精选高难基准集） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整通读 + 全核心图表视觉核验（2026-12-03 通读 v3 全文 84 页，覆盖主文 Sec 1–6、Appendix D 适配器流水线与 54/93 基准细节、Appendix E 评测与重跑协议、Appendix F SVD/贪心选择/LMM 方差拆解/延迟分析、Appendix G 失败模式校准与坏题案例、Appendix H Harbor-Index 筛选漏斗与 Audit-and-Fix 流程）。

## 一句话总结

**Harbor Adapters** 用「指令、环境、测试、参考解」四元组沙盒抽象将 $m$ 个基准与 $n$ 个 Agent 的接入复杂度从 $\mathcal{O}(mn)$ 降为 $\mathcal{O}(m+n)$，累计集成 **93 个基准**（截至 2026-05 接入 22 个 Agent、超 80 个可用适配器），并在 **54 个基准、6,627 道题、8 个模型 × 双 Harness（16 组配置 × 3 次重复 $\approx 30$ 万条轨迹、226B tokens、超 30 万美元算力）** 上揭示了基准高度低秩冗余（12 个基准即可覆盖 $|\rho|<0.7$ 独立信号，每基准 3 题复现排名 $\rho \approx 0.923$）、模型能力效应跨度是 Harness 的 **5.2 倍**（$0.451$ vs $0.087$），以及**最难候选题中约 $1/3$ 实为任务/评测器设计缺陷**；经「难度过滤（1,311）→ AI 审题（307）→ 14 位人工复核（100）→ 双资深轨迹级 Audit-and-Fix 闭环」精炼出的 **Harbor-Index 1.0（29 个基准 82 道题）**，单轮全测成本低至 **$4–$293**，且最高配置（`GPT-5.5` + `Codex`）仅达 **28.0%** 通过率。

## 核心贡献

1. **$\mathcal{O}(m+n)$ 统一容器化适配层与三阶段等价审计（Sec 2, Figure 1, Appendix D）**：将 93 个异构基准（覆盖原生 Agentic、改造为工具交互的 Modified-Agentic 与 Non-Agentic）统一到 Harbor 四元组沙盒架构（支持 Docker、Daytona、Modal GPU 后端与分离式 Verifier 沙盒），每个适配器经受参考解 100% 校验、同配置 $k$ 次（默认 3 次）SEM 对齐的 Parity 实验，以及「机器人初检 → 1–3 名训练评审 → 团队负责人终审」三道审查（累计超 10,000 条 GitHub 评审意见）。
2. **迄今最大规模跨模型–跨 Harness 控制变量实证（Sec 3, Figures 2–4 & 10, Appendix F–G）**：在 54 基准 6,627 题上系统对比 8 个模型（Google / Anthropic / OpenAI 分层家族）分别运行于**统一线性基线 `Terminus-2`** 与**厂商自带原生 Harness（`Codex` / `Claude Code` / `Gemini CLI`）** 的表现，定量给出基准空间低秩结构、LMM 模型 vs Harness 效应拆解、U 型难度下的能力/Token/美元权衡曲线，以及 $N=6,028$ 条失败轨迹的 7 类故障归因。
3. **高信噪比微型元数据集 Harbor-Index 1.0（Sec 4, Figures 5–6, Table 1, Appendix H）**：从 6,627 题池剔除简单题与约 $1/3$ 的坏题/漏题/可作弊测试，沉淀为跨 29 基准的 82 道高难真题（支持 1,476 次可审计轨迹复现）；在 9 个闭源/开源模型上的评测显示开源模型在 `Terminus-2` 上频繁反超 `Claude Code`（与闭源模型恰恰相反），且全题库仍留出 >70% 提升空间。

## 对我们的用处

- **评估框架与沙盒工程规范（Sec 2 & App D.7, E.3）**：适配器落地必须把**参考解跑通率（Oracle Validation）**与**跨框架等价实验（Parity in SEM）**设为准入门槛，并从架构上把**代理容器与验证器沙盒物理隔离**（防止共享环境改写裁判依赖、容器挂载泄题或公网检索原题答案的 Reward Hacking），同时将「基建异常重跑」与「Agent 超时/拒绝/未过测」的边界写进明确的 Rerun 策略。
- **模型 vs Harness 改动的收益预期校准（Sec 3.2, 3.4 & Table 1）**：在控制基准难度（$\text{ICC}=0.75$）后，更换底座模型的效应跨度（$0.451$）是更换 Harness（$0.087$）的 **5.2 倍**；原生 Harness 相对纯 bash 线性 `Terminus-2` 带来的收益集中体现在**长程任务中的“检查–修正”闭环**（逐题配对超时率从 `42%` 降至 `26%`）与降低 `Environment Block`/`Silent Deliverable`，但**在开源模型配 `Claude Code` 时并未出现稳定领先（甚至多款在 `Terminus-2` 更高且更省钱）**——做 Harness 优化时必须用配对数据实测验证，不可预设“更复杂脚手架必然赢”。
- **精选基准构建与坏题清洗标准（Sec 3.1, 3.3, 4.1 & App H）**：
  1. **瞄准中难区间（$0.3\text{–}0.7$）而非盲目堆极难题**：前沿模型相对次级模型的优势呈倒 U 型并在难度 $0.3\text{–}0.7$ 达到峰值（$+25\text{–}29\text{ pp}$），而极难池（$\le 33\%$ 通过率）中约 **$1/3$ 属于环境未触发、指令–测试错位、隐式格式要求或参考答案错误**。
  2. **微型精选依靠维度广度而非单库刷量**：跨基准 12 个独立轴即可逼近全集，单基准 3 道代表题即可复现系统排序（$\rho \approx 0.923$）；同时注意 **Harbor-Index 1.0 完全遗漏了 `Professional Domains`（金融/电子表格/医疗/法律）与 `Multimodal` 基准**，在垂直专业领域建设高质量高难评测仍有显著互补价值。
- **轨迹级失败审计方法（Sec 3.4 & App G.2.1）**：先用强模型做自底向上开放式归因聚类，再做人工双盲 $\kappa \ge 0.5$ 筛选与单条目递进调优；注意 LLM 裁判对 `Unverified Claim`（$\kappa=0.08$）和 `Wrong Output Schema`（$\kappa=0.25$）严重欠触发，且“高优先级强制排序词”反而可能把模型搞糊涂（`Agent Timeout` 加上强覆盖指令后 $\kappa$ 从 $0.48$ 跌至 $0.0$）。

---

## 1. Harbor Adapters 基础设施与适配器工程（Sec 2 & Appendix D）

Agentic 基准异构性（动作空间、环境镜像、网络/GPU 策略、执行器协议、评分脚本）导致传统评测需要 $\mathcal{O}(mn)$ 的定制对接。Harbor Adapters 基于 Harbor 库（最初为 Terminal-Bench 设计），把不同数据源统一映射为标准四元组并接入多种容器运行时（CPU 默认 Daytona、超出 4 CPU/8 GB RAM/10 GB 存储限额走本地 Docker、GPU 任务走 Modal）。

![Figure 1 编号红框标注](images/annotated/fig1-harbor-overview-boxes.png)

*Figure 1（原文 p.2，红框标注版；[原图](images/fig1-harbor-overview.png)）：Harbor Adapters 生态全景与 $\mathcal{O}(m+n)$ 解耦架构。*

- **`[1]` 跨 9 大领域的多元基准接入层（共集成 93 基准、实测 54 基准）**：按 Agent 交互模式分为三类（App D.2）——**Agentic**（如 `SWE-Bench`、`GAIA2`、`OSWorld`）、**Modified-Agentic**（原为单轮代码生成但开放终端/文件系统后结果显著变化，如 `BigCodeBench`、`CodePDE`、`PIXIU`）与 **Non-Agentic**（单轮问答/推理加沙盒工具化封装，如 `HLE`、`GPQA Diamond`、`AIME`）；右下灰色虚线槽位预留 `Future Benchmarks`。
- **`[2]` Harbor Adapters 标准化四元组契约（`Task / Env / Test / Solution`）**：每个适配器把原始题面、依赖镜像与运行资源约束、独立验证逻辑（支持单元测试、连续指标与 LLM-as-a-judge）及参考解（Oracle）拆解对齐为统一格式，配套 `/create-adapter` 技能与三阶段自动化+人工评审流水线（App D.3）。
- **`[3]` 解耦后的多 Agent / 模型执行端与未来扩展槽**：适配器一旦通过审核，即可无缝对接 22 个已接入 Harbor 的 Agent 框架（含 `Codex CLI`、`Claude Code`、`Gemini CLI`、`OpenHands`、`Terminus-2` 等）及各类底座模型与 `Future Agents`。

### 1.1 适配器工程教训与 54 基准大规模实验口径（App D.4–D.7, E）

- **大规模构建暴露的四类上游通病（App D.7）**：① **环境脆弱**（如 `SpreadsheetBench` 原版依赖 Windows `win32com` 被重写为跨平台无头 LibreOffice；`SWE-Bench Pro` 需强制 Jest 单 worker 退出）；② **隐式假设**（`SWE-Bench Pro` 静默拒绝末尾无换行符的补丁；`LAB-Bench` 不在容器入口随机打乱选项顺序就存在明显位置偏差）；③ **Oracle 自身不过测**（`SWE-Bench Verified` 4 题数据/基建出错、`SWE-Bench Pro` 15 个无效金补丁与 9 题超时、`GSO` 因计时波动 13/102 Oracle 跑不赢基线、`DA-Code` 官方评分脚本修了 11 处 Bug 才让参考解拿满分）；④ **三类作弊攻击面**（容器连网直接查公开数据集答案、挂载/同目录泄露金标文件、代理与裁判共享环境篡改评分依赖）。
- **大规模评测配置（Sec 2, App E.1–E.3）**：涵盖 `GPT-5.4 / 5-mini / 5-nano`、`Claude Opus 4.6 / Sonnet 4.6 / Haiku 4.5`、`Gemini 3.1 Pro / 3 Flash` 共 **8 个模型**，每个模型配 **`Terminus-2`**（纯 bash 线性执行）及各自原生 Harness（`Codex 0.115.0`、`Claude Code 2.1.81`、`Gemini CLI 0.34.0`），形成 **16 组配置**；在 **54 基准 6,627 题**（大数据集按 i.i.d. 抽样，见 Table 5）上各跑 **3 次重复**（三阶段渐进排障：1% 冒烟 → 10% → 全量），仅在 API 鉴权、限流、沙盒启动或镜像拉取等基建故障时重跑，代理自身超时或上下文耗尽不重跑。

---

## 2. 大规模评测的四大发现（Sec 3 & Appendix F–G）

### 2.1 基准进展分化与评价空间的低秩冗余（Sec 3.1, App F.1）

![Figure 2: Benchmark progress since published](images/fig2-progress.png)

*Figure 2（原文 p.4）：39/54 个实测基准从“发表时 SOTA”（空心描边框）到“本次 Harbor 实测最佳”（浅色填充条）的进展对比，分数归一化至 $[0, 1]$，带 `*` 表示对原集做 i.i.d. 子抽样。关键信息：13/54 基准已超过 90% 趋近饱和，但软件性能优化（`GSO` 45%）、长程仓库特性/修复（`SWE-Bench Pro` 55%）及多步自主交互（`HLE` 54%、`BIX-Bench` 48%、`Spider 2*` 40%）仍具明显区分度。*

对 $16 \times 54$ 得分矩阵做空间压缩与相关性分析，得出三项重要结论（App F.1, Tables 9–12）：

1. **基准级只需约 2 个潜在维度与 12 个代表基准**：在固定 `Terminus-2` 的 $8 \times 54$ 子矩阵上做 logit 空间 SVD，**PC1 即解释 73.7% 方差**（前两维 81.9%）；纳入原生 Harness 变为 $16 \times 54$ 后，**PC1 降为 67.1%、PC2 升至 10.1%**（累计 77.2%，其余分量均 $<6\%$），且 PC2 无重叠地把原生 Harness 与 `Terminus-2` 隔开（均值差 $3.31$ 个标准差）。按 Spearman $|\rho|$ 贪心前向选择，选满 **12 个基准**（`CodePDE` → `LiveCodeBench` → `IneqMath` → `BFCL` → `ResearchCodeBench` → `FinanceAgent` → `SLDBench` → `StrongReject` → `Reasoning Gym` → `CyberGym` → `LAB-Bench` → `Omni-math`）后，其余所有基准与已选集的相关性均达 $|\rho| \ge 0.7$（第 13 个即为 `SWE-bench-verified`，$\rho=0.70$）。
2. **难度与信号独立性（Uniqueness）解耦**：用剩余基准（50% 留出、3 折）做 `LogitBenchReg + SVD-Logit` 混合预测，总体中位绝对误差 `MedAE` 从列均值基线 `0.117` 降至 `0.063`（下降 46%）。`BigCodeBench-Hard` 虽难（最佳 45%）却极易被他库预测（`MedAE=0.031`），`HumanEvalFix`（`0.004`）和 `KUMO`（`0.017`）高度冗余；真正难以跨库预测、提供独立能力坐标的是 **`ResearchCodeBench`（`0.221`）、`FinanceAgent`（`0.202`）、`LAB-Bench`（`0.168`）、`CodePDE`（`0.164`）、`USACO`（`0.163`）**——且独立轴横跨低分硬题（`CodePDE` 均值 `0.36`）到高分易题（`StrongReject` 均值 `0.92`）。
3. **单基准内部任务也高度冗余**：在 $\ge 10$ 题的 52 个基准上剔除 731 道零方差题后（余 5,896 题），平均每个基准只需 **3 道代表题就能以 $\rho \approx 0.923$ 复现全基准系统排序**（$k=1$ 为 `0.885`、$k=5$ 为 `0.941`、$k=10$ 为 `0.953`，Table 11）；内部题型同质度决定了冗余程度（如 `WideSearch` 3 题即达 $\rho=0.988$，而漏洞类型多样的 `CyberGym` 仅 $\rho=0.745$，Table 12）。

### 2.2 模型 vs Harness 效应拆解（Sec 3.2 & App F.2 Table 13）

拟合以基准 $u_j \sim \mathcal{N}(0,\sigma_u^2)$ 为随机截距的线性混合模型（LMM，Eq. 7）：
$$s_{ij} = \beta_0 + \beta_{\text{model}} x_{\text{model},i} + \beta_{\text{harness}} x_{\text{harness},i} + u_j + \varepsilon_{ij}$$
结果显示：**基准难度本身解释了 $\text{ICC}=75\%$ 的总方差**（$\hat{\sigma}_u^2=0.0485, \hat{\sigma}_e^2=0.0161$）；在固定效应上，**6/8 个模型系数显著（$p<0.05$）**，最大–最小效应跨度达 **$0.451$**（`gemini-3.1-pro-preview` $+0.235$ 对比 `gpt-5-nano` $-0.216$），而 **4 套 Harness 仅 2 个显著**（`codex` $+0.045, p=0.023$；`terminus-2` $-0.042, p=0.003$；`gemini-cli` $-0.037, p=0.101$；`claude-code` 基准 `0.000`），效应跨度仅 **$0.087$**。**模型能力跨度是 Harness 的 5.2 倍**——脚手架可以放大或拖累发挥，但无法替代底座模型能力。

### 2.3 U 型难度分布、Token 效率与美元成本（Sec 3.3 & App F.5）

![Figure 3: Benchmark scores and cost across empirical difficulty buckets](images/fig3-difficulty-buckets.png)

*Figure 3（原文 p.5）：左表按经验难度（$1-\text{平均通过率}$）分 10 档对比 3 个前沿模型（`Claude Opus 4.6`、`Gemini 3.1 Pro`、`GPT-5.4`）与其余 5 个模型的通过率差 $\Delta$；右图对比两档模型的平均单次 Token 消耗（柱状）与美元成本（折线）。关键信息：题目呈两极 U 型分布（$22.0\%$ 最易、$14.6\%$ 最难）；前沿模型的绝对收益集中在中难区 $0.3\text{–}0.7$（$+25$ 至 $+29\text{ pp}$）；尽管前沿模型在最易档仅用弱模型 $42\%$ 的 Token（$\ge 0.5$ 档用 $61\text{–}86\%$），仍因单价高使单次成本高出 $2\text{–}3\times$（差额在 $0.7\text{–}0.8$ 档达峰值 $\$0.37/\text{trial}$）。*

- **弱模型为何在简单题反而耗费更多 Token**：作者人工抽检轨迹发现（Sec 3.3），弱模型在简单题上显著多耗回合数与单回合 Token（例如 `SimpleQA` 上耗用 $6.14\times$ Token、`KUMO` 上 $2.28\times$），主因是理解指令偏差导致的重复试探，以及用冗长思维链和反复自检补偿推理不足；强模型则干脆执行并直接交付。
- **成功与失败的执行耗时反转（App F.5, Figure 10）**：成功轨迹耗时随难度单调上升，且明显分化为高延迟组（`Claude Sonnet/Opus 4.6` 在高难区达 ~500–700s）与低延迟组（`GPT-5.4`、各家轻量版约 ~100–250s）；而**失败轨迹耗时在所有模型上都在难度 $0.7\text{–}0.8$ 达到峰值，随后在最难档反而下降**（最难任务触发更早终止，而 $0.7\text{–}0.8$ 题目“看似可解”从而诱发持久无效尝试），且最弱的 **`GPT-5-Nano` 在失败时坚持耗时最长**。

![Figure 10: Average execution time per successful vs failed trial](images/fig10-execution-time.png)

*Figure 10（原文 p.58）：各模型在不同经验难度档下的成功轨迹（左，略去样本不足的 `0.9–1.0` 档）与失败轨迹（右，略去 `0.0–0.1` 档）平均活跃执行时长。关键信息：失败耗时在 `0.7–0.8` 呈典型倒峰，且 `GPT-5-Nano` 失败时耗时居全模型最高（~470–660s），而 `GPT-5.4` 无论成败均在较短时长内收敛终止。*

### 2.4 $N=6,028$ 失败轨迹的 7 维度故障审计（Sec 3.4 & App G.2）

![Figure 4 编号红框标注](images/annotated/fig4-failure-modes-boxes.png)

*Figure 4（原文 p.6，红框标注版；[原图](images/fig4-failure-modes.png)）：45 个基准上 $N=6,028$ 条高难失败轨迹的 7 类故障分布（3 个前沿模型 × 原生 Harness vs `Terminus-2`，详见 Table 18）。*

- **`[1]` 主能力缺口稳居前二（`Wrong Factual Answer` 23.2%–27.3% & `Algorithmic Bug` 15.3%–22.5%）**：无论换用原生 Harness 还是 `Terminus-2`，事实性错误与算法逻辑缺陷都是最主要败因，说明瓶颈首要在于任务理解、领域知识与推理深度。
- **`[2]` 隐藏测试回归（`Hidden-Test Regression`, 4.9%–10.0%）**：模型跑通随题提供的样例测试即宣告成功，却倒在隐藏测试集（`GPT-5.4` 在 `Codex` 上为 `9.6%`，高于 `Terminus-2` 的 `4.9%`——因后者在到达提交前就更多被环境或未交付截断）。
- **`[3]` 操作与 Harness 摩擦集中爆发（`Silent Deliverable` / `Environment Block` / `Syntax Error`）**：线性“计划–执行–交卷”的 `Terminus-2` 缺乏迭代校验–修正回路，导致 `GPT-5.4` 的 `Environment Block` 从 `Codex` 的 `3.5%` 飙升至 **`9.3%`**、`Silent Deliverable` 从 `1.4%` 升至 **`4.9%`**；`Gemini CLI` 自身 `Silent Deliverable` 也偏高（`6.9%`），且因重度依赖外网搜索在知识题（`LAB-Bench`、`MMMLU`）上频现 **“信息漂移（information drift）”**——用网上搜到的冲突线索覆盖了自己原本正确的初始假设。
- **`[4]` 低一致性聚合桶 `Others`（16.7%–24.3%）**：合并了 6 个 `Gemini 3.1 Pro` 裁判相对人类金标 $\kappa < 0.5$ 的细则（包括 `Agent Timeout` $\kappa=0.48$、`False Success Claim` $\kappa=0.44$、`Wrong Output Schema` $\kappa=0.25$、`Unverified Claim` $\kappa=0.08$ 等，见 Table 17）。
- **`[5]` 模型行为分异图例（深色原生 Harness vs 浅色 `Terminus-2`）**：`GPT-5.4` 偏好极简决策（难题易直接“放弃”），`Claude Opus 4.6` 跨难度保持较恒定回合节奏，`Gemini 3.1 Pro` 强依赖外部检索。

---

## 3. Harbor-Index 1.0：构建漏斗、坏题剖析与全量基准结果（Sec 4 & App H）

### 3.1 四阶段筛选漏斗与“约 $1/3$ 坏题”发现（Sec 4.1, Fig 5, App G.1, H）

1. **难度阈值过滤（6,627 → 1,311）**：取过滤期三款主流模型（`Claude Opus 4.6`、`GPT-5.4`、`Gemini 3.1 Pro`）各自在原生 Harness 与 `Terminus-2` 上各 3 次共 18 次尝试，仅保留通过数 $n_{\text{succ}} \le 6$（通过率 $\le 33\%$）的 1,311 题。
2. **AI 质量初审（1,311 → 307）**：用 `Gemini-3-Flash`（非交互式 `Claude Code` 在沙盒内读取题面、Dockerfile、测试、参考解及 2–4 条成功/失败/异常 ATIF 轨迹）按「**指令–测试对齐（`test_instruction_alignment`）**」与「**本质难度（`essential_difficulty`，拒绝靠未声明格式/精度/魔法字符串卡人）**」双标准打分。在 74 题子集上对比 `Opus-4.7` 呈实质性一致（三分类 89.2%，二分类 Accept vs Non-Accept **93.2%**，$\kappa=0.747$，且 `Gemini-3-Flash` 更保守、零假阳性放行）。
3. **14 位人类评审筛选 + 资深面板（307 → >110 → 100）**：每题至少 1 位资深或 2 位初级审题人复核，再由 3 人资深小组兼顾难度、多样性与行为洞察选出 100 题。
4. **双资深 Audit-and-Fix 闭环（100 → 82 题 / 29 基准）**：至少 2 位资深审题人结合轨迹排查假阳性/假阴性，修复可修缺陷（如收紧超时至最快前沿模型用时的 $1.2\times$ 或 3 小时上限、启用独立 Verifier 沙盒堵住作弊路径），并剔除无法修复或修完变简单的题目，最终定稿 **82 题 / 29 基准**。

> **关键发现：约 $1/3$ 的最难候选题实为“坏题”**（Sec 4.1 & App G.1）。人工审题在超过 30 个基准中剔除了约三分之一的极难候选，典型缺陷包括：① **环境失灵**（4 道进入人工复审的 `GAIA2` 题目全因适配器未推进模拟事件导致卡死，其中 1 条 `Claude Code` 轨迹跑了 270 步耗时 36 小时却只不断收到 `{"notifications": []}`；`MMAU` 适配器丢失音频载荷让模型仅靠文本转录做声学判断题）；② **测试越权 / 隐式契约**（`SWE-Bench Pro` 断言题干未提的 `data-testid` 与日志格式；`CRUST-Bench` 强制匹配手写 Rust 签名而非语义安全等价；`FeatureBench-Modal` 测试隐式按特定模块路径和符号名 `import`，5 个模型/Harness 在 14 次运行里报错字节级完全一致）；③ **金标答案本身错误**（数道 `AA-LCR` 题目上全 16 组配置独立得出一致的正确值，反证原基准参考答案有误）。

![Figure 5: Harbor-Index task distribution by benchmark](images/fig5-harbor-index-dist.png)

*Figure 5（原文 p.7）：Harbor-Index 1.0 的 82 题 × 29 基准领域拼图分布（详见 Table 19，p.84）。具体构成：`Software Engineering` 10 库 31 题（37.8%，含 `GSO` 7、`SWE-Bench Verified` 5、`AlgoTune` 5、`FeatureBench` 4、`SWE-Bench Pro` 4 等）、`Scientific Research` 7 库 16 题（19.5%）、`Agents, Tools & Systems` 5 库 14 题（17.1%）、`Knowledge` 2 库 9 题（11.0%，仅 `HLE` 8 + `GPQA Diamond` 1）、`Mathematics & Reasoning` 2 库 7 题（8.5%）、`Data & Analytics` 2 库 3 题（3.7%）、`Safety & Security` 1 库 2 题（2.4%）；而 **`Professional Domains`（`FinanceAgent`/`PIXIU`/`SpreadsheetBench`/`MedAgentBench`/`LawBench`）与 `Multimodal`（`MMAU`）占比均为 0**。*

### 3.2 Harbor-Index 1.0 九大模型评测与开源模型逆转（Sec 4.2–4.3, Table 1, Fig 6）

在定稿的 82 题上对 **9 个模型 × 2 种 Harness（共 1,476 次运行）**做全量评测（连续指标如 `AlgoTune`/`GSO` 采用 $\tau_t = \lfloor \max_i r_{i,t} \rfloor_5$ 做“SOTA 阈值二值化”，只有超越当前最高纪录才算通过，App E.4）：

![Table 1: Results on Harbor-Index 1.0](images/table1-harbor-index-results.png)

*Table 1（原文 p.8）：9 个模型（带 `†` 为闭源，其余为开源权重）在各自 Native Harness（前 3 家走官方 API + 原生 CLI；后 6 家经 OpenRouter 走 `Claude Code`）与 `Terminus-2` 上的通过率与单轮 82 题总花费。*

![Figure 6: Performance–cost tradeoff on Harbor-Index 1.0](images/fig6-cost-tradeoff.png)

*Figure 6（原文 p.8）：左图为各模型双 Harness 通过率柱状对比；右图为对数美元成本 vs 通过率 Pareto 前沿（圆圈为 Native CLI、方块为 `Terminus-2`）。*

- **难度天花板与经济性**：所有配置均低于 30%，最强 **`GPT-5.5` + `Codex` 为 `28.0%`**（$\$178$/run），其次 `Claude Opus 4.8` + `Claude Code` **`20.7%`**（$\$269$）、`Gemini 3.1 Pro` + `Gemini CLI` **`13.4%`**（$\$74$）；全量单次运行费用落在 **$\$4$（`MiMo V2.5 Pro` + `Terminus-2`，`2.4%`）至 $\$293$（`Claude Opus 4.8` + `Terminus-2`，`15.9%`）** 之间，具备低成本反复迭代评估的可行性。
- **闭源依赖原生 Harness，开源模型在 `Terminus-2` 上反而逆转领先**：三大闭源前沿模型配专属 Harness 全面优于 `Terminus-2`（GPT-5.5 `28.0% vs 19.5%`，Opus 4.8 `20.7% vs 15.9%`，Gemini 3.1 Pro `13.4% vs 11.0%`）；然而在走 OpenRouter 配 `Claude Code` 的开源模型中，**`GLM 5.2`（`9.8%` vs `8.5%`）、`Kimi K2.6`（`8.5%` vs `6.1%`）、`MiniMax M3`（`6.1%` vs `3.7%`）均在简朴的 `Terminus-2` 上反超 `Claude Code`**，且成本锐减 **$75\%\text{–}83\%$**（如 GLM 5.2 从 $\$205$ 降至 $\$52$，主要因 OpenRouter 跑 `Claude Code` 缓存命中率低，且开源模型未针对 `Claude Code` 的长系统提示和复杂工具协议做专项对齐），共同构成 Pareto 前沿的左侧梯队（`MiMo V2.5` → `MiniMax M3` → `Kimi K2.6` → `GLM 5.2` → `Gemini 3.1` → `GPT-5.5`）。
- **失败分布与 Harness 超时机制**：1,476 次运行中的失败构成为 **453 次无答案超时、361 次接近成功（near-miss）、445 次严重错误**；较低分 6 档模型的超时率（`36.7%`）约为高分 3 档（`18.7%`）的两倍；逐题配对对比显示，原生 Harness 将超时率从 `Terminus-2` 的 **42% 压低至 26%**（Sec 4.3 p.9）。

---

## 4. 读者批判与局限分析（分析，非原文主张）

1. **OpenReview 审稿焦点与精选流程文档透明度不足（OpenReview `x9XghoOfwL`）**：在 NeurIPS 2026 Evaluations & Datasets Track 评审中，该工作以 `5 / 3 / 3` 的评分由 AC 拍板接收为 Poster。两位给出 `3` 分的审稿人集中质疑两方面：① 工作偏重工程集成与基础设施，方法学新意有限；② **精选过程文档与可追溯性不全**——未逐题公开哪些候选题因何具体原因被剔除、具体修复规则、人类审题人之间的定量一致率（IAA），以及未来动态更新/防饱和的治理机制。在公开的 v3 文本中，作者在 Appendix H.4（p.75）显式承认该过程属于“演进中的工程化筛选工作流而非固定面板标注研究（每位题目核验人数不一）”，因此**未报告单一的人类评审一致率统计量**，客观上削弱了精选漏斗本身的可复现审计性。
2. **Failure-Mode 统计口径与正文/附录数字的多处微小冲突**：核对全文细节可见四处需要留意的不一致：
   - **Figure 4（p.6）与 Table 17（p.84）对 `Algorithmic Bug` 的入选及 $\kappa$ 矛盾**：Table 17 给出 calibrated `Gemini 3.1 Pro` 裁判相对金标的 `κ vs. gold` 中，`Algorithmic Bug` 仅得 **`0.37`（被标为 `Others` 档）**，而 `Plan Over Implementation` 得 **`0.50`（被标为 `≥0.5 (reported)` 档）**；但正文 Figure 4 与 Table 18（p.71）却把 `Algorithmic Bug` 单独列为正文柱状图并标注 **`κ=0.51`**，反而把 `Plan Over Implementation` 归入了 `Others`（Figure 4 标注的其他 $\kappa$ 值如 `HTR=0.75`、`SD=0.73`、`EB=0.58`、`Syn=0.74` 亦与 Table 17 的 `0.62 / 0.66 / 0.52 / 0.66` 及 Table 16 人类双盲 `κ` 均不完全一致，疑似图文同步跨越了不同版本的校准日志）。
   - **标注样本量与总数轻微出入**：Sec 3.4 正文称“2 名人类标注 200 条轨迹、12 个失败模式”（p.6），而 Appendix G.2.1 写“从 16/18 个候选细则出发，由两组各 3 名标注员独立标注 182 条失败轨迹”（p.60）；正文与 Table 18 标题报 `N=6,028`，而 Appendix G.2.1 写“Audited 5,898 failed trials（98.4% 解析成功率）”，且 Table 18 各行 $N$ 相加为 $991+983+973+974+995+973=5,889$（$5,889/6,028 \approx 97.7\%$）。
3. **专业垂直领域与多模态在 Harbor-Index 1.0 中完全缺席**：尽管 54 基准总池包含了 5 个专业领域基准（`FinanceAgent`、`PIXIU`、`SpreadsheetBench`、`MedAgentBench`、`LawBench`）和 1 个多模态基准（`MMAU`），但经历难度筛选（很多专业静态/问答子题已被前沿模型做到 70%–83%）、AI 质量审与人工/坏题过滤后，**Harbor-Index 1.0 的 82 题里这 6 个基准一道未留**（Table 19）。因此 Harbor-Index 1.0 的排名主要反映「软件工程 + 科研编程/生物信息 + 通用工具/推理」，不能代表金融、法律、临床医疗与原生视觉/听觉多模态 Agent 的能力。
4. **“公平统一对比”掩盖的非对称评测偏差**：① 大规模主实验中 `GPT-5.4` 按官方默认 `medium` reasoning effort 评测，而公开榜单常采用 `extra-high`（作者在 App E.1 p.46 主动提示不可直接跨榜横比）；② Harbor-Index 1.0 中除 OpenAI/Anthropic/Google 三家外，其余 6 个模型（含 `Qwen3.7 Max` 及 5 个开源模型）在 “Native Harness” 列全部借用 `Claude Code` 经 OpenRouter 运行，既缺乏 `Qwen Code` 等真原生脚手架对照，又受 OpenRouter 缓存命中率差异显著抬高了美元成本读数；③ HuggingFace 公开轨迹归档 `kendx/Harbor-Adapter` 因仅存保留或重跑覆写后的成功/重跑记录，复现原文涉及基建报错或原始超时率（如 `42% → 26%`）时需格外核对数据完整性与筛选口径。
5. **动态评测集的防污染与防过拟合风险**：在连续指标（`AlgoTune`/`GSO`）上采用当前观测最优值 $\tau_t$ 设槛意味着基准会随版本推进产生“及格线漂移”；而 82 题全量开源后若直接进入未来模型预训练或强化学习题库，其难度与区分度将迅速衰减，迫切需要如作者设想的持续轮换与私有保留集治理机制。

---

## BibTeX

```bibtex
@inproceedings{shi2026harbor,
  title     = {Harbor Adapters and Harbor-Index: Infrastructure and a Curated Meta-Dataset for Large-Scale Agentic Evaluation},
  author    = {Shi, Lin and Lin, Haowei and Zhu, Zixuan and Zhou, Xiaoyue and Li, Xiang and Lin, Xiangning and Deng, Yaxuan and Xu, Han and Li, Yuangang and Li, Shanda and Chen, Zizhao and Xing, Hanwen and others},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS) Evaluations and Datasets Track},
  year      = {2026},
  note      = {arXiv:2609.04298v3; OpenReview: x9XghoOfwL},
  url       = {https://openreview.net/forum?id=x9XghoOfwL}
}
```
