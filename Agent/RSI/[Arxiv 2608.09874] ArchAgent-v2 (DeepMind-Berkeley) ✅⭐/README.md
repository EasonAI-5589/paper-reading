# ArchAgent v2: A Case Study with the Data Prefetching Championship

| 元信息 | |
|---|---|
| **标题** | ArchAgent v2: A Case Study with the Data Prefetching Championship |
| **作者** | Abraham Gonzalez¹, Raghav Gupta²†, Akanksha Jain¹, Hanna Alam¹, Alexander Novikov³, Po-Sen Huang³, Matej Balog³, Marvin Eisenberger³, Sergey Shirobokov³, Ngân Vũ³, Hank Levy¹, Borivoje Nikolić², Sagar Karandikar²†, Martin Dixon¹, Parthasarathy Ranganathan¹（† 部分工作完成于 Google 期间） |
| **机构** | （1）Google、（2）University of California, Berkeley、（3）Google DeepMind |
| **发表** | arXiv 预印本（v1 `2026-08-10`，`cs.AI` / `cs.AR`，12 页） |
| **arXiv** | [arXiv:2608.09874](https://arxiv.org/abs/2608.09874) |
| **前置工作** | [ArchAgent v1](https://arxiv.org/abs/2602.22425)（`arXiv:2602.22425`，2026-02-25，单级缓存替换策略发现） |
| **代码 / 基准** | 原文未公开 ArchAgent v2 框架与生成的预取器源码；实验遵循公开的 [ChampSim](https://arxiv.org/abs/2210.14324) 与第四届数据预取竞赛 DPC4 规则、基线（`Berti@L1D + Pythia@L2`）及测试轨迹 |
| **类型** | 领域应用与演化系统工程论文（将 AlphaEvolve 演化搜索拓展至受严格物理存储约束、慢速仿真的三级硬件微架构数据预取器协同设计） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：精读梳理 + 全图表提取与红框视觉核验（2026-12-03 通读 `2608.09874v1` 全部 12 页，覆盖 Sec I–VII 全部正文、Fig. 1–14 与 Table I–V；目录为单 README 卡片形态，未拆 `sections/`，不加 `✅` 后缀）。

---

## 一句话总结

**ArchAgent v2** 将 [AlphaEvolve](../%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) 驱动的硬件微架构自动发现从单级缓存替换推进到**三级硬件数据预取器（L1D / L2 / LLC）联合设计**：针对三层耦合导致的非单调搜索空间、ChampSim 单次仿真高达 ≥12 小时以及各自独立的严格片上存储上限（32 KB / 128 KB / 256 KB），提出**硬件可实现性存储反馈环（编译/仿真前校验 `prefetcher_size()` 并在超预算时直接零成本拒收）**与**级联分治演化搜索（先在单核下依次演化并冻结 L1D → L2 → LLC，再经跨分支谱系摘要注入做单核全层协同，最后并入多核工作负载联合微调）**。在第四届数据预取竞赛（DPC4）留出验证集上，两个月演化产出的三级预取器整体几何平均 IPC 相对基线（`Berti@L1D + Pythia@L2`）提升 **`3.8%`**（`1.0382`），超越人工冠军 **BertiGO**（`1.0352`）**`0.3%`**，其中单核低带宽配置下大涨 **`4.6%`**（`1.0456` vs BertiGO `1.0257`）；但在多核总混跑上仍落后 BertiGO 约 `1.5%`（`1.0133` vs `1.0285`），且对 **12,000+** 候选演化的剖面分析显示约一半尝试无效、真正跨越式提分来自跨岛谱系杂交而非平均提案质量的平滑上升。

---

## 核心贡献

1. **硬件可实现性存储反馈环（Sec III.A，Fig. 3）**：在 Prompt 约束之外为每级预取器嵌入 `int prefetcher_size()` 运行时尺寸自报接口与编译前拦截器，要求对打包进 C++ 整数类型（如 `uint64_t`）的位域显式加掩码并同步更新字节统计，超预算设计在编译/校验期即被淘汰并回传负向反馈，避免把宝贵的 ChampSim 算力浪费在不可实现方案上。
2. **级联分治演化搜索 + 短训长验口径（Sec III.B–C，Fig. 1 & Fig. 4，Table I）**：将三层紧耦合高维搜索拆解为「单核隔离逐层演化（L1D → L2 → LLC）」与「两段式全局跨层协同（先单核两倍加权低带宽作为多核代理，再引入 100 组随机多核混跑）」，通过跨运行数据库异步注入其他岛屿的高分个体与谱系摘要保持全局协同；训练期用短指令轨迹快筛、终验切换 DPC4 长轨迹留出集防过拟合。
3. **DPC4 超越人类冠军的实证与 12,000+ 候选演化动力学剖析（Sec IV–V，Fig. 5–14，Table II–V）**：自动化合成出满足全部存储限制（`31.1 / 110.0 / 230.3 KB`）的三级异构预取器，整体 IPC 以 `1.0382` 胜过人工 SOTA `BertiGO`（`1.0352`）；同时首次对微架构演化路径上的 12,000 余个候选做统计解剖与“What/Why”归因，揭示跨分支合并跃迁与五大核心微架构启发式。

---

## 对我们的用处

- **高代价仿真 + 多模块强耦合任务适用“先隔离级联、再异步注入跨分支摘要协同”的分治范式**：当单个评估耗时数小时且多组件互相干扰（类似 L1/L2/LLC 互相抢带宽与缓存）时，不要把所有 `# EVOLVE-BLOCK` 一起从零平铺联合搜；先按瓶颈贡献度从近端核心模块逐个冻结优化，同时让上游独立演化支路继续后台运行、定期把高分个体与谱系摘要注入下游联合演化，既压缩每步搜索自由度又避免陷入单一冻结局部解。
- **硬物理/资源约束必须做成“前置零成本编译门禁”，而非只靠软罚分或 Prompt 恳求**：Prompt 里写“请诚实守预算”只是软引导，真正管用是把 `prefetcher_size()` 这类资源账本函数与掩码约束挂在仿真之前的轻量校验器上——违规直接在 L0 秒级退回并带回原因，等价于 [AlphaEvolve](../%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) 级联评估与 [RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/) 预筛门控在硬件约束场景下的落地写法。
- **剖析演化系统不能只画单调上升的 Best 曲线**：本文 Fig. 11–13 给出了很好的实验诊断示范——除了看最高分，还要把所有评估过的候选散点密度、`Mean / Median` 趋势、淘汰率（`~50%`）以及主谱系上的跨岛融合节点画出来，才能分辨进步究竟靠“优化器越来越聪明”还是“暴力并行 + 跨岛拼接”。

---

## 1. 背景与挑战：为什么 ArchAgent v1 搞不定三级数据预取？（Sec I–II）

前作 **ArchAgent v1**（`arXiv:2602.22425`）首次把 AlphaEvolve 闭环接到 ChampSim 模拟器上，在单级缓存替换策略上于 2 天内超越多核 Google Traces SOTA（`+5.3%` IPC）、18 天超越单核 SPEC06 SOTA（`+0.9%` IPC）。其整体架构如 **Figure 2** 所示：

![Figure 2 编号红框标注](images/annotated/fig2-archagent-recap-boxes.png)

*Figure 2（原文 p.2，红框标注版；[原图](images/fig2-archagent-recap.png)）：ArchAgent 系统总览（沿用自 v1）。`[1]` Evaluators Pool 在分布式仿真集群上并行把工作负载套件喂给仿真实例并汇总至 Results Database；`[2]` 每个 ChampSim 实例读入核心数、缓存层级容量、DRAM 带宽与待测 `policy.h`；`[3]` 经结果聚合与演化策略下发实现异步闭环；`[4]` AlphaEvolve 内部从 Evolutionary Database 采样父代与灵感程序，驱动 SoTA LLMs 改写策略并写回评分。*

但把这套系统直接搬到 **第四届数据预取竞赛（DPC4, 2026）** 时，难度沿三个维度急剧放大（Sec I & II.C, p.1–3）：
1. **决策与状态空间组合爆炸**：缓存替换只需决定“驱逐谁”；数据预取必须在跟踪程序 PC、跨页/页内访问模式与实时带宽的基础上同时决定“**预取什么地址**”和“**何时发起才不会过早驱逐有用数据**”。
2. **三层同时演化呈现强烈非单调耦合**：DPC4 要求联合设计 **L1D（基线 Berti）、L2（基线 Pythia）、LLC（基线无预取）** 三级预取器。L1D 的一次提分改动可能让 L2 原有的特征或步长策略彻底失效，或三层合力把有限的 DRAM 带宽打爆导致整体倒退。
3. **慢速仿真与模拟器缺失物理约束校验**：一次跨工作负载的 ChampSim 评估耗时长达 **≥12 小时**；同时 ChampSim 只测 IPC，**不自带硬件面积/存储校验**，LLM 为冲高 IPC 极易悄悄膨胀状态表，突破 DPC4 强制的三层独立存储红线（**L1D 32 KB、L2 128 KB、LLC 256 KB**）。

> 对照基准与冠军对手（Sec II.C）：DPC4 官方基线为 `Berti@L1D + Pythia@L2 + 无 LLC 预取`；先验人类手工 SOTA 冠军 **BertiGO** [37] 在 Berti 中引入路径签名追踪、在 Pythia 中加入 set-dueling 并在 LLC 增加自适应 next-line 预取，其大部分增益集中于 L1D。

---

## 2. ArchAgent v2 方法论：存储反馈环与级联分治（Sec III）

为突破上述三道门槛，ArchAgent v2 围绕“硬件硬边界”和“分治降维”做了两项核心改造（概念抽象见 **Figure 1**）：

![Figure 1: Cascaded divide-and-conquer evolutionary search](images/fig1-cascaded-search.png)

*Figure 1（原文 p.1）：级联分治演化搜索概念图。先把强耦合的多组件大问题拆成独立子模块逐个演化，再逐步合并子模块在完整问题上做全局联合演化。*

### 2.1 硬件可实现性存储反馈环（Sec III.A，Figure 3）

![Figure 3: Example storage budget restriction prompt](images/fig3-storage-prompt.png)

*Figure 3（原文 p.3）：嵌入提示词中的物理存储预算约束示例。明确规定 L1D（32 KB）、L2（128 KB）、LLC（256 KB）上限，要求诚实通过 `int prefetcher_size()` 上报占用字节数，并对借 `uint64_t` 等宽整数模拟窄位域（如 3 bit）的行为强制写前掩码（mask out upper 61 bits），违规或虚报一律拒收。*

仅有 Prompt 警告不够，ArchAgent v2 将“提示引导 + 运行时硬校验 + 裁判审查”串成闭环（Sec III.A, p.3–4）：
1. **基于文献校准基线账本**：人工先依据 Berti、Pythia 原论文把基线数据结构在 `prefetcher_size()` 中的字节计算写实；
2. **编译/启动期零仿真成本截断**：候选代码编译并进入正式 ChampSim 仿真前，评测外壳自动调用每一级的 `prefetcher_size()` 并核对 `32 / 128 / 256 KB` 上限；一旦超限**直接拒收并回传负面评分**，不浪费数小时仿真算力；
3. **防虚报审计**：离线通过 LLM Judge 检查候选代码改动与 `prefetcher_size()` 计算逻辑是否保持同步，最终入选方案再做一次人工尺寸核验。

### 2.2 级联分治演化搜索（Sec III.B，Figure 4）

![Figure 4 编号红框标注](images/annotated/fig4-cascade-methodology-boxes.png)

*Figure 4（原文 p.4，红框标注版；[原图](images/fig4-cascade-methodology.png)）：ArchAgent v2 的五步级联演化工作流。*

对照红框 `[1]`–`[3]` 拆解具体执行阶段：
- **`[1]` 阶段 1–3：单核隔离逐层演化（Sec III.B.1）**：只在**单核**工作负载上跑（高带宽与受限带宽配置等权），顺序推进：① 先只演化 **L1D**（从 Berti 起步，L2 冻结为 Pythia、LLC 为空），进入平台期后冻结最优 L1D；② 再只演化 **L2**（从 Pythia 起步），收敛后冻结最优 L1D+L2；③ 最后只演化 **LLC**。之所以先 L1D 后 L2/LLC，是为了优先抢占最靠近核心、隐藏延迟收益最大的 L1D（这也与 BertiGO 主要靠 L1D 提分的经验一致）。
- **`[2]` 跨分支异步摘要注入机制**：注意到阶段 1–3 的上游独立演化支路在交棒后**并未立刻停掉**，而是持续在后台演化，并把高分候选及其谱系/摘要（Lineage and Summaries）存入跨运行数据库，每隔随机时间段异步注入到下游联合演化的 Prompt 中，避免冻结起点锁死全局上限。
- **`[3]` 阶段 4–5：两段式全层联合协同（Sec III.B.2）**：
  - **阶段 4（单核 `L1+L2+LLC` 联合）**：以各单层最优为种子放开三层一起改写，并随机注入各单层支路的新晋高分个体；同时目标函数刻意将单核低带宽配置**加权两倍**（`geomean(lowBW, lowBW, highBW)`），借此作为“多核间争用共享 DRAM 带宽”的低成本代理指标，绕开高昂的多核仿真耗时。
  - **阶段 5（单核 + 多核 `L1+L2+LLC` 联合）**：以阶段 4 优胜者为起点，同时纳入单核与多核训练配置（由 SPEC17、Graph 等随机拼出的 **100 组**多核混合工作负载），同样接受所有前置单层与单核协同支路的异步注入，输出最终候选集合。

### 2.3 短训长验仿真口径（Sec III.C，Table I）

![Table I: Training/evolution and simulation methodology](images/table1-training-validation.png)

*Table I（原文 p.5）：演化期短轨迹快筛 vs 终验期完整验证的指令数口径（百万条指令）。*

为把单次评估压进可迭代时间窗口，演化阶段采用缩减指令数（单核 `60M` / `15M` warmup，多核 `12.5M` / `5M` warmup）；最终汇报成绩全部在 **未参与演化的 DPC4 官方留出长轨迹与新混合组合** 上重跑验证（单核 `200M` / `50M` warmup，多核 `50M` / `20M` warmup），防止策略对短窗口或训练 trace 过拟合。

---

## 3. 演化产出的三级预取器方案与实验结果（Sec IV）

经过约**两个月**的级联演化，ArchAgent v2 自动发现了一套协同工作的 L1D/L2/LLC 三级预取器，全部严格落在竞赛存储红线内（Table II）。

### 3.1 三级预取器结构与存储明细（Sec IV.A，Figures 5–7，Table II）

![Figure 5: High-level overview of the L1 modifications](images/fig5-l1-modifications.png)

*Figure 5（原文 p.5）：演化后的 L1D 预取器结构（虚线为新增/修改模块）。保留原有 Berti 核心捕捉页内局部 delta，新增 `Global Stride Tracker` 与 `Global Delta History Table` 补齐跨页流，并由 `RL Arbitrator` 按上下文与驱逐反馈选择发送请求。*

![Table II: Storage breakdown for the evolved prefetchers](images/table2-storage-breakdown.png)

*Table II（原文 p.5）：最终演化三级预取器的各数据结构尺寸拆分。L1D 合计 `31.1 KB`（上限 `32 KB`），L2 合计 `110.0 KB`（上限 `128 KB`），LLC 合计 `230.3 KB`（上限 `256 KB`）。*

![Figure 6: High-level overview of the L2 modifications](images/fig6-l2-modifications.png)

*Figure 6（原文 p.6）：演化后的 L2 预取器结构（基于 Pythia 增量改造）。*

![Figure 7: High-level overview of the LLC modifications](images/fig7-llc-modifications.png)

*Figure 7（原文 p.6）：演化后的 LLC 预取器结构（从无到有演化出的双引擎+滑动窗口仲裁架构）。*

三层设计的共同主线是 **“多模式引擎互补 + 上下文/带宽感知仲裁节流”**：
- **L1D（Fig. 5，31.1 KB）**：Berti 本身局限于单物理页内 per-IP 增量追踪；ArchAgent 新增 **GST**（`1.7 KB`，抓跨页线性步长）与 **GDHT**（`1.3 KB`，抓跨页不规则跳变），并配 **RL Arbitrator**（`0.8 KB`，融合 PC 与滑动 delta 历史），把长期长延迟驱逐精确归因到具体触发引擎以更新奖惩，并在内存高负载时依带宽阈值节流。
- **L2（Fig. 6，110.0 KB）**：未大拆 Pythia，而是围绕配合 L1D 做结构升级——特征由 2 个扩至 **5 个**（覆盖当前 PC/delta 及最近 4 条 PC、delta、offset 轨迹），动作空间从 15 个扩至 **18 个**（硬编码正负 2 的幂次步长以覆盖流式、步长与矩阵访问），聚合改为 **Sum Pooling + Confidence Threshold**，并在高流量下由 **Dual-mode BW Throttler + Rewarder** 限制突发预取度并提高置信门槛、强化拥塞惩罚。
- **LLC（Fig. 7，230.3 KB）**：全新生成双路径引擎——`Simple Stride Generator`（`Stride Table`, `16.8 KB`）处理规整线性步长，`Historical Sequence Generator`（`Tagged Address Table 61.5 KB + Global Event History 152.0 KB`）记录并重放指针追踪类的不规则 miss 序列；`Arbitrator` 通过滑动 delta 窗口统计近期 miss 中**唯一步长距离的比率**，访问有序则走步长引擎、高度混沌则切换至历史序列引擎，两引擎均依据实时 DRAM 带宽动态缩放预取深度。

### 3.2 DPC4 全量与分套件对比结果（Sec IV.B，Figures 8–10）

![Figure 8 编号红框标注](images/annotated/fig8-dpc4-overall-boxes.png)

*Figure 8（原文 p.7，红框标注版；[原图](images/fig8-dpc4-overall.png)）：ArchAgent v2 策略与 DPC4 基线（`Berti@L1D/Pythia@L2 = 1.00`）及三项强手（`EDP`、`Global Berti`、人工冠军 `BertiGO`）的归一化几何平均 IPC 对比。*

对照红框 `[1]`–`[4]` 拆解核心战绩（全部基于留出完整验证集）：
- **`[1]` Single-core Full BW**：ArchAgent 达 **`1.0561`**（`+5.6%`），小幅领先 `BertiGO`（`1.0516`），显著领先 `EDP`（`1.0265`）与 `Global Berti`（`1.0262`）。
- **`[2]` Single-core Limited BW（最大亮点）**：带宽受限最容易因误预取和总线争用掉分，ArchAgent 取得 **`1.0456`**（`+4.6%`），大幅领先 `BertiGO` 的 `1.0257`（`+2.6%`）约 **`+2.0` 个百分点**。
- **`[3]` Multi-core（明显短板）**：ArchAgent 为 **`1.0133`**，虽高于 `EDP`（`1.0063`），但落后于 `Global Berti`（`1.0178`）及冠军 `BertiGO`（`1.0285`）约 **`1.5%`**。作者归因于级联设计优先并长期优化单核、直到最后阶段才加入多核仿真且多核仿真太慢。
- **`[4]` Overall（DPC4 总分）**：凭借单核尤其低带宽上的大优势，整体几何平均 IPC 达 **`1.0382`**（相对基线 `+3.8%`），以 **`+0.3%`** 净优势超越人类冠军 `BertiGO`（`1.0352`）。

![Figure 9: Single-core suites breakdown](images/fig9-singlecore-suites.png)

*Figure 9（原文 p.7）：单核高/低带宽配置按四大工作负载套件（SPEC、Graph、Google、AI-ML）拆解。ArchAgent 在 Graph（`1.0493`/`1.0507`）、Google（`1.0318`/`1.0515`）及 AI-ML Low BW（`1.0390`）全线第一；但 AI-ML High BW 上 `BertiGO` 达 `1.2771` 显著高于 ArchAgent 的 `1.1978`，SPEC 上亦略逊于 `BertiGO`。*

![Figure 10: Multi-core suites breakdown](images/fig10-multicore-suites.png)

*Figure 10（原文 p.7）：多核配置按同套件 4 核混跑与跨套件 4 核混跑（Overall）拆解（指标为 Geomean Harmonic IPC）。ArchAgent 在 Google（`1.0309`）与 AI-ML（`1.0910`）超过 `BertiGO`，但在 Graph 多核混跑上暴跌至 `0.9165`（低于不改动的基线 `1.00` 达 `8.35%`），直接拖累跨套件 Overall 至 `0.9902`（对比 `BertiGO` `1.0147`）。*

---

## 4. 12,000+ 候选演化轨迹剖析（Sec V，Figures 11–14，Tables III–V）

为了打开演化黑盒，作者对级联第一步——**单核 L1D 单独演化（历时约 44 天）** 生成并评估的 **12,000 余个候选**做了细粒度轨迹与谱系解剖（注意：这是第一阶段产物，并非全级联最终版的 L1D）。

### 4.1 评估通过率与分数方差分布（Sec V.A–B，Figures 11–12）

![Figure 11: Success and failure of evaluated ideas](images/fig11-eval-success-failure.png)

*Figure 11（原文 p.8）：约 44 天内累计评估设计的成败占比。总计超过 12,000 个设计中，有效并带来考察价值的（Passing）与编译失败/超时超预算/低效淘汰的（Discarded）几乎呈 **50% : 50%** 对半分。*

![Figure 12 编号红框标注](images/annotated/fig12-score-heatmap-boxes.png)

*Figure 12（原文 p.8，红框标注版；[原图](images/fig12-score-heatmap.png)）：单核 L1D 演化期间全部评估候选的得分热力图与趋势线。*

对照红框 `[1]`–`[3]` 读懂演化动力学的核心反直觉事实：
- **`[1]` 头部最优雅，但中位水平全程横盘**：红色 `Best` 阶梯线在第 5 天后持续稳步抬升至 `~1.056`，但蓝色 `Binned Median` 与绿色 `Binned Average` 趋势线始终粘在基线 `1.00` 附近，几乎没有随天数上升。
- **`[2]` 尾部波动剧烈且最低分趋势下行**：橙色 `Binned Min` 多次剧烈下挫到 `0.6–0.7`，`Min Trend` 虚线随时间向下倾斜——说明即使演化到第 30–40 天，LLM 依然高频提出大破大立但大概率弄坏性能的激进提案。
- **`[3]` 灰度密度柱揭示“广种薄收”特征**：绝大多数高密度评估点始终聚集在 `0.95–1.02` 区间；演化能赢靠的是极高并发吞吐与精英保留，而不是“单步提案命中率变高”。

### 4.2 “What” 与 “Why” 分类统计与主谱系跃迁（Sec V.C，Tables III–IV，Figure 13）

作者用离线 LLM Judge 对全部有效改动按“改了什么（What，沿用 [31]）”和“为什么改（Why，自建）”打多标签百分比归因：

![Table III: What taxonomy](images/table3-what-taxonomy.png)

*Table III（原文 p.9）：结构改动维度（What）的 10 类定义。在全部贡献构想中 `Architectural Change` 占 **50%**，而在通向最佳个体的主谱系中高达 **65%**。*

![Table IV: Why taxonomy](images/table4-why-taxonomy.png)

*Table IV（原文 p.9）：微架构动机维度（Why）的 8 类定义。全部有效构想中 `Pattern Detection Expansion` 约占 **35%**，而 `Hardware Efficiency`、`Execution History Disambiguation`、`Bandwidth Management`、`Cache Pollution Mitigation` 分布均匀，各占约 **14%**。*

![Figure 13 编号红框标注](images/annotated/fig13-main-lineage-boxes.png)

*Figure 13（原文 p.9，红框标注版；[原图](images/fig13-main-lineage.png)）：通向最终最佳 L1D 个体的主谱系（Main Lineage）逐代得分与主导修改类型。*

对照红框 `[1]`–`[3]` 看懂非单调跃迁是怎么发生的：
- **`[1]` 早期先跌后修、非单调铺垫（Days 0–18）**：前几次 `Architectural Change` 甚至把 IPC 拉低到 **`~0.989`**（低于基线），随后靠几轮局部微调、超参调整与冗余剪枝（`Pruning`）也只勉强稳在 **`~1.005`**。
- **`[2]` 第 20–33 天 `+4%+` 陡峭跨岛跃迁**：看似是一次单一 `Architectural Change` 一步登天，实则是演化数据库在该时间点将**另外三个独立岛屿分支**长期孕育的高分父程序同时注入 Prompt 触发杂交组合：
  - *Resonance Aware Dynamic Arbitrator*（比主谱系父代高 `>4.5%`）：校验全局步长与时间预测器是否“共振”，高度投机预取改发往低级缓存避免挤占 L1D；
  - *Path Aware Arbitrated Prefetcher*（`+4.3%`）：向表索引键异或更多 PC 路径信息消除冲突别名；
  - *Refractory Mask Prefetch Filter*（`+4%`）：加装不应期掩码过滤器，在需求访问或程序阶段改变前抑制重复预取。
- **`[3]` 后期精修锁定胜局（Days 33–44）**：跨岛合并跳到 `~1.049` 后，再经 `Composition`、`Bug Fix`、`Local Refinement` 与末期结构调整才最终爬上 `~1.057`。

### 4.3 Top Ideas 递归分解与微架构共性（Sec V.D，Table V & Figure 14）

![Table V: Top ideas breakdown](images/table5-top-ideas.png)

*Table V（原文 p.10）：通过自定义 DAG 递归遍历+LLM Judge 聚类拆解出的相对父代增益 Top-5 子构想，单体相对父代增益达 `4.5%` 至 `11.0%`。*

![Figure 14: Where ideas are distributed throughout the evolution](images/fig14-evolution-dag.png)

*Figure 14（原文 p.11）：Top-14 关键构想在整个演化有向无环图（DAG，从右至左由 Starting Program 走向 Best Program）中的分布位置，白色小圆点为桥梁中间节点。关键种子 `#2` 与 `#3` 位于中游汇流处，向外辐射并支撑多条分支。*

作者将 Table V 背后重复出现的设计收敛为 **五大核心微架构做法**（Sec V.D, p.10）：
1. **执行历史与路径签名消歧**：把全局分支历史与 PC 做 XOR 索引表项，消除指令别名；
2. **深度位掩码剪枝防污染**：为表项挂 per-depth 命中率 bit-vector `depth mask`，在循环边界动态截断无效深前瞻；
3. **跨级缓存层级路由**：高置信送 L1D、高风险/深前瞻改发 L2/LLC 预热下级内存而不挤占珍贵的 L1D 缓存行；
4. **基于指令退役率高阶导数的瞬时阶段抑制**：监测指令退役速率剧变（如从指针追踪切到线性扫描），瞬时刹停过时预取；
5. **化整为零的面积/时序剪枝**：用多个小表+仲裁器取代违背 L1 单周期命中时序和面积上限的单体大表。

---

## 5. 局限与读者批判

### 5.1 作者写明的局限与讨论（Sec I, IV.B, V.A–B, VI, VII）

1. **多核表现落后冠军约 `1.5%`**：受限于极高的多核 ChampSim 仿真延迟与指数膨胀的争用空间，级联仅在最后阶段才放开多核反馈，导致多核综合表现输给 `BertiGO`（`1.0133` vs `1.0285`），在多核 `Graph` 上甚至低于基线（`0.9165`）。
2. **演化环本身探索效率仍粗糙**：第 1 阶段超过 12,000 次尝试中约一半（~50%）被淘汰，且 `Mean / Median` 曲线在 44 天内几乎不随时间进步（Fig. 11 & 12）。
3. **原创性边界——强于“缝合合成”，弱于“从零颠覆”**：作者在 Sec VI（p.10–11）坦诚，生成出的 L1D/L2/LLC 组件大多是对已知思路（RL 仲裁、变步长跟踪、延迟归因、多步长阈值切换等）的精巧组合与增量改进（唯一略显新意的是 LLC 用滑动窗口计“唯一距离数”做正则/混沌切换），尚未展现出真正突破性的全新微架构发明。

### 5.2 读者批判（阅读分析，非原文主张）

1. **缺少“等算力预算下的平铺联合搜索”消融对照**：虽然论文解释 v1 在三级同时搜上难以推进，但全文未在同一张曲线或表里给出「ArchAgent v1 平铺三层联合搜索」vs「级联顺序（L1D→L2→LLC vs LLC→L2→L1D）」vs「是否开启上游支路异步摘要注入」的受控消融，难以量化级联各组件各自贡献了多少百分比增益。
2. **“硬件可实现性”目前只管住了存储字节数，未自动约束时序、端口数与组合逻辑面积**：`prefetcher_size()` 仅校验存储 state bits（且依赖 LLM 正确编写 mask 与 size 函数并需终稿人工复核），并未接入 RTL 综合、端口争用检查或 L1 1-cycle 关键路径延迟估算；此外 Table II 中 L2 `Q-Value Store` 写成 `5fts. × 18acts. × 16b` 占 `99.0 KB`（表中未展开具体的 tile/tiling 表项乘数），若不看源码难以独立核对每位计算细节。
3. **单核加权偏置与短 trace 代理带来的分布偏移**：阶段 4 把单核低带宽权重加倍（`geomean(lowBW, lowBW, highBW)`），且多核演化用 `12.5M` 短指令代替 `50M` 长指令。这套代理虽然精准推高了单核低带宽（`+4.6%`），但可能诱使预取器在多核 `Graph` 强不规则访存争用下作出错误激进/保守决策，直接造成多核 `Graph` 掉至 `0.9165`。
4. **未披露算力账单且未开源代码**：整体演化耗时长达 **2 个月**（仅阶段 1 L1D 就跑了 44 天、>12,000 次仿真，且论文开头称单次全评估耗时 ≥12 小时，可见背后依赖了极大规模的内部分布式仿真集群），全文未报告总 CPU 核时、API Token 费用，也未开放提示词全集或最终预取器源码，学界难以低成本复现。

---

## 6. 与 Agent 主线的关系

- **在 `Agent/RSI/` 中的定位**：**ArchAgent v2** 是 [AlphaEvolve](../%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/)（`arXiv:2506.13131`）原班核心作者团队（Alexander Novikov、Po-Sen Huang、Matej Balog、Marvin Eisenberger、Sergey Shirobokov、Ngân Vũ）联合 Google 系统/芯片团队及 UC Berkeley（Borivoje Nikolić、Sagar Karandikar 等）在 **2026 年交出的系统级微架构演化实战续作**。它和原版 AlphaEvolve 形成清晰接力：
  - **AlphaEvolve（2025）**：在单步 TPU Verilog RTL 算术简化、Borg 单函数评分与单个 JAX/XLA 算子上验证了代码演化威力，但并未解决“多模块强耦合 + 物理硬预算约束 + 慢速外部模拟器”的系统工程困境；
  - **ArchAgent v1（2026-02）**：把演化闭环接到 ChampSim，攻克单级缓存替换策略，但遇三级预取耦合即触及规模上限；
  - **ArchAgent v2（2026-08）**：用**编译前硬预算拦截（`prefetcher_size()`）+ 级联分治 + 异步跨岛谱系摘要注入**打通了复杂硬件微架构联合演化，在真实学术界硬仗（DPC4 留出集）上击败人工冠军 `BertiGO`。
- **与其他 `Agent/RSI/` 路线的互文**：
  - 与 [ShinkaEvolve](../%5BICLR%202026%5D%20ShinkaEvolve%20%28Sakana%20AI%29%20%E2%9C%85%E2%AD%90/)：ArchAgent v2 暴露出的 `~50%` 淘汰率与 `Mean/Median` 不升反平（Fig. 11–12），正是 ShinkaEvolve 用新颖度拒绝采样和 Bandit 模型调度试图压低的“无效采样浪费”；
  - 与 [SIM](../%5BArxiv%202611.18856%5D%20SIM%20%28Google%20Cloud-DeepMind%29%20%E2%9C%85%E2%AD%90/)、[RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/)：ArchAgent v2 的“跨运行摘要注入（Lineage and Summaries）”用非结构化历史片段做支路信息交换，而 SIM 进一步证明把历史沉淀为“根因-预期-实测成败”结构化记忆、RRSI 把超预算/低分失败也留入负账本，能更有针对性地减少重复踩坑。

---

## BibTeX

来自 arXiv 官方导出（2026-12-03 核对）：

```bibtex
@misc{gonzalez2026archagentv2casestudy,
      title={ArchAgent v2: A Case Study with the Data Prefetching Championship}, 
      author={Abraham Gonzalez and Raghav Gupta and Akanksha Jain and Hanna Alam and Alexander Novikov and Po-Sen Huang and Matej Balog and Marvin Eisenberger and Sergey Shirobokov and Ngân Vũ and Hank Levy and Borivoje Nikolić and Sagar Karandikar and Martin Dixon and Parthasarathy Ranganathan},
      year={2026},
      eprint={2608.09874},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2608.09874}, 
}
```
