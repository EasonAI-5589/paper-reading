# HarnessForge: Joint Harness and Policy Evolution for Adaptive Agent Systems

| 元信息 | |
|---|---|
| **标题** | HarnessForge: Joint Harness and Policy Evolution for Adaptive Agent Systems |
| **作者** | Mingju Chen¹, Can Lv¹, Guibin Zhang³, Heng Chang⁴（Project Lead）, Shiji Zhou¹'²（Corresponding） |
| **机构** | ¹Beijing Advanced Innovation Center for Future Blockchain and Privacy Computing, School of Artificial Intelligence, Beihang University · ²Beijing Academy of Artificial Intelligence (BAAI) · ³National University of Singapore · ⁴Tsinghua University |
| **发表** | **EMNLP 2026（SAC Highlight Award）**（*Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, Oct 24–29, 2026, Budapest, Hungary, pp. 43130–43155 · [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1893/) · [PDF](https://aclanthology.org/2026.emnlp-main.1893.pdf) · [DOI `10.18653/2026.emnlp-main.1893`](https://doi.org/10.18653/2026.emnlp-main.1893)） |
| **arXiv** | [arXiv:2606.01779](https://arxiv.org/abs/2606.01779)（Submitted 2026-06-01） |
| **代码 / 数据** | [GitHub: mingju-c/HarnessForge](https://github.com/mingju-c/HarnessForge)（声明开源执行框架代码、Stage 1–3 元提示词模板、进化后 Harness/LoRA 检查点及严格不重合的训练/评测切分 ID） |
| **类型** | 方法与实证研究论文（将智能体系统形式化为外层 Harness 与内层 Policy 的耦合对，通过故障归因驱动的 Harness 裁剪与 Harness 条件化 LoRA 策略对齐实现多轮协同演化） |

> **当前深度**：完整通读 + 核心图表提取与编号红框标注 + 全文数值交叉核验（通读 **EMNLP 2026 正式版 26 页**全正文 §1–5 及 Appendix A–G，提取 7 张高分辨率核心图表并对其中的总体架构图 `Figure 2`、主实验总表 `Table 1` 与交叉配对兼容性矩阵 `Figure 4` 作零遮挡红框标注；核验了正文/摘要统计增量、矩阵对角与非对角均值及过程费用账单）。

---

## 一句话总结

针对现有自适应智能体研究往往孤立优化外层执行框架（如 ADAS / AFlow / AgentSquare / MaAS / MermaidFlow）或单独训练内层推理策略（如 SFT / RLOO / GRPO）、忽视两者之间 **可执行兼容性鸿沟（Compatibility Gap）** 的问题，本文提出 **HarnessForge**：把智能体系统形式化为受控耦合对 $G = (H, R_\delta)$（其中 $H = (P, A, M)$ 限定为可编辑的规划/动作/记忆控制器代码，基座模型参数 $\theta_0$ 冻结、仅更新轻量级 LoRA 适配器 $\delta$），在每轮演进中先由元代理（GPT-5.5）按「故障定位 $\mathbb{L}_\omega \to$ 档案引导改进简报 $\mathbb{R}_\omega \to$ 候选生成 $\Gamma_\omega \to$ 至多 3 轮烟雾测试修复 $\to$ 两阶段半数帕累托筛选」迭代裁剪出 $|C|=2$ 个优胜 Harness，再**零额外采样地直接复用筛选期的成功轨迹**对各谱系分支独立训练 Harness 条件化 SFT-LoRA 适配器对齐执行习惯。在 **ToolHop、SearchQA（HotpotQA + 2WikiMultiHopQA）、RestBench-TMDB（零专属进化迁移）与 API-Bank（零专属进化迁移）共 5 个数据集 × 2 个小尺寸骨干（Qwen3-4B / Qwen3-8B）** 的 20 项指标上，HarnessForge 相比逐指标最强基线平均提升 **`+3.56%`**（4B 均值 `+4.21 pp`、8B 均值 `+2.90 pp`），在 **TMDB 上最高超强基线达 `+12.00%`**（Qwen3-4B `76.00%` vs GRPO `64.00%`；Qwen3-8B `80.00%` vs RLOO `74.00%`），在 **API-Bank API 准确率平均提升 `+4.96%`**（4B `82.27%` / 8B `78.01%`）、**ToolHop 答案准确率平均提升 `+3.34%`**（4B `52.82%` / 8B `54.87%`）、**SearchQA 总分最高达 `42.83%`**；跨检查点交叉配对矩阵（`Fig. 4`）进一步证实拆散协同演进后的 Harness 与 Policy 会导致 ToolHop 掉点 **`5.9 pp`**（`52.82% → 46.92% / 46.93%`）、API-Bank 掉点 **`5.3–6.1 pp`**（`77.19% → 71.93% / 71.06%`）。

---

## 核心贡献

1. **将智能体自适应优化单元重构为耦合的 Harness–Policy 对（§1, §3.1–3.2, Fig 1–2）**：明确剥离“外部执行协议 $H=(P, A, M)$”与“内部推理适配器 $R_\delta = R_{\theta_0+\delta}$”的适配空间，在资源受限（4B/8B）场景下把双方可执行兼容性作为显式优化目标，取代以往单侧搜索或固定框架微调范式。
2. **故障归因驱动、阶段隔离的受控 Harness 裁剪协议（§3.3, App. C.3–C.4, Tables 5–6）**：提出 $\mathcal{T}_\psi = (\mathbb{L}_\omega, \mathbb{R}_\omega, \Gamma_\omega)$ 三段式元提示裁剪流水线，限制仅修改 `builder.py` 与 `planning/action/memory` 模块接口，结合存档库的**故障相关性 + 帕累托质量双重检索**、接口烟雾测试自动修复（最多 3 次，修复率 `37.50%`、生成成功率 `96.43%`）以及两阶段 `200`-task 半数帕累托淘汰，防止上下文漂移与过拟合短补丁。
3. **基于筛选期轨迹零冗余复用的 Harness 条件化策略对齐（§3.4, App. D, Tables 3 & 5）**：在不新增环境采样轮次的条件下，直接从保留分支的筛选期 rollout 中过滤成功轨迹 $T_k^+$ 拆解为 $(z_t, y_t)$ 步级监督信号并折叠父代适配器 $\mathrm{Mat}(\delta_{\text{parent}}) \oplus \Delta\delta$ 做分支独立 SFT-LoRA，同时验证该对齐算子与 GRPO/RLOO 无关且默认 SFT 在 `12.0K` vs `45.6K` rollout 下具备最优预算性价比。
4. **跨领域评测、兼容性矩阵与全过程可审计实证（§4, Figs 3–5 & 7–12, Tables 1–3 & 9–10）**：在 5 个评测集上取得 17/20 项严格领先与 1 项并列第一，量化拆解出“去掉 Harness 演化（`-6.15` / `-5.00 pp`）”与“去掉策略对齐（`-2.56` / `-3.00 pp`）”的各自贡献、证明小种群保留 $|C|=2$ 较单枝 $k=1$ 末轮均值再涨 `+3.23 pp`，并公开全部过程日志与按分域归类的 5 类典型父子修复轨迹。

---

## 对我们的用处

- **直接可复用的「双侧协同进化 × 受控接口边界」方法论框架**：在自研或迭代多步工具/研究 Agent 时，不应把 Harness 改写做成无边界自由重写全仓代码，而应参考本文 `Table 6` 与 `App. C.4` 把可演进边界锁死在 `Planning / Action / Memory` 三类模块提供者与简单接线契约上，并将「故障定位报告 $\mathbb{L}_\omega$」「参考档案检索简报 $\mathbb{R}_\omega$」「代码生成 $\Gamma_\omega$」与「烟雾测试闭环修复」拆为独立短上下文调用，再把筛选期成功轨迹直接回流做分支专属 LoRA SFT 对齐，能以极低采样预算消除“框架新机制写得出但小模型用不好”的兼容性落差。
- **分域压力诊断与预算全口径核算规范**：`Fig. 7` 揭示不同任务族的修复压力截然不同——API 型任务重在 Action 契约与 schema 预检（如 TMDB `+12.00%` 源自终端路由与防死循环修补），检索多跳任务重在 Planning 查询修正与证据槽绑定，而 Memory 隔离（Memory Quarantine）则作为防脏上下文污染的跨任务稳压器；同时 `Table 9` 提醒我们在对比“外层搜索 + 微调”与“纯强化学习”时，不能只算环境 rollout 次数而忽略元代理诊断（单轮 `$60.14` 中 `84.5%` 花在 Stage 1 长轨迹故障归因）的真实财务开销。
- **EMNLP 2026 SAC Highlight 方法论论文的版式、首图、引言贡献与表格工艺样板**：
  - **严格精确的 9 页主文版面分配**：`p.1–2` 为标题摘要引言（`~1.25` 页）与相关工作（`~1` 页），`p.3–5` 为方法论（`~2.6` 页），`p.6–9` 密集承接全部实验、消融、矩阵分析、案例谱系与结论局限（`~4` 页占主文 `45%`），再把所有长公式推导、完整 Prompt、超参表与过程费用账单沉入 14.5 页附录，主文节奏极度紧凑。
  - **Page 1 右栏单栏 `Figure 1` 钩子**：不放占高较大的通栏大图，而是在首页右栏顶部直接嵌入三阶段（手工静态 → 单侧演化及红条高亮 `Compatibility Gap` → 双侧共演化）竖向对比图，让读者在第一页上半屏 5 秒内理解问题缺口与系统解法，同时保住左栏完整摘要和 `§1 Introduction` 开篇。
  - **Intro 末尾 3 条平行 Bullet 贡献总结**：在 `p.2` 左栏底论证完现有单侧方案的兼容性缺口后，顺接 `Our contributions are summarized as follows:` 给出 3 条句式平行的强动词列表（`We reformulate...` 概念单元重定义 → `We propose HarnessForge...` 机制亮点 → `We evaluate...` 覆盖范围与硬数字 `3.56% / up to 12.0%`），每条控制在 5 行以内、零废话。
  - **高可读性的表格着色与图内视觉图例设计**：`Table 1` 跨 4 组 10 列，不使用复杂竖线分隔方法组，而是采用极淡的三档色阶行底（`pale blue` 搜索式、`soft blue` 训练式、`blue-purple` 本文），并在表注文字里直接用同色高亮色块内联解释；`Table 2` 消融在掉分数值右侧紧跟红色括号 `(↓3.07)` 省去读者横向做减法；`Fig. 4` 在热力图上用橙色粗描边突出主对角配对轨迹，一眼验证“非对角错配皆退化”的核心假说；`Fig. 3b` 在曲线密集区间嵌套放大子图，避免散点重叠遮挡。

---

## 1. 研究动机、三阶段范式演进与问题形式化（§1–3.1, Fig 1, App. A–B）

![Figure 1: Three-stage view of LLM agent adaptation](images/fig1-three-stage-paradigm.png)

*Figure 1（EMNLP 2026 p.1 右栏单栏原图）：LLM 智能体自适应的三阶段演进视图——从手工静态系统、单侧局部演化到 HarnessForge 的双侧协同演进。*

1. **三阶段演进与兼容性缺口（§1, Fig. 1）**：
   - **Stage 1（Fixed Handcrafted Agent System）**：人类专家针对窄任务（Q&A、离线检索）手工固化 `Harness (Planning, Action, Memory)` 与无适配器的冻结 `Backbone`。一旦迁移到多步工具调用、网页检索或有状态多轮环境等异构复杂任务，即触发三大泛化失效：**动作 schema 出错**、**任务拆解错误**、**记忆暴露不足**。
   - **Stage 2（Local Component Evolution）**：现有工作分化为两条互不相交的路线——**Search-style（搜索派）** 冻结模型权重仅靠 Reviser 改外部工作流（ADAS、AFlow、AgentSquare、MaAS、MermaidFlow）；**Training-style（训练派）** 固定外部脚手架仅靠 SFT/GRPO/RLOO 更新策略适配器。两边共同撞上 **Compatibility Gap**：结构更复杂的 Harness 如果超出小模型的指令遵循与协议执行习惯反而报错；更强的内部策略如果困在缺护栏、缺记忆暴露的 Harness 里同样受限。
   - **Stage 3（Harness–Policy Co-Evolution）**：HarnessForge 以「`1. Pair Rollouts → 2. Fault Diagnosis → 3. Harness Tailoring → 4. Update Policy Adapter → 5. Matched Pair Selection`」5 步循环把外层结构与内层策略绑成同一演进单元。

2. **智能体系统与适配目标形式化（§3.1, Eqs. 1–2 & 22–27）**：
   - 论文将完整智能体系统记作受控耦合对：
     $$G = (H, R_\delta), \qquad H = (P, A, M), \qquad R_\delta = R_{\theta_0 + \delta}$$
     其中编辑仅发生在外部执行层控制器 $H$ 的三类正交模块：**Planning ($P$)**（任务拆解、重规划触发、校验步、终止条件与控制顺序）、**Action ($A$)**（工具描述、参数 schema、路由规则、有效性护栏、重试策略与编排）、**Memory ($M$)**（状态键、写入条件、检索规则、摘要格式与对推理器暴露的字段）；基础推理器参数 $\theta_0$ 始终冻结，仅训练轻量级 LoRA 适配器 $\delta$。
   - 在任务批次 $B \subset \mathcal{D}$ 上定义三维最大化适应度向量（`App. C.1, Eq. 22`）：
     $$\mathbf{J}(G; B) = \bigl(\mathrm{Perf}(G; B),\; -\mathrm{Tok}(G; B),\; -\mathrm{Delay}(G; B)\bigr)$$
     在 `ToolHop` 演化阶段采用混合性能 $\mathrm{Perf}_{\text{ToolHop}} = 0.5\cdot \mathbb{1}[\mathrm{AnsCorrect}] + 0.5\cdot \mathrm{PathScore}$；在 `SearchQA` 采用规范化词元级 `F1`；在 `EnvScaler-RL` 采用环境终态后置条件核验通过比例 $\mathrm{Done}(\tau, x)$。

3. **严格隔离的数据池与 5 个评测基准（§4.1, App. B.1–B.3）**：
   - **训练/演化池（3,800 题，3.8K）**：由 `2.0K EnvScaler-RL`（有状态多步交互）+ `0.8K ToolHop`（多跳工具链）+ `1.0K 离线 QA 与本地语料检索`（NQ、HotpotQA、2WikiMultiHopQA 固定本地文档集）拼成，通过非重叠 split ID 与规范化题干去重与所有测试集严格隔离。
   - **4 大评测族 / 5 个留出测试集**：① **ToolHop**（`N=195` held-out）：报最终答案正确率 `Ans.` 与中间子目标覆盖率 `Path`；② **SearchQA**（`HotpotQA` + `2WikiMultiHopQA` 离线本地文档检索）：报两子集 F1 及宏平均 `Overall`；③ **RestBench-TMDB**（`N=100`，**零专属演化迁移评测**）：报终态满足率 `Succ.` 与有序子序列路径匹配率 `Path`；④ **API-Bank**（`N=114`，**零专属演化迁移评测**）：报全轨迹与终答成功率 `Succ.`、LCS 路径 F1 `Path` 及对齐后函数名+参数等价准确率 `API.`。所有 Search-style 与 HarnessForge 在 TMDB 和 API-Bank 上**均从 ToolHop 演化出的产物出发**，仅替换目标 API 包装器与动作 schema，不触碰目标测试集（`App. E.2`）。

---

## 2. HarnessForge 协同演化机制：故障归因裁剪 × 血统对齐（§3.2–3.4, Fig 2, Tables 4–6, App. A & C–D）

![Figure 2 编号红框标注](images/annotated/fig2-coevolution-workflow-boxes.png)

*Figure 2（EMNLP 2026 p.3，编号红框标注版；[原图](images/fig2-coevolution-workflow.png)）：HarnessForge 三轮协同演化总体工作流。*

- **`[1]` 左侧 `Adaptation Space`（双层适配空间与任务流定义）**：明确把问题空间拆为上部可控三元组 $H=(P, A, M)$、中部 $G=(H, R_\delta)$（冻结 `Backbone` $\theta_0$ + 轻量 `Adapter` $\delta$），以及下部携带「Query/goal、Tool interface、Environment state、Evaluation signal」的批次演化流 $\{B_k\}$。
- **`[2]` 中部 `Meta-adaptive Joint evolution`（三轮树状谱系与并存种群）**：从初始手工系统 $(H_0^{(0)}, R_0^{(0)})$ 出发（$r=0$），经过 $r=3$ 轮演进，每轮保留 $|C|=2$ 个父代谱系分支（如 Round 1 生成 $H_1^{(1)}, H_2^{(1)}$ 后对齐出 $R_1^{(1)}, R_2^{(1)}$；Round 2 扩出 4 支后帕累托保留 2 支或继续分化；图中绿色箭头代表不改权重的 Harness 演化、蓝色箭头代表固定 Harness 下的策略对齐），同时由右上 `Scaffold Archive` $Z^{(r)}$ 持久化所有历史候选的设计摘要、故障报告与评估向量。
- **`[3]` 右侧 `Harness Tailoring` + `Policy Alignment`（单轮双阶闭环引擎）**：
  - **上半部分 — 三段式元代理裁剪 $\mathcal{T}_\psi = (\mathbb{L}_\omega, \mathbb{R}_\omega, \Gamma_\omega)$（`§3.3 & App. C.4`）**：元代理（GPT-5.5）并不在单个超大 prompt 里一步生成代码，而是解耦为三个隔离契约阶段以防止长轨迹噪声干扰：
    1. **Phase I Fault Attribution ($\mathbb{L}_\omega$)**：联合审查当前 Harness 源码（`builder.py`、`planning/action/memory_module/provider.py`）与失败轨迹，禁止笼统归因“模型不会推理”，强制把主失效模式按模块归属拆解为 `[Planning]`/`[Action]`/`[Memory]`/`[Builder]`/`[Interface]`/`[Avoid]`/`[Preserve]` 约束清单，并以 `READY_FOR_IMPROVEMENT_DIRECTION` 信号收尾。
    2. **Phase II Archive-Guided Improvement ($\mathbb{R}_\omega$)**：基于**故障相关性 + 帕累托前沿质量**从档案库 $Z^{(r)}$ 检索 exemplar，输出只决策模块归属与复用/规避方向的改进简报 $I_{H_i}^{(r)}$（明确不写代码），防止过拟合单题补丁。
    3. **Phase III Refine & Smoke-Test Repair ($\Gamma_\omega$)**：为每个活跃父代生成 $K_{\text{gen}}=8$ 个独立自洽候选包（暴露统一入口 `build_agent_from_context(context)`），先过轻量接口/导入/schema 烟雾测试，失败者带报错轨迹退回元代理修复（最多 $N_{\text{retry}}=3$ 次，超限直接丢弃不耗 rollout 预算）；随后对通过候选执行**两阶段半数帕累托筛选（`App. C.4.5`）**：每阶段在 200 题新子集 $B_{r,t}$ 上评估 $\mathbf{J}(G_H; B_{r,t})$ 并用帕累托支配排序（同级按主性能指标打破平局），`8 → 4 → 2` 筛出 $|C|=2$ 个幸存 Harness，再在当轮剩余任务（每轮演化总 batch 约 `1.2K` 题）上补齐完整评估。
  - **下半部分 — Harness 条件化策略对齐 $\mathcal{E}_\eta$（`§3.4 & App. D`）**：
    - **谱系独立初始化**：当同一父代分裂出多个幸存子 Harness 时，为每支复制独立父代状态并折叠融合父代 LoRA：$\delta_k^{(r+1)} = \mathrm{Mat}(\delta_{\text{parent}(k)}^{(r)}) \oplus \Delta\delta_k^{(r+1)}$，确保兄弟分支不再共享可训练参数。
    - **零额外采样的轨迹复用**：直接提取筛选与补齐阶段收集到的 rollout 池 $T_k^{(r+1)}$ 中满足评测器成功判据 $S(\tau_x)=1$ 的成功轨迹 $T_k^+$，按步拆成条件化决策对 $z_t = (x, H_k^{(r+1)}, o_{\le t}, m_t, a_t) \to y_t$（含推理步、工具调用、记忆读写或最终答复），使用 SFT 损失（LoRA 作用于 Attention + MLP 投影层，`rank=8, alpha=16, dropout=0.05, lr=2e-6, 1 epoch`）训练 $\Delta\delta_k^{(r+1)}$。

---

## 3. 主实验对比、消融与方法无关性验证（§4.1–4.4, Tables 1–3 & 7–10, Fig 3, App. E–G）

![Table 1 编号红框标注](images/annotated/table1-main-results-boxes.png)

*Table 1（EMNLP 2026 p.6，编号红框标注版；[原表](images/table1-main-results.png)）：在 Qwen3-4B 与 Qwen3-8B 上跨 4 大基准族 10 项指标对比 5 套搜索式基线、3 套训练式基线与 HarnessForge。*

- **`[1]` Qwen3-4B 域内演化基准（ToolHop & SearchQA）全面领先**：搜索派基线虽经 30 次以上生成/百次组合搜索（如 ADAS 40.00、MermaidFlow 44.62），仍大幅落后于训练派（GRPO 49.74）；HarnessForge 进一步把 ToolHop `Ans./Path` 推升至 **`52.82% / 68.10%`**（超最强基线 GRPO `+3.08 / +1.69 pp`），SearchQA 整体 F1 达 **`42.00%`**（HotpotQA `42.00%` 领先 SFT `36.67%` 达 `+5.33 pp`，2Wiki `42.00%` 略低于 GRPO 的 `43.33%`）。
- **`[2]` 跨工具环境零演化迁移（TMDB & API-Bank）爆发最大收益**：当把 ToolHop 演化的 Harness 迁移至未参与搜索的 REST API 环境时，纯搜索式基线在 TMDB Succ. 仅 `32%–45%`，纯训练式基线停在 `61%–64%`（4B）与 `69%–74%`（8B），而 HarnessForge 在 Qwen3-4B 上一举拉到 **`76.00%`（`+12.00 pp`）**、Path **`85.10%`**，API-Bank 达到 **`77.19% / 80.07% / 82.27%`**；在 Qwen3-8B 上 TMDB 再创 **`80.00% / 88.75%`**，API-Bank 三项均刷新 SOTA（`74.56% / 78.22% / 78.01%`）。
- **`[3]` Qwen3-8B 域内稳健扩张与局部并列/微负点**：HarnessForge 在 8B 上拿下 ToolHop Ans. **`54.87%`**（`+3.59 pp`）与 SearchQA Overall **`42.83%`**（2Wiki `44.33%` 领先 `+2.33 pp`、Hotpot `41.33%` 与 GRPO 并列）；仅 ToolHop Path `74.05%` 略逊于 GRPO 的 `75.62%`（`-1.57 pp`）。值得一提的是，4B 的 API-Bank 绝对分数（`77.19 / 80.07 / 82.27`）整体略高于 8B（`74.56 / 78.22 / 78.01`）。

### 模块消融、训练器解耦与元代理敏感度

| Round | Variant | ToolHop (Ans.) | SearchQA (Overall F1) |
|---|---|---|---|
| Round0 | Vanilla | 41.03 | 34.33 |
| Round1 | HarnessForge / `-w/o Harness Evo.` / `-w/o Policy Evo.` | **46.15** / 43.08 (`↓3.07`) / 44.62 (`↓1.53`) | **38.67** / 35.67 (`↓3.00`) / 36.33 (`↓2.34`) |
| Round2 | HarnessForge / `-w/o Harness Evo.` / `-w/o Policy Evo.` | **50.77** / 44.62 (`↓6.15`) / 48.72 (`↓2.05`) | **40.33** / 36.33 (`↓4.00`) / 38.33 (`↓2.00`) |
| Round3 | HarnessForge / `-w/o Harness Evo.` / `-w/o Policy Evo.` | **52.82** / 46.67 (`↓6.15`) / 50.26 (`↓2.56`) | **42.00** / 37.00 (`↓5.00`) / 39.00 (`↓3.00`) |

*Table 2 转录（EMNLP 2026 p.6）：Qwen3-4B 模块逐轮消融显示 Harness 裁剪是主导驱动力（Round 3 拔除掉分 `6.15 / 5.00 pp`），而策略对齐随轮次推进缺口同步扩大（`1.53 → 2.56` 与 `2.34 → 3.00 pp`），证明单侧迭代会不断放大兼容性天花板。*

![Figure 3: Framework analysis](images/fig3-framework-analysis.png)

*Figure 3（EMNLP 2026 p.7）：左 `(a)` 展示每轮保留 Harness 数量 $k \in \{1, 2, 3\}$ 的敏感度；右 `(b)` 展示不同执行 rollout 预算下的帕累托前沿对比。*

- **保留种群规模敏感度（§4.4, Fig. 3a）**：单枝贪心保留（$k=1$）过早丧失结构多样性，末轮从 $k=1$ 扩到 $k=2$ 在 ToolHop / SearchQA / TMDB / API-Bank 上分别带来 `+3.6 / +0.7 / +6.0 / +2.6 pp` 增益（均值 `+3.23 pp`）；再扩到 $k=3$ 仅微弱提升（如 TMDB `76.0 → 77.0`、API-Bank `77.2 → 79.0`，ToolHop 持平 `52.8`）且稀释选择压，故正文默认 $|C|=2$。
- **预算–性能帕累托前沿与优化器无关性（§4.4, Fig. 3b, Table 3 & App. F.1 Table 9）**：在只计入环境交互 rollout 的坐标下，HarnessForge 在 4 个基准组各预算档位上始终贴着帕累托上边界运行；下表转录 `Table 3`（固定单分支追踪对比）与 `Table 10`（单轮元代理替换）：

| 对照维度 | 配置 / 轮次 | ToolHop Ans. | ToolHop Path | API-Bank Succ. | API-Bank Path | API-Bank API. | Rollout 预算 / 元代理费用 |
|---|---|---|---|---|---|---|---|
| **Table 3（训练器替换 · R1）** | SFT / GRPO / RLOO | 45.13 / 45.64 / **46.67** | 60.66 / 59.49 / **61.17** | 69.30 / **70.18** / **70.18** | 74.85 / **76.02** / 75.73 | 73.05 / **74.47** / 73.76 | `2.40K` / `7.20K` / `7.20K` |
| **Table 3（训练器替换 · R3）** | SFT / GRPO / RLOO | 50.77 / **52.31** / 51.28 | 65.87 / **67.32** / 66.45 | 71.05 / 71.93 / **72.80** | 76.90 / 77.78 / **79.09** | 75.18 / 75.18 / **76.60** | `12.00K` / `45.60K` / `45.60K` |
| **Table 10（元代理敏感度）** | Vanilla（R0） | 41.03 | 56.07 | — | — | — | — |
| **Table 10（GPT-5.5 R1）** | Harness-only / **HarnessForge** | 45.13 / **46.15** | 63.90 / **64.99** | — | — | — | `10.6M` tok / **`$60.14`** |
| **Table 10（GPT-5.4-mini R1）** | Harness-only / **HarnessForge** | 42.05 / **43.59** | 61.22 / **62.50** | — | — | — | `18.1M` tok / **`$15.30`** |

  - `Table 3` 表明 HarnessForge 并不绑死 SFT：换成 GRPO/RLOO 后 R3 上限还能继续冲高（ToolHop `52.31`、API-Bank Succ. `72.80`），但 rollout 消耗增至 **3.8 倍（`45.60K` vs `12.00K`）**。
  - `Table 9`（`App. F.1`）披露单轮元代理真实成本：每轮平均调用 `3.43` 次元代理阶段流水线、输入 `10.35M` tokens / 输出 `0.298M` tokens、墙钟耗时 `33.43 min`，总计 **`$60.14/round`**（合 ~`$7.5`/候选），其中 **Stage 1 故障归因独占 `$50.80`（`84.5%`）**（Phase II 仅 `$0.28`、生成 `$6.21`、烟雾修复 `$2.80`）；换用廉价 `GPT-5.4-mini` 可把单轮账单降至 `$15.30`（虽绝对分低约 `2.5–3.1 pp`，策略对齐仍能稳定叠出 `+1.54 / +1.28 pp` 协同增幅）。

---

## 4. 兼容性实证、三轮演化谱系与分域故障分布（§4.4–4.5, Figs 4–5 & 7–12, App. G.2–G.3）

![Figure 4 编号红框标注](images/annotated/fig4-compatibility-matrix-boxes.png)

*Figure 4（EMNLP 2026 p.8，编号红框标注版；[原图](images/fig4-compatibility-matrix.png)）：跨检查点（`Base → R1_A1 → R1_A2 → R2_A1 → R2_A2 → R3_A1 → R3_A2`）7×7 Harness × Policy 交叉配对矩阵。*

- **`[1]` ToolHop 兼容性矩阵（Fig. 4a）**：沿橙色对角线（同检查点配对），成功率从 `Base (41.03%)` 稳步爬升至 `R3_A2 (52.82%)`，且末格 `52.82%` 同为其所在行与所在列最高值。一旦将最终 Harness `R3_A2` 配给过往 Policy（最顶行前 6 格），均值跌至 **`46.92%`**（甚至配 `R1_A1` 掉回 `43.08%`）；反过来把最终 Policy `R3_A2` 配给早期 Harness（最右列下 6 格），均值亦仅有 **`46.93%`**（配 `Base` 仅 `41.54%`）。两者均比协同终配低 **`5.9 pp`**，直接否定了“只是单边偶然搜到或训出了通用强者”的替代解释。
- **`[2]` API-Bank 迁移兼容性矩阵（Fig. 4b）**：在零目标域进化条件下仍呈现完全一致的协同耦合——对角线从 `69.30%` 升至 **`77.19%`**；末代 Harness 配旧策略行均值 **`71.93%`**（`-5.26 pp`）、末代策略配旧 Harness 列均值 **`71.06%`**（`-6.13 pp`），说明不仅 Harness 结构可迁移，Policy 对该 Harness 协议的耦合适配本身同样能跨 API 域迁出。

![Figure 5: Representative ToolHop lineage](images/fig5-toolhop-lineage.png)

*Figure 5（EMNLP 2026 p.9）：ToolHop 代表性谱系在 3 轮 6 个半轮节点（`Round 0 → 0.5 → 1 → 1.5 → 2 → 2.5 → 3`）上的逐级演进机制与增量曲线。*

- **ToolHop 三轮交替演化谱系（§4.5, Fig. 5）**：
  - **Round 1（工具接地与约束提示）**：`Schema-Guarded Harness` 加入工具契约说明、调用前 schema 预检与连续失败冷却机制，`Observation-Grounded Memory` 禁用无依据直接答复并暴露任务约束提示（`Δ +2.14%`）；随后基于 `223` 条成功样本做 1 epoch SFT-LoRA（`lr 2e-6`）再涨 `Δ +1.57%`。
  - **Round 2（证据账本与支持记录验真）**：`Evidence-Ledger Planning` 为子目标建立显式证据槽并跟踪可变任务字段，`Support-Record Finalization` 强制最终答复绑定来源工具/步骤支持记录而非表层字符串截糊（`Δ +2.51%`）；再用 `148` 条样本对齐适配器续涨 `Δ +2.10%`。
  - **Round 3（拓扑/阶段感知的失败恢复记忆）**：`Failure-Aware Memory Retrieval` 按任务拓扑和执行阶段检索紧凑恢复经验与历史纠错轨迹（`Δ +0.94%`），再以 `268` 条样本微调收尾（`Δ +1.11%`），形成「工具纠错 → 证据闭环 → 经验复原」逐层递进。

![Figure 7: Fault and improvement-signal distribution](images/fig7-fault-distribution.png)

*Figure 7（EMNLP 2026 p.24, Appendix G.2）：5 个评测集经行内归一化后的故障与改进信号分布热力图，横轴归并为 `Planning`（蓝）、`Action`（橙）与 `Memory`（粉）三大模块。*

- **分域故障压力分布与五类典型案例（App. G.2–G.3, Figs. 7–12）**：
  - **API 密集型（API-Bank / TMDB）**：`Action` 信号占统治地位，集中在 `terminal contract`（`23.2% / 25.1%`）、`support record`（`17.8% / 16.6%`）、`API fmt contract`（API-Bank 独有 `15.8%`）以及 `repetition/loop` 与 `schema/guard`（TMDB `9.0% / 8.2%`），对应 `Case 2（Fig. 9）` 强制 `GetUserToken → DeleteAccount` 认证删除路由与输出契约修复，以及 `Case 5（Fig. 12）` 直接路由 `/tv/{tv_id}` 避免反复查季详情超时。
  - **检索多跳型（HotpotQA / 2Wiki）**：`Planning` 中的 `current search`（`17.3%`）与 `search + support`（`14.9% / 13.9%`）显著抬升，对应 `Case 1（Fig. 8）` 用实体证据槽阻止无检索直接猜答、`Case 3（Fig. 10）` 修复检索查询漂移避免死循环重复检索旧词。
  - **多跳工具链（ToolHop）**：`multi-hop chain`（`15.7%`）与 `multi-hop + support`（`12.9%`）主导，对应 `Case 4（Fig. 11）` 在保留 `source → intermediate → transform` 链路的同时靠 `schema_preflight` 自动修正日期格式 `16 November 1606 → 1606-11-16`。
  - **Memory 模块角色**：`MQ` 与交叉项占比较小（单项 `2.6%–6.8%`），普遍伴随 `support/search/multi-hop` 成对出现——发挥**Memory Quarantine（记忆隔离）**作用，限制旧记忆只可指导流程而不允许越权充当当前题目事实依据。

---

## 局限性与审视

1. **实验规模局限与小模型假设依赖**：正文与实验仅验证了开启确定性解码（`temp=0`）且**关闭显式思考模式（Qwen3 thinking disabled，App. E.2）**的 `Qwen3-4B` 和 `Qwen3-8B` 两个较小权重骨干。正如 `Limitations` 坦承，小模型在结构化控制协议下对外部脚手架的依赖极强，该套幅度高达 `+3.56%–12.0%` 的协同红利能否等比例迁移到更强的前沿大模型（或高自主长 CoT 推理模型）上尚未证实。
2. **Rollout 成本图（`Fig. 3b`）未把元代理高额费用与算力并账**：`App. E.1` 声明把元代理调用成本作为“实现开销”排除在 rollout 预算统计之外；但 `Table 9` 实测单轮 GPT-5.5 耗费 `10.35M` 输入 tokens 与 **`$60.14`**（3 轮约 `$180`），而纯权重强化学习基线（SFT/GRPO/RLOO）零元代理开销。因此在预算严格对齐的工程比较中，仅靠横轴环境 rollout 数画出帕累托优胜并不代表全链路经济成本同步领先。
3. **`Table 1` 跨骨干倒挂现象与 `Table 3` vs `Table 1` / `Fig. 5` 数值口径细微差异**：
   - `Table 1` 中 `API-Bank` 三列在 4B 上的绝对分数（HarnessForge `77.19 / 80.07 / 82.27`，GRPO `71.93 / 76.46 / 75.18`）反而普遍高于 8B（HarnessForge `74.56 / 78.22 / 78.01`，GRPO `69.30 / 74.71 / 73.76`），论文未对 8B 在 API-Bank 上退步的原因给出归因拆解。
   - `Table 3` 中 `Round 3 SFT` 的 ToolHop Ans. 为 `50.77`、API-Bank Succ. 为 `71.05`（预算 `12.00K`），低于主表 `Table 1` 的 `52.82 / 77.19`，主要反映单分支可控预算（`k=1`）与主配置双分支帕累托保种（`|C|=2`、`Fig. 3b` 约 `~17.5K` total rollouts）的口径区别，但正文未明确对照解释两者落差。
   - `Fig. 5` 六个步进增量之和 `2.14 + 1.57 + 2.51 + 2.10 + 0.94 + 1.11 = +10.37%`，若以 `41.03%` 起算只到 `51.40%` 而非 `52.82%`（且 `N=195` 的纯 `Ans.` 分辨率为 `0.5128%` 整数倍），推测 `Fig. 5` 纵轴 `Performance` 使用的是含 `PathScore` 的混合演化指标或验证集度量而未在图轴标注清楚。
4. **演化数据构成与受限代码修改空间**：3.8K 训练池中占比最大的是 `2.0K EnvScaler-RL`（占 `52.6%`），但评测表 `Table 1` 却未列 `EnvScaler` 留出测试栏；同时 `TMDB` 与 `API-Bank` 属于从 ToolHop 迁移而非各自原域协同演化的结果。此外，`App. C.3` 将编辑严格限制在既有控制器模板 `P/A/M` 内，尚未覆盖自由仓级代码重写、自建新工具或自演化验证器。
5. **轻微排版细节瑕疵**：`Fig. 1` Stage 3 标题混用了全角中文冒号 `：` 与全角括号 `（A）/（D）`（且图注未解释 `A/D` 缩写含义）；`Fig. 2` 左上出现 `Encode\Store` 反斜杠及标题中 `Joint evolution` 小写首字母；`Table 1` 图注首词 `pale blue` 句首未大写。

---

## BibTeX

> 注：EMNLP 2026 官方 ACL Anthology DOI 为 `10.18653/2026.emnlp-main.1893`（不含 `v1/` 后缀）。

```bibtex
@inproceedings{chen-etal-2026-harnessforge,
    title = "{H}arness{F}orge: Joint Harness and Policy Evolution for Adaptive Agent Systems",
    author = "Chen, Mingju  and
      Lv, Can  and
      Zhang, Guibin  and
      Chang, Heng  and
      Zhou, Shiji",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.1893/",
    doi = "10.18653/2026.emnlp-main.1893",
    pages = "43130--43155",
    ISBN = "979-8-89176-459-0"
}
```
