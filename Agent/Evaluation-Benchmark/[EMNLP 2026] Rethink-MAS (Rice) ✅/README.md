# Rethinking the Evaluation of Efficiency Methods for Multi-Agent Systems

| 元信息 | |
|---|---|
| **标题** | Rethinking the Evaluation of Efficiency Methods for Multi-Agent Systems |
| **作者** | Jiamu Zhang\*¹, Lingxi Zhang\*¹, Pengjun Lu\*², Qiyue Zhang¹, Yu-Neng Chuang¹, Zhengchen Li¹, Shuai Xu², Vipin Chaudhary², Hanjie Chen¹（共同一作 `*`；通讯 `{mz81, hanjie}@rice.edu`） |
| **机构** | ¹Rice University · ²Case Western Reserve University |
| **发表** | **EMNLP 2026 Outstanding Paper**（*Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, pages 18527–18562 · October 24–29, 2026, Budapest, Hungary · [ACL Anthology](https://aclanthology.org/2026.emnlp-main.798/) · [PDF](https://aclanthology.org/2026.emnlp-main.798.pdf) · DOI: `10.18653/2026.emnlp-main.798`） |
| **arXiv** | [arXiv:2609.05933](https://arxiv.org/abs/2609.05933)（2026-09-05 提交） |
| **代码 / 数据** | [GitHub: chili-lab/rethinking-mas-efficiency-eval](https://github.com/chili-lab/rethinking-mas-efficiency-eval) |
| **类型** | 评测基准与实证诊断论文（受控 MAS 压缩/剪枝方法统一诊断框架：38 单元 Anchor-plus-one-axis 网格 × 5 种主流方法 × 匹配随机剪枝对照 × 结构指纹与失败归因） |
| **Zotero** | 待补录（按本次任务约定暂未操作 Zotero） |

> **当前深度**：完整通读 + 核心图表提取与编号红框标注（2026-12-13 通读 **EMNLP 2026 正式版全 36 页**正文 §1–5 与全部附录 Appendix A–E / Tables 1–41；提取 7 张 220-DPI 高分辨率原图/原表，并对 Figure 1、Figure 2 与 Table 1 完成零遮挡编号红框标注）。

---

## 一句话总结

针对现有大语言模型多智能体系统（MAS）剪枝与拓扑优化论文普遍存在“各用各的提示词、初始拓扑、底座模型与计费口径（无法跨方法对比）”以及“在单智能体或随机剪枝就能保分的非 MAS 刚需场景中虚夸收益（easy pruning）”两大隐患，本文构建了一个**全要素受控、单轴扰动可归因的 38 单元诊断基准**，在统一固定骨干模型（`Qwen3-4B-Instruct-2507` / `Llama-3.1-8B-Instruct` / `Qwen2.5-Coder-7B-Instruct`）、10 类定型智能体注册表、节点固定角色映射与严格观察白名单的 `AutoGen graph-flow` 运行时下，对 **AgentPrune、AgentDropout、AGP、DAGP、GPTSwarm** 五类代表方法与同结构预算随机剪枝进行头对头复测。结果显示：**五种方法在 20 个主网格单元上相对未压缩 MAS 的平均精度变化反而不如随机剪枝（`−0.77 pp` vs `−0.44 pp`，仅 `12/25` 次按拓扑胜出随机基线）**；所谓“大幅省钱”大量源自 **AGP 在 `74%` 单元上直接触发图坍塌**（删光所有原始工作节点只留终端聚合器，导致 HumanEval 暴跌至 `−17.39 pp`、工具增强任务 HotpotQA 暴跌 `−10.0 pp`、Oracle 跌 `−5.75 pp`），或由**旧指标仅算图边传输 token（`Tok_edge`）掩盖了额外决策节点带来的真实 API 账单暴涨**（AgentPrune 跨全部 20 主网格单元实际 Prompt Tokens 全为正增 `+0.98K` 至 `+3.50K`，38 单元均值 `+1.67K`）；MMLU-500 五次独立重跑的标准差达 **`0.6–2.1 pp`**，除过度冗余的 FC 拓扑外，Star 上的收益置信区间全部与未压缩基线重叠。

---

## 核心贡献

1. **揭示 MAS 效率评测的两大效度威胁（§1, §4.2, Fig 1, Table 2）**：将讨论从“精度–成本权衡”转向“评测有效性（Evaluation Validity）”，首次系统实证现有方法在非受控设定与非 MAS 刚需任务上存在严重的“易剪枝偏差（easy pruning）”——在 6-agent 设定下仅做同预算随机剪枝平均可得 `74.29%`，优化方法均值仅 `75.04%`（`Mean Δ = +0.76`，Fig 1），计入 GPTSwarm 后整体相对未压缩原图反为 `−0.77 pp`（低于随机剪枝的 `−0.44 pp`，Table 2）。
2. **提出四元组契约与单轴扰动（Anchor-plus-one-axis）受控诊断基准（§3, App. C, Fig 2, Tables 5–14）**：将系统形式化为 $\text{MAS}=(\mathcal{T},\mathcal{A},\mathcal{L},\mathcal{H})$，其中拓扑 $\mathcal{T}=(S,D,Z)$ 显式拆分为空间边掩码 $S$、跨轮时序边掩码 $D$ 与节点激活掩码 $Z$；通过固定节点索引角色（防静默角色错位）、10 类不可扩展的共享智能体注册表、固定骨干 LLM 与运行时逐源消息过滤白名单，以 `Star (n=6, r=2, no tool)` 为锚点每次仅扰动**单一轴**（初始拓扑 / 规模 `n` / 深度 `r` / 3 档验证工具阶梯）构建 38 个可因果归因评测单元。
3. **拆解部署真实成本与结构指纹，定位三类典型失效与单一有效机制（§3.3, §4.2, App. D, Tables 1, 3, 10, 38）**：并行度量面向 API 账单的 **Prompt Tokens（`Tok_prompt`）** 与传统图通信量 **Edge-passing Tokens（`Tok_edge`）**，揭示两者符号可完全背离；进一步以 `Table 3` 与 `Table 38` 提取全网结构指纹，精准刻画三类结构性故障——**关键瓶颈切断**（F1: GPTSwarm/Chain/GSM8K 仅删 2 条边即致精度崩塌 `−86.27 pp`）、**聚合器开销反噬**（F2: AgentPrune 追加决策节点使 Prompt Tokens 净增 `+1.67K`）与**图坍塌**（F3: AGP `74%` 坍塌率），并证明唯一稳健的正收益机制是**保守裁撤单个冗余 `(agent, round)` 激活（`ΔActive n.r. = −1`，S1）**。
4. **跨执行模式、统计方差与工具链多跳推理的鲁棒性审计（App. B.4 & E.1–E.3, Tables 37, 39–41）**：核验自适应方法（AGP / DAGP）在“蒸馏固定拓扑”与“原生逐题动态图”下结论一致（`Table 39`）；通过 MMLU-500 $N=5$ 独立重复实验测得 `0.6–2.1 pp` 方差并证伪多数亚 2 分微弱提升的统计显著性（`Table 40`）；并在工具阶梯（`Table 37`）与第五任务族 HotpotQA（`Table 41`）中证明“无工具时最省 token 的方法在接入外部验证/检索工具时掉分最惨”。

---

## 对我们的用处

- **把“同预算随机剪枝基线 + 坍塌率/工具通路留存率”设成多智能体与 Harness 效率评测的必检门禁**：`Table 2`（平均 `−0.77` 不如随机 `−0.44`）与 `Table 37/41`（AGP 在 Oracle 掉 `−5.75 pp`、HotpotQA 掉 `−10.0 pp`）证明，在过度冗余的起始结构上仅靠“删边不掉分”无法证明方法有效。自建或复核多智能体优化/进化实验时，必须同时纳入：① 同结构预算随机剪枝对照；② `Single-agent` 下界对照（剔除本来就不需要协作的任务）；③ `Collapse` 比例与关键工具/验证节点留存诊断，防止优化器靠“退化成单步推理或绕开昂贵验证器”刷出虚假效率。
- **区分面向真实账单的 `Prompt Tokens` 与内部图流量 `Edge Tokens`，并补齐重复运行置信区间**：`AgentPrune` 在 38 个单元上呈现出 `ΔTokPass = −0.37K`（表面省通信）却 `ΔTok = +1.67K`（实际 API prompt 变贵）的逆向分裂，根因是新增终端汇总节点会重复拼接上游全部发言；而 `Table 40` 的 `0.6–2.1 pp` 运行方差也表明单次跑分中 `< 2 pp` 的微涨多属噪声。未来汇报系统/脚手架效率时，应直接以累计 Prompt/Completion Token 与工具调用次数为主要开销口径，并对关键对照组补做多次重复运行的 95% CI 检验。
- **EMNLP Outstanding Paper 级实证诊断写作、“固定全要素单轴扰动（Fixed-Everything-Vary-One）”与“锚点增量表格（Delta-vs-Reference）”范式借鉴**：本文没有提出新模型或新剪枝算法，纯靠研究设计严谨性与表达清晰度斩获杰出论文，其写法有三大可直接复用的高阶工程美学——
  1. **问题升维与视觉首图钩子**：开篇即用 `Figure 1` 仅画四组柱状图与 `Mean Δ = +0.76` 虚线框，两秒钟建立“现有方法几乎赢不了随机剪枝”的强认知冲击；
  2. **固定全要素、单轴扰动（Anchor-plus-one-axis）**：不贪多求全做笛卡尔积大杂烩，而是先锁死 `Star (n=6, r=2, no tool)` 锚点与四元组接口，每次只改一个变量（拓扑/人数/轮数/工具），使任何相邻单元的指标变化都拥有唯一因果解释，同时把方法与宿主框架的接口写死为 `M : MAS × TrainSplit -> MAS`；
  3. **基准行加符号增量表（`Table 1`）**：在多任务×多基线主表中，仅用**斜体加 `†` 的基准行**（顶部 `Single-agent` 与各拓扑块首行 `Uncompressed`）给出绝对准确率与绝对 token，其余方法行全部直接打印带正负号的 `ΔAcc` 与 `ΔTok` 并加粗块内最优，读者无需心算减法即可瞬间对齐“相对未压缩基线到底赚了还是赔了”；同时在正文保留最克制的 9 页核心叙事，把 38 单元完整表、代码与原论文实现不一致的法医审计（`App. B.4`）、及 `Q1–Q4 + F1–F3/S1` 结构归因沉入高可读性附录。

---

## 1. 背景、核心质疑与评测有效性危机（§1–2, Fig 1, Table 2）

![Figure 1 编号红框标注](images/annotated/fig1-random-pruning-gap-boxes.png)

*Figure 1（EMNLP 2026 p.18528 编号红框标注；[原图](images/fig1-random-pruning-gap.png)）：6-agent 设定下 4 种 MAS 剪枝方法与同剪枝率随机剪枝（Random prune）在 5 种初始拓扑 × 4 项任务上的平均准确率对比（GPTSwarm 因单格极端坍塌单独列于 Table 2）。*

- **`[1]` AGP（`71.45%` vs `73.21%`）**：虽然 `Optimized MAS` 比同剪枝率随机剪枝高 `1.76 pp`，但这是建立在大幅删点导致双双掉分（远低于其余方法 `75%+` 的基准线）的前提下，且其在编码和工具任务中伴有剧烈坍塌。
- **`[2]` AgentPrune / AgentDropout / DAGP 三强贴身肉搏**：`AgentPrune`（`75.33%` vs `75.51%`，仅差 `+0.18 pp`）与 `AgentDropout`（`75.48%` vs `75.35%`，**反输随机剪枝 `-0.13 pp`**）几乎完全被同预算随机剪枝追平；仅 `DAGP`（`74.89%` vs `76.10%`）拉开 `+1.21 pp` 差距。
- **`[3]` 总体均值框（`Mean Δ = +0.76`）**：跨 4 方法均值仅从随机剪枝的 `74.29%` 微升至 `75.04%`，直接引出全文核心论点——在未经筛选的场景里，“保留准确率”测出来的往往是任务本身对多智能体不敏感（*easy to prune*），而非优化算法找到了更优协作结构。

作者随后在 §1–2 指出此前评测体系的**两重污染源**：
1. **非受控的比较环境（Uncontrolled setup differences）**：过往 5 类主流 MAS 压缩方法——学习边存在概率的 **GPTSwarm**（Zhuge et al., 2024）、按 token 预算剪枝空间/时序边的 **AgentPrune**（Zhang et al., 2024）、两阶段整节点剪枝的 **AgentDropout**（Wang et al., 2025）、按输入自适应预测剪枝掩码的 **AGP**（Li et al., 2025a）与按难度分类动态剪枝的 **DAGP**（Wang and Tong, 2025）——在原论文中各用各的提示词工程、私定 Agent 类、初始通信图、LLM 骨干和 token 统计口径，无法区分收益究竟来自算法还是更好的默认脚手架。
2. **非 MAS 刚需设定（Non-MAS-demanding settings）**：若未压缩 MAS 相比单智能体（`Single-agent`）并无明显增益，或当前拓扑本身充满冗余边（如全连接图 FC），即使盲目随机删边/删点也能保留准确率，从而掩盖方法破坏真实协作通路的风险。

![Table 2: Method-optimized vs. matched random-pruned MAS](images/table2-matched-random.png)

*Table 2（EMNLP 2026 p.18535，完整明细见 App. D Table 31）：20 个主网格单元（`n=6, r=2, no tool`）上各方法优化结果与同边预算随机剪枝对照（`Opt / Rand`，均为相对未压缩原始 MAS 的差值）。*

纳入 GPTSwarm 后，**Table 2** 给出了更严厉的定量判决：
- 跨全部 5 种方法、20 个主网格单元的总平均精度差为 **`−0.77 pp`（Opt） vs `−0.44 pp`（Rand）**，均值甚至不及随机剪枝，Prompt Token 节省量为 `−2.0K / −1.4K`。
- 在全部 25 个 `(方法, 初始拓扑)` 组合中，优化方法均值超过同预算随机对照的次数仅有 **`12/25`**（不足半数）：AGP、AgentPrune、AgentDropout、GPTSwarm 全部只有 **`2/5`** 拓扑胜出，唯有 **DAGP** 达到 **`4/5`**（`+1.29 pp` vs 随机 `+0.08 pp`，`−1.7K` vs `−0.7K`）。

---

## 2. 受控四元组契约与单轴扰动基准设计（§3, Fig 2, App. B–C）

![Figure 2 编号红框标注](images/annotated/fig2-evaluation-pipeline-boxes.png)

*Figure 2（EMNLP 2026 p.18530 编号红框标注；[原图](images/fig2-evaluation-pipeline.png)）：端到端受控评测流水线，从左至右依次锁死初始输入、优化器契约、并行编译执行与差分指标读数。*

- **`[1]` Initial MAS（标准化输入空间与四元组约束）**：系统被严格定义为 $\text{MAS} = (\mathcal{T}, \mathcal{A}, \mathcal{L}, \mathcal{H})$（Eq. 1）。其中 $\mathcal{T} = (S, D, Z)$ 将拓扑解耦为轮内空间掩码 $S \in \{0,1\}^{r \times n \times n}$、跨轮时序掩码 $D \in \{0,1\}^{r \times n \times n}$ 与节点激活掩码 $Z \in \{0,1\}^{r \times n}$（Eq. 2 & Table 5）；$\mathcal{A}$ 只能从共享的 **10 类定型智能体注册表**（Table 7）抽取；$\mathcal{L}$ 按任务族锁死单一开源骨干并经本地 vLLM OpenAI 兼容端点统一提供服务（`max_tokens=2048`，Qwen2.5-Coder 经 YARN 4.0× 扩窗至 `131,072` 以容纳 `r=4` 长对话，App. C.1.4）。尤为关键的是 **节点索引绑定角色（Role-to-node pinning，§3.1 & Table 8）**：角色在优化前即与下标 `0..n-1` 强绑定，杜绝了传统按“存活节点顺序遍历赋角色”实现中，删掉 2 号节点导致后续 3 号节点提示词静默错位成另一角色的混杂效应，同时也使“角色置换”首次变得可量化。
- **`[2]` Optimization（函数契约 `M : MAS × TrainSplit → MAS`）**：所有优化器均调用原仓官方训练/剪枝代码（仅针对 DAGP 发现的“代码把剪枝逻辑放在 REINFORCE 循环外而原论文写在循环内”的差异按论文描述挪入循环内，App. B.4），且仅能读取该任务指定的 `TrainSplit`（如 LCB-150 切分出的 100 题训练集，并复用于仅提供测试集的 HumanEval 以零泄漏训练，App. C.3.2）；自适应方法 AGP 与 DAGP 在主网格按“训练集掩码均值 > 0.5 阈值”坍缩为静态部署拓扑（App. B.6 & E.1 验证改为逐题动态执行不改变任何结论）。所有输出必须通过运行时合法性校验（$S$ 为无自环上三角 DAG、$D$ 无 $t \leftrightarrow t+1$ 双向边、角色/骨干不越界，App. C.1.2 & C.2.1）。
- **`[3]` Evaluated In Parallel（统一编译与严格观察过滤）**：所有未压缩基线与优化后 MAS 均编译进同一 **AutoGen `graph-flow`** 运行时引擎（§3.2 & App. C.2.2），且每个节点被包裹在**逐源消息白名单过滤器（per-source observation filter）**内——只能读取 $\mathcal{T}$ 授权发送方与原始用户问题，彻底堵死底层框架默认广播泄漏未授权消息的漏洞，使 $\mathcal{T}$ 成为真正因果干预杆。四项评测任务覆盖数学推理 **GSM8K**（`1,319` 全集，`Qwen3-4B-Instruct-2507`）、知识多选 **MMLU-500**（11 个人文社科知识重灾区学科分层采样 500 题，排除纯推理子集以免稀释 Wiki 工具信号，`Meta-Llama-3.1-8B-Instruct`）、经典代码 **HumanEval**（`161` 题 MultiPL-E Python，`Qwen2.5-Coder-7B-Instruct`）与现代编程 **LiveCodeBench-150**（`release_v1` easy+medium 采样 150 题，避免 hard 题 <10% 导致信号淹没）。
- **`[4]` `Δ`-Metrics（全套差分指标与双口径 Token 模型）**：整个基准围绕单一锚点 **`Star (n=6, r=2, no tool)`** 每次只变动一个坐标轴，形成 **`9 + 9 + 10 + 10 = 38` 个诊断单元**（Table 13：5 种初始拓扑 `Star / FC / Chain / Layered 3-tier / Random sparse` + 规模缩减 `n=4` + 深度加深 `r=4 star-feedback` + 3 档验证阶梯 `L0 无工具 / L1 Sandbox 或 Wiki / L2 隐藏单测 Oracle`）。运行时统一基于消息日志事后统计 **7 项分词器无关指标**（Table 10，按空白切分计词），并在主分析中并列报告面向 API 账单上界的 **`Tok_prompt`**（Eq. 4 左：$\sum_{c \in \mathcal{C}} |p_c|$）与过往论文常用的图传输通信量 **`Tok_edge`**（Eq. 4 右：$\sum_{(u,v)\in E} |o_u|$）。

---

## 3. 主网格评测与跨维度敏感性分析（§4.1–4.2, Table 1, App. D–E）

![Table 1 编号红框标注](images/annotated/table1-main-grid-boxes.png)

*Table 1（EMNLP 2026 p.18534 编号红框标注；[原表](images/table1-main-grid.png)）：主网格（`n=6, r=2, no tool`）跨 4 项任务 × 5 种起始拓扑完整结果；斜体带 `†` 为绝对基线数值，其余方法行均报告相对同拓扑 `Uncompressed` 行的差值 `ΔAcc`（pp）与 `ΔTok`（千词）。*

- **`[1]` 锚点与双参考基准行（`Single-agent †` 与 `Star Uncompressed †`）**：从顶部 `Single-agent` 行可见，在 `GSM8K`（`89.76%` vs Star `94.62%`）与 `HumanEval`（`83.23%` vs Star `85.71%`）上多智能体确实提供了 `+2.5 ~ +4.9 pp` 的协作红利，使得剪枝掉分风险真实可测；而在 **`LCB-150` 上 `Single-agent` 本身即达 `50.00%`**，甚至不低于 5 种未压缩 MAS（`46.00%–50.00%`），证明该任务在当前设定下并不依赖多智能体结构，剪枝后“不掉分甚至小涨”并不能用来标榜优化器能力。同时在 Star 锚点上，**`DAGP` 是唯一在编码任务上同时提分且省 token 的方法**（HumanEval `+2.49 / −1.22K`，LCB-150 `+5.33 / −3.16K`）。
- **`[2]` 稠密图 `FC` 的虚假红利 vs 稀疏链 `Chain` 的断崖脆性**：在拥有 `15` 条空间边的过度冗余 `FC` 上，几乎所有方法都能靠消减干扰边顺便提分（例如 `AgentPrune` 在 MMLU/FC 暴涨 `+5.40 pp`、HumanEval/FC 涨 `+4.97 pp`）；但切到仅有单条推理链的稀疏 `Chain` 后，任何无拓扑感知的删边都会瞬间酿成灾难——**`GPTSwarm` 在 `Chain / GSM8K` 仅删去 `programmer→inspector` 两条边，精度直接从 `93.78%` 垂直跌去 `−86.27 pp`（跌至 `7.51%`），而 Prompt Token 反增 `+1.02K`**；`AGP` 在 `Chain / HumanEval` 也暴跌 `−13.04 pp`。
- **`[3]` `Layered` 与 `Random` 中的“全图坍塌”与“聚合器反噬”分化**：一方面，`AGP` 在 Star / Chain / Layered / Random 上跨任务呈现统一的 **`−10.58K ~ −17.02K`** 极端省词量（几乎把 Prompt Token 压到接近 `Single-agent` 水平 `0.09K–0.68K`），代价是在需要多角协作的 HumanEval 上分别崩掉 **`−8.69 / −13.04 / −10.56 / −17.39 pp`**；另一方面，**`AgentPrune` 在全部 20 个主网格单元中 `ΔTok` 无一例外全部为正（`+0.98K` 到 `+3.50K`）**——说明即便它在边通信量上略有节省，在实际部署成本上反而比完全不剪枝更贵。

跨出 `n=6, r=2, no tool` 的主网格，**规模/深度（Table 36）与工具阶梯（Table 37）及第五任务 HotpotQA（Table 41）** 进一步证明方法表现高度依赖初始条件，无法跨设定迁移：
- **规模与深度（Table 36）**：GPTSwarm 的严重丢分仅集中于 `n=6, r=2` 切片（均值 `−5.15 pp`），缩容到 `n=4`（`+0.39 pp`）或拉深到 `r=4`（`−1.07 pp`）时即大幅缓和；`DAGP` 与 `AgentDropout` 在 `r=4` 四轮反馈图上借助更深的冗余剪枝能同时拿到 `+1.24 / −10.84K` 与 `+1.15 / −7.93K` 的双向收益。
- **工具阶梯敏感性（Table 37）与 HotpotQA 外推（Table 41）**：在无工具（`None`，28 单元）时最受青睐的省词冠军 **`AGP`**，到了依赖执行反馈的 **`Oracle` 阶梯（2 单元）精度骤降 `−5.75 pp`**（是无工具损耗 `−1.67 pp` 的 3.4 倍），`GPTSwarm` 在 **`Sandbox`（6 单元）更是大跌 `−9.68 pp`**——因为剪枝器优先关闭了原本负责调用沙箱/验证器的工作节点，等于用“拔掉工具”换取低 token。在强依赖 Wikipedia 多跳检索的 **HotpotQA（200 题，Table 41）** 上这一结论再度复现：未压缩基线 `41.5%`，除 `AgentDropout`（`43.5%, +2.0`）外无人显著跑赢，而 **`AGP` 因删光检索节点暴跌 `−10.0 pp`（跌至 `31.5%`）**。

---

## 4. 结构指纹、失败机理剖析与统计稳定性核验（§4.2, App. D.1 & E.1–E.2）

![Table 3: Six diagnostic cells](images/table3-diagnostic-cells.png)

*Table 3（EMNLP 2026 p.18535）：从 38 单元网格抽取的 6 个诊断切片（3 个效率退化失效模式 F1–F3 + 3 个代表性正向改进案例 S1），将外部精度/成本差值直接锚定到 `ΔActive n.r.`（活跃节点-轮次即 LLM 调用次数变化）。*

![Table 38: Combined structural, cost, and role-permutation fingerprint](images/table38-structural-fingerprint.png)

*Table 38（EMNLP 2026 p.18561，App. D Q4）：全 38 单元均值下的结构指纹（节点变化 `ΔN`、活跃节点-轮次变化 `ΔA`、空间边 `ΔSp`、时序边 `ΔTp`、图坍塌率 `Collapse`、角色重排计数 `Role-perm`）与双口径成本指纹联合视图。*

将 **Table 3** 的单格解剖与 **Table 38** 的全网平均指纹对照阅读，可直接看穿 5 种方法截然不同的结构本质：
1. **F1 — 瓶颈边切断（`GPTSwarm / Chain / GSM8K`：`ΔAcc −86.27`, `ΔTok +1.02K`, `ΔEdge −0.15K`, `ΔActive n.r. = 0`）**：GPTSwarm 全场均值为 `ΔN=0, ΔA=0, ΔTp=0, Collapse=0%`，但在 **`13/38` 个单元上悄悄重排了节点角色（`Role-perm` 全场最高）**，本质上是“角色洗牌器”而非计数剪枝器；当它在低冗余 Chain 上误删 `programmer→inspector` 唯一通路时，零节点减少也能瞬间致死。
2. **F2 — 追加聚合器反噬（`AgentPrune / Star / GSM8K`：`ΔAcc −0.84`, `ΔTok +2.83K`, `ΔEdge +0.02K`, `ΔActive n.r. = +1`）**：App. B.6 揭露 AP / ADO / AGP / DAGP 均会在末轮无条件追加一个连接全部存活末轮节点的 `final_decision` 节点（故 Table 38 四者 `ΔN = +1.00`）。因 **AgentPrune 从不关闭原节点**，其每题恒多一次吸收全场发言的 LLM 调用（`ΔA = +1.00`），导致全网均值 **`ΔTokPass = −0.37K`（通信边变少）而真实 `ΔTok = +1.67K`（账单变贵）**。
3. **F3 — 全图坍塌（`AGP / Random / HumanEval`：`ΔAcc −17.39`, `ΔTok −11.39K`, `ΔEdge −5.19K`, `ΔActive n.r. = −11`）**：AGP 将 6 个原始节点在两轮里的共 12 次激活关闭 11 次（实为全部 6 个原节点 2 轮共 12 激活全关、仅留追加的 1 个末轮 `final_decision` 节点，净变化 `−11`），把整个多智能体系统直接坍塌回单轮单模型。全 38 单元中 AGP **`Collapse` 高达 `74%`**（`ΔA = −9.26`），其省词效益纯粹来自“退出多智能体协作”。
4. **S1 — 保守单节点-轮次裁撤（`DAGP` & `AgentDropout`：`ΔA = −1.21`）**：Table 3 下半部所有“高精度+低成本”双赢案例共享同一张结构指纹——保留核心 `producer → verifier` 通路不变，在两轮内精准关闭单个冗余 `(agent, round)` 及其自环并抵消追加聚合器（`−2 + 1 = −1` 净活跃调用），因此 `ΔA` 的正负几乎决定了 `ΔTok` 的正负（Table 38：`DAGP` `ΔA −1.21 → ΔTok −2.86K`；`AgentDropout` `ΔA −1.21 → ΔTok −2.45K`），且只有 **DAGP** 能同步大幅裁剪空间边（`−7.32`）与时序边（`−5.84`）。

![Table 40: Repeated-run variance on MMLU-500](images/table40-variance-mmlu.png)

*Table 40（EMNLP 2026 p.18562，App. E.2）：MMLU-500 上每套系统独立重复 5 次（`N=5`）的均值与 95% 置信区间；`†` 标出全表唯一两个置信区间严格不与同拓扑未压缩基线重叠的条目。*

此外，**Appendix E** 的三项稳健性核验进一步加固了上述论断：
- **静态蒸馏 vs 原生逐题执行（App. E.1, Table 39）**：将 AGP 与 DAGP 还原为每题独立预测动态拓扑后，全 38 单元均值分别为 `−1.85 pp / −12.57K`（AGP，最差 HumanEval 格从 `−17.39` 略扩至 `−18.64`）与 `+0.46 pp / −2.75K`（DAGP，略低于固定拓扑 `+0.81 pp / −2.86K`），主文结论丝毫不变。
- **统计方差与显著性边界（App. E.2, Table 40）**：MMLU-500 5 次独立重跑测得单格运行标准差为 **`0.6–2.1 pp`**，与主网格绝大多数 `< 2 pp` 的所谓增益同量级。在结构本就均衡的 **Star** 上（`uncompressed 74.3 [72.7, 75.8]`），所有五种方法的 95% CI 全部跨过基线区间；只有在边冗余极高的 **FC** 上（`uncompressed 71.8 [70.8, 72.8]`），**AGP（`73.9 [72.9, 74.9]†`）与 DAGP（`74.0 [72.8, 75.3]†`）** 才展现出统计显著的区间分离。

---

## 局限性与审视

1. **受控范围限于“MAS→MAS 压缩型”方法，且全部基于 4B–8B 开源小模型（原文 §Limitations）**：框架要求输入输出同构，因此尚未纳入从零生成/搜索工作流、Prompt 与智能体集合的构建型方法（如 ADAS、AFlow、MAS-GPT、G-Designer 等）；同时受 38 × 6 = 228 趟全套推理的算力预算制约，所有主实验均运行在 `4B–8B` 开源模型（其中 `Qwen2.5-Coder-7B` 在 `r=4` 下需靠 YARN 4× 强扩至 131K 上下文），更强闭源/大模型下协同冗余与剪枝阈值可能会发生迁移。
2. **固定角色与提示词剥离了部分原方法自带工程收益（原文 §Limitations）**：共享注册表和角色绑定实现了纯粹的结构归因，但也剥离了原论文将“特定提示词工程”视作整体贡献的那一部分；不过这正反衬出过往论文未将“提示词增益”与“拓扑剪枝增益”拆开归因的缺陷。
3. **无条件追加 `final_decision` 节点与 `n=6` 小规模图对“纯剪边方法”存在系统性惩罚**：如 `App. B.6` 所述，AP / ADO / AGP / DAGP 的原生机制都会强制额外挂载 1 个末轮全局聚合节点（`ΔN = +1`）。在仅 6 个节点的锚点图上，不删节点就意味着调用量立刻增加 `1/12`（AgentPrune 恒涨 `+1.67K`），只有至少关闭 2 个原节点-轮次才能回本；若在更大规模图（如 `n ≥ 12`）中评测，边缘开销占比可能会显著缩小。
4. **统计显著性与成本代理的覆盖粒度仍有待补全（批判补充）**：① `N=5` 置信区间（`Table 40`）目前仅跑了 MMLU-500 上的 Star 与 FC 两个拓扑，HumanEval 与 LCB-150（测试集仅 `161` 与 `150` 题，单题波动约 `0.62–0.67 pp`）上的高方差尚未量化，且同预算随机基线（`Table 2`）每格仅单次采样而非多种子均值；② 工具阶梯（`Table 37`）样本量极不均衡（`None 28` 格 vs `Sandbox 6` / `Wiki 2` / `Oracle 2` 格），且 `Table 10` 中 `Total tool calls` 仅统计了沙箱 sentinel（Wiki 检索暂计为 0）且 token 计数采用空白分词代理，与真实商用 BPE 计费及 KV-cache 复用折算仍有口径差异；③ 附录 `DAGP` 的代码与论文修复审计（`App. B.4`）本身也提醒读者：即使在同一基准下复现，对研究代码库未文档化的默认超参（如 `Table 4` 中 AP/ADO 仅训练 2 iter vs GPTSwarm 200 iter）仍需保持审慎。

---

## BibTeX

```bibtex
@inproceedings{zhang-etal-2026-rethinking,
    title = "Rethinking the Evaluation of Efficiency Methods for Multi-Agent Systems",
    author = "Zhang, Jiamu  and
      Zhang, Lingxi  and
      Lu, Pengjun  and
      Zhang, Qiyue  and
      Chuang, Yu-Neng  and
      Li, Zhengchen  and
      Xu, Shuai  and
      Chaudhary, Vipin  and
      Chen, Hanjie",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.798/",
    doi = "10.18653/2026.emnlp-main.798",
    pages = "18527--18562",
    ISBN = "979-8-89176-459-0"
}
```
