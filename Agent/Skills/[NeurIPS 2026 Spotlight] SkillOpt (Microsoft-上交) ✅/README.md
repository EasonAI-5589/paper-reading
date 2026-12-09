# SkillOpt: Executive Strategy for Self-Evolving Agent Skills

> **元信息**
> | 字段 | 内容 |
> |---|---|
> | 标题 | SkillOpt: Executive Strategy for Self-Evolving Agent Skills |
> | 作者 | Yifan Yang\*, Ziyang Gong\*, Weiquan Huang\*, Qihao Yang\*, Ziwei Zhou\*, Zisu Huang\*, Yan Li, Xuemei Gao, Qi Dai, Bei Liu, Kai Qiu, Yuqing Yang, Dongdong Chen, Xue Yang, Chong Luo |
> | 单位 | Microsoft, Shanghai Jiao Tong University, Tongji University, Fudan University |
> | 发表 | NeurIPS 2026 Spotlight |
> | arXiv | [2605.23904](https://arxiv.org/abs/2605.23904) |
> | 项目 / 代码 | [aka.ms/SkillOpt](https://aka.ms/SkillOpt) |
> | 主方向 | [Agent / Skills](../README.md) |
> | 状态 | `✅` 已完成全文精读与红框图表解析 |

---

## 当前深度

`全文精读（架构图 + 主实验表红框精讲 + 全量方法与消融图表留档）`

## 一句话总结

SkillOpt 把固定基座 Agent 之外的 `SKILL.md` 当成可训练参数模块，将梯度下降的优化机制系统映射成文本空间的一阶优化器——以 **mini-batch 轨迹反思、受限 `ADD/DEL/REP` 编辑预算调度、验证集单调准入门控、被拒编辑负反馈缓冲与跨 epoch 慢速/元更新** 稳定训练出可跨模型、跨 harness（Codex / Claude Code）正迁移的紧凑可执行技能文档（379–1,995 tokens），在 6 个基准 × 7 个模型 × 3 种执行形态下实现主表 **52/52 全部实测格最优或并列最优**（GPT-5.5 直聊平均由 58.8% 跃升至 82.3%，+23.5 pt；Codex 与 Claude Code harness 平均分别提升 +24.8 与 +19.1 pt）。

## 核心贡献

1. **文本空间梯度优化的操作化映射**：把 `parameter` 对应 `SKILL.md`、`gradient direction` 对应失效/成功轨迹归纳出的编辑方向、`learning rate` 对应每步最大原子修改条数 $L_t$、`validation check` 对应单调提升准入门控（`Validation Gate`），从根本上解决无约束重写导致的语义漂移与退化问题。
2. **双时间尺度与双记忆机制（Slow Update + Meta-Skill + Rejected-Edit Buffer）**：除瞬时 mini-batch 快更新外，每轮 epoch 结束按同批样本对比前后技能产生 **改进 / 退化 / 顽固失败 / 稳定成功** 四类信号，写入受保护的 `slow-update field` 并沉淀 `Optimizer meta-skill`（记录哪些改法有效/失效）；同时被验证门控拒绝的补丁存入 `rejected-edit buffer` 避免原地打转。
3. **高性价比与强泛化实证**：仅靠 1–4 次验证通过的紧凑改写即可交付完整收益，并能正向迁移到未参与训练的目标模型（GPT-5.4 → mini/nano）、跨编码 harness（Codex ↔ Claude Code 甚至 81.8% 超过目标域直训 80.4%）与未见基准（OlympiadBench → Omni-MATH）；即便不靠更强教师模型、仅用同级别目标模型自当优化器，也能拿回 56%–74% 的总增益。

## 对我们的用处

- **做自我进化 Skill 训练器时的默认工程骨架**：在固定模型权重、只优化外部 `SKILL.md` / Harness 指令时，直接照抄本文的「失败/成功双路 mini-batch 反思 → 受限 `ADD/DEL/REP` 合并 → `L_t` 截断 → 验证集严格单调门控 + 被拒缓存」五件套，能显著压住常见自动改 prompt 越改越乱的负迁移问题。
- **验证集防过拟合与可移植性基线设计**：本文把 `Train / Selection / Test` 三划分硬锁定、并系统汇报跨模型/跨 harness/跨 benchmark 迁移与「同级模型自优化」对照（Table 4 & Table 5），非常值得我们后续撰写 Skill 优化类论文时直接作为实验矩阵与可信度模板。
- **跨领域对比视角**：SkillOpt 优化的是**单一共享任务的全局可执行技能文档**（`best_skill.md`），而 [HyperSkill](../%5BNeurIPS%202026%5D%20HyperSkill%20%28Northwestern-USC%29%20%E2%9C%85/) 面向开放式跨任务轨迹超图检索与演化，[Subagents vs Agent Skills](../%5BNeurIPS%202026%5D%20Subagents-vs-Agent-Skills%20%28Microsoft-Cornell%29%20%E2%9C%85/) 则剖析运行时把 skill 放进主上下文还是隔离给子代理；三篇合看正好拼出「静态编译优化 → 图式库演化 → 运行时上下文解耦」完整版图。

---

## SkillOpt：论文大纲

### 1. 动机与问题定义：为什么「直觉式改 Skill」会越改越差？

作者把代理执行形式化为固定基座模型 $M$、给定执行脚手架（harness）$h$ 与外部文本技能模块 $s \in \mathcal{S}$ 的联合映射：

$$(\tau(s), r(s)) = h(M, x, s), \qquad r(s) \in [0, 1]$$

给定严格隔离的三份划分 $D_{\text{train}}$、$D_{\text{sel}}$、$D_{\text{test}}$，目标是在验证集 $D_{\text{sel}}$ 上寻找经验最优的可复用技能文档 $s^*$，并在从不参与迭代的 $D_{\text{test}}$ 上报告泛化表现。现有 LLM 自动改写 Prompt/Skill（如 TextGrad、LLM-generated skill 等）往往采用全量重写或无步长限制的大幅跳变（large semantic jumps），在多个基准上甚至比 `No skill` 还要低 7–29 个百分点。

![SkillOpt Overview](./images/fig1-overview.png)
*图 1（论文 Figure 1）：SkillOpt 问题与优化类比总览。右上方对照表给出文本空间优化与深度学习优化的一一映射：`parameter → skill document`，`gradient direction → trajectory-derived edit direction`，`learning rate → edit budget`，`validation check → held-out selection gate`；左侧曲面直观对比了无约束 `ad hoc updates` 的剧烈震荡与 `SkillOpt` 借助验证门控和受限步长沿下降谷稳定收敛的路径。*

### 2. 方法设计：双层优化流程与算法细节

SkillOpt 的核心是一个由外到内严格控步的文本一阶优化循环（Pipeline 见图 2，完整伪代码见 Algorithm 1）：

![SkillOpt Pipeline Boxes](./images/annotated/fig2-pipeline-boxes.png)
*图 2 红框精讲（基于论文 Figure 2 重绘标注；[原始高清原图](./images/fig2-pipeline.png)）：展示单步 Rollout → Mini-batch 梯度近似 → 受限编辑更新 → 验证门控与跨 Epoch 慢/元更新闭环。*

**红框逐框精讲：**
- `[1]` **冻结基座与三划分隔离输入**：Agent 基座模型与执行 harness 全程锁死（无任何权重微调），仅 `SKILL.md` 处于可写状态；`Train split` 负责采样 rollout 轨迹与得分证据，`Validation split` 专职承担准入门控，`Test split` 全程锁死直至最终测评，防止任何隐性信息泄露。
- `[2]` **Mini-batch 双路反思与冲突消解合并**：把一次累积批次（默认 $B=40$，梯度累积倍数 $A$）按小批大小 $B_m=8$ 拆成 $K$ 份，先将轨迹分离为**失败轨迹**与**成功轨迹**（分别提取错误原因与值得固化的成功纪律），交由优化器模型 $O$ 各提出不超过 $L$ 条原子操作（`ADD` / `DEL` / `REP`），再进入 `Batch-level merge` 模块执行去重、合并冲突提案，且合并规则显式贯彻 **failure-prioritized（失败修复优先于微调成功经验）**。
- `[3]` **文本学习率调度与受保护修饰区（Edit Budget $L_t$ + Slow-update Field）**：合并后的候选补丁按重要度排序，只保留前 $L_t$ 条（即文本空间 learning rate，默认 `lr=4`），避免单步大幅改写冲垮既有有效规则；同时文档划分为常规快更新区与仅在 epoch 末尾可改动的 `slow-update field`（防止高频噪声涂抹长程原则）。
- `[4]` **Validation Gate 单调准入与 Rejected-Edit Buffer**：修改器生成的候选技能 $\tilde{s}$ 经哈希缓存查重（$\text{HASH}(\tilde{s}) \in \mathcal{C}$ 则免重评）后，仅当 $\text{Evaluate}(M, h, \tilde{s}, D_{\text{sel}}) > \text{score}_{\text{cur}}$ 时才正式 `accept` 为 $s_{t+1}$（并刷新 `best_skill.md`）；一旦被 `reject`，失败补丁连同对应失效模式会被写入 `rejected-edit buffer` $\mathcal{B}$，以负反馈形式回灌给下一步合并阶段，阻止重复生成无效补丁。
- `[5]` **跨 Epoch 慢更新与优化器元记忆（Slow Update & Meta-Skill）**：从第 2 个 epoch 起，系统拿同一批对比样本回放上一轮 epoch 技能与本轮 epoch 技能的轨迹差异，分类成 **improvements / regressions / persistent failures / stable successes**，一方面产出受验证保护的 `slow-update` 长程原则注入文档，另一方面更新 `Optimizer meta-skill` $m_{\text{meta}}$（记录「哪类改法真能提分 / 哪类改法总翻车 / 还剩哪些顽固盲区」），直接指导后续优化器提示。

![SkillOpt Algorithm 1](./images/alg1-skillopt.png)
*Algorithm 1（论文 p.22 完整伪代码）：注意第 14–19 行的全文档哈希验证缓存 $\mathcal{C}$、第 9–11 行的「失败路 + 成功路分拆分析 → 失败优先合并」，以及第 29–35 行 epoch 边界才会触发且仍需经过 $D_{\text{sel}}$ 门控的慢更新分支。*

### 3. 主实验结果：6 基准 × 7 模型 × 3 执行形态全面碾压

作者覆盖 6 类差异极大的任务——检索问答（SearchQA）、电子表格编程（SpreadsheetBench）、文档金融数值分析（OfficeQA）、图表与版式视觉问答（DocVQA）、高难数学（LiveMathematicianBench）与具身交互环境（ALFWorld），在 **No harness 直接对话（7 个模型）**、**Codex harness** 与 **Claude Code harness** 下横向对比 `No skill`、`Human skill`、`LLM skill`、`Trace2Skill`、`TextGrad`、`GEPA` 与 `EvoSkill`。

![SkillOpt Table 1 Boxes](./images/annotated/table1-main-results-boxes.png)
*表 1 红框精讲（基于论文 Table 1 标注；[原始高清原图](./images/table1-main-results.png)）：全表 52 个非省略实验格中，SkillOpt 达成 **52/52 全部最优或并列最优**，且无一格低于 `No skill`（全正增益）。*

**表 1 关键读数逐框拆解：**
- `[1]` **旗舰直聊标杆（GPT-5.5，No harness）**：6 项基准均大幅领先所有人工作品与自动化基线——SearchQA **87.3%**（+9.6），SpreadsheetBench 从 41.8% 猛增至 **80.7%**（+38.9，压过 Human skill 72.9% 与 GEPA 73.6%），OfficeQA **72.1%**（+39.0），DocVQA **91.2%**（+12.4），LiveMath **66.9%**（+29.3），ALFWorld **95.5%**（+11.9），6 项均值由 58.8% 跃至 **82.3%**（+23.5 pt）。
- `[2]` **小参数弱模型也能大幅救活（GPT-5.4-nano）**：在最难的 DocVQA 上由 30.8% 直接翻倍以上到 **80.2%**（+49.4），OfficeQA 由 16.3% 升至 **50.0%**（+33.7），ALFWorld 由 34.3% 升至 **69.4%**（+35.1）；反观 Human skill 在 LiveMath（-6.4）和 ALFWorld（-4.4）上双双负迁移。
- `[3]` **开源小模型稳定正收益（Qwen3.5-4B）**：多类自动优化基线在开源 4B 模型上极不稳定（如 TextGrad 在 SearchQA -7.4、LiveMath -11.8），而 SkillOpt 实现全正收益，ALFWorld 由 30.6% 拉升至 **81.3%**（+50.7），LiveMath 由 22.4% 升至 **52.0%**（+29.6）。
- `[4]` **真实编码 Harness 主战区（GPT-5.5 @ Codex & Claude Code）**：即便是专门针对 Agent Harness 演化设计的强基线 **EvoSkill**（在 Codex SearchQA 反而暴跌 -20.4 至 61.4%），在 SpreadsheetBench 与 LiveMath 仍明显落后于 SkillOpt——Codex 下 SkillOpt 达 **85.0%**（Spreadsheet, +57.5）与 **78.4%**（LiveMath, +43.2）；Claude Code 下达 **80.4%**（Spreadsheet, +58.3）与 **71.5%**（OfficeQA, +13.9）。

### 4. 超参敏感度、组件消融与收敛动力学

![SkillOpt Table 2](./images/table2-hparam.png)
*表 2（论文 Table 2）：超参扫描结果。默认配置为 `E=4` epochs、训练集大小与划分按 `4:1:5`（train/sel/test）、$B=40$、$B_m=8$、`lr=4`、20 个 slow-update 采样任务。亮点在于：即使只给 **1 个训练样本**（1 example），SpreadsheetBench 就从 41.8% 升到 47.5%，LiveMath 升到 59.1%；此外若直接把 batch size 拉到 `full epoch` 反而压低 LiveMath 成绩（53.2 vs $B=24$ 时的 62.9），证明随机 mini-batch 噪声对探索同样重要；`constant` 恒定编辑预算在 SearchQA（87.3）与 SpreadsheetBench（80.7）上甚至略好于 cosine/linear 衰减。*

![SkillOpt Table 3](./images/table3-ablations.png)
*表 3（论文 Table 3）：组件消融实验。拿掉 **Meta skill + slow update** 对长流程任务杀伤最大，SpreadsheetBench 直接从 77.5% 掉到 55.0%（-22.5 pt）；拿掉 **Rejected buffer** 在三项基准上均掉点 1.6–4.6 pt（SearchQA 87.1→85.5，Spreadsheet 77.5→72.9，LiveMath 61.3→58.9）；而改用模型自定 `dynamic lr` 或彻底取消 `lr` 上限同样导致三项全面下降（LiveMath 分别掉 7.3 与 4.0 pt）。*

![SkillOpt Fig 3 Epoch Trends](./images/fig3-epoch-trends.png)
*图 3（论文 Figure 3）：跨 epoch 检查点演化曲线。在 SearchQA 与 LiveMath 上，Validation selection 选出的最佳技能能够稳定跟踪 held-out test 拐点；一旦无约束继续跑长训练（如 LiveMath epoch 8→16），Train rollout 与 Selection best 虽继续爬升但 Unseen test 出现轻微回落，印证了早停和验证门控的必要性。*

### 5. 跨维度迁移、优化器强弱、成本与学得规则实质

![SkillOpt Table 4](./images/table4-transfer.png)
*表 4（论文 Table 4）：三轴零再训迁移实验（全正迁移，没有任何一行低于目标 baseline）。**(a) 跨模型迁移**：GPT-5.4 学得的 skill 直接喂给 mini / nano，SpreadsheetBench 分别 +9.4 与 +3.0 pt；**(b) 跨 Harness 迁移**：在 GPT-5.5 上把 Codex 里练出来的 SpreadsheetBench skill 直接迁去 Claude Code，测试分达到 **81.8%**（+59.7），甚至小幅超过了 Claude Code 本地直训的 **80.4%**！反向 Claude Code → Codex 在 SpreadsheetBench 也达到 **71.1%**（+43.6）；**(c) 跨基准迁移**：OlympiadBench 上优化的数学技能直接迁到未见过的 Omni-MATH，三模型均实现 +1.3 至 +3.7 pt 的正迁移。*

![SkillOpt Table 5](./images/table5-optimizer-strength.png)
![SkillOpt Table 6](./images/table6-cost.png)
*表 5 与表 6（论文 Table 5 & 6）：**表 5** 回答「必须靠更强教师模型吗？」——即便把优化器换成与执行者完全同级别的 `target-matched optimizer`（如 GPT-5.4-mini / nano 自优化），依然能分别拿回 GPT-5.5 优化器总收益的 **56%–74%**（例如 GPT-5.4-nano SearchQA 55.8→69.9 +14.1 vs 强优化器 74.8 +19.0），且推理部署阶段零额外成本；**表 6** 统计了训练经济性：最终 `best_skill.md` 仅长 **379–1,995 tokens**，靠仅 **1–4 次**通过验证门的精简编辑完成主要收益，单百分点验证增益成本低至 0.6M（SpreadsheetBench）至 46.4M（DocVQA）训练 tokens。*

![SkillOpt Fig 4 Learned Rules](./images/fig4-learned-rules.png)
*图 4（论文 Figure 4）：各基准 `best_skill.md` 中抽取的原文代表性规则。清晰可见，SkillOpt 学到的不是过拟合具体题面的“背答案提示”，而是前沿模型在零样本下容易忽略的 **过程性工程纪律**——例如 SpreadsheetBench 强调先检查公式再写入静态求值结果而非依赖 Excel 重算、OfficeQA 锁定表格/日期/单位对齐后按要求舍入无多余标签输出、ALFWorld 维护探索前沿账本并抑制盲目折返。*

---

## 局限与开放问题

### 读者批判与启发

1. **离线静态编译假设与动态长尾任务边界**：SkillOpt 假定存在一份相对稳定的分布内验证集 $D_{\text{sel}}$ 来充当门控标尺，一次只针对单个静态任务族产出整份全局 `best_skill.md`。当面临需要按查询动态路由、跨十余类完全异构工具的开放流式场景时，单一扁平文档必然会膨胀、甚至出现彼此冲突的规则（此时便需要 [HyperSkill](../%5BNeurIPS%202026%5D%20HyperSkill%20%28Northwestern-USC%29%20%E2%9C%85/) 的超图检索组合或 [SkillOS](../%5BNeurIPS%202026%5D%20SkillOS%20%28DeepMind-UIUC%29/) 的调度框架）。
2. **「验证集单调门控」的潜在选择过拟合**：虽然作者在 Figure 3 中证明了绝大多数情况下验证拐点与测试对齐，但一旦验证集 $D_{\text{sel}}$ 规模偏小，多次通过验证门控仍存在挑选噪点（selection-set overfitting）的风险（如 LiveMath 在高 epoch 下 test 曲线回落而 validation 曲线继续微涨）。后续工作值得尝试把随机验证子采样或 K-fold 交叉门控引入接受判据。
3. **优化预算（`Train tokens`）在工具密集任务上仍然可观**：虽然后期推理零额外开销且文档精炼，但表 6 显示 SearchQA 与 DocVQA 离线训练仍分别消耗了 **213.8M** 与 **188.2M** tokens，主要来自每个候选补丁都需全量重跑 $D_{\text{sel}}$ 门控。加入早停估计（sequential halving / 错题优先重验）是降本增效的明显方向。

---

## 关键结果

| 对比维度 | 关键发现与代表性数字 |
|---|---|
| 主表全局胜率 | 6 基准 × 7 模型 + Codex/Claude Code harness 共 **52/52 全部实测格最优或并列最优** |
| GPT-5.5（无 harness 均值） | 58.8% → **82.3%**（+23.5 pt）；Spreadsheet 41.8% → **80.7%**；OfficeQA 33.1% → **72.1%**；LiveMath 37.6% → **66.9%** |
| GPT-5.5（真实编码 harness） | Codex 均值 **+24.8 pt**（Spreadsheet **85.0%**、LiveMath **78.4%**）；Claude Code 均值 **+19.1 pt**（Spreadsheet **80.4%**） |
| 核心消融掉点 | 去掉 Slow/Meta update：SpreadsheetBench 77.5% → **55.0%**（-22.5）；去掉 Rejected buffer：-1.6 ~ -4.6 pt |
| 跨 Harness 正迁移 | Codex 学得 Spreadsheet skill 直接迁至 Claude Code 达 **81.8%**（反超域内直训 **80.4%**） |
| 产物紧凑度 | `best_skill.md` 终稿仅 **379–1,995 tokens**，主要收益来自 **1–4 次** 验证通过的原子编辑 |

---

## BibTeX

```bibtex
@inproceedings{yang2026skillopt,
  title={SkillOpt: Executive Strategy for Self-Evolving Agent Skills},
  author={Yang, Yifan and Gong, Ziyang and Huang, Weiquan and Yang, Qihao and Zhou, Ziwei and Huang, Zisu and Li, Yan and Gao, Xuemei and Dai, Qi and Liu, Bei and Qiu, Kai and Yang, Yuqing and Chen, Dongdong and Yang, Xue and Luo, Chong},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  note={Spotlight, arXiv:2605.23904},
  year={2026}
}
```
