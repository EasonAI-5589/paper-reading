# FinEvo-Bench: A Longitudinal Benchmark for Self-Evolving Agents in Professional Financial Workflows

| 元信息 | |
|---|---|
| **标题** | FinEvo-Bench: A Longitudinal Benchmark for Self-Evolving Agents in Professional Financial Workflows |
| **作者** | Bo Deng\* (Beihang / Qwen DianJin), Kang Zhou, Lifan Guo, Chongyang Tao† (Beihang), Xuanren Chen, Chenggang Xie, Renzhao Liang, Feng Chen, Chi Zhang |
| **机构** | Beihang University；Qwen DianJin Team, Alibaba Cloud Computing |
| **发表** | arXiv 预印本（v1 2026-08-06；v2 2026-10-01，23 页，cs.AI；OpenReview 匿名评审中） |
| **arXiv** | [arXiv:2608.06144](https://arxiv.org/abs/2608.06144) |
| **代码 / 数据** | [Anonymous Repo (OpenReview)](https://anonymous.4open.science/r/finevobench-710A/)（评审期匿名链接，长期开源状态待定） |
| **类型** | 基准论文（面向专业金融高频重复工作流的纵向自进化 Agent 评测基准） |
| **Zotero** | 待补录（2026-12-02 阅读时本机 Zotero 桌面端未启动，`Connection refused`；见 [zotero/README.md](../../../../zotero/README.md)） |

> **当前深度**：完整通读 + 全图表视觉核验（2026-12-02 通读 v2 全文 23 页，含 Appendix A 完整案例与 32 条评分细则、Appendix B 三阶段协议与提示词、Appendix C 反馈→经验固化全链路追踪；注：本论文 `FinEvo-Bench` `2608.06144` 与另一篇 `FinEvolveBench` `2606.06960` 及 `FinEvolveKG` `2611.08643` 为不同工作）。

## 一句话总结

**FinEvo-Bench** 围绕“**同一专业工作流反复出现、但每个真实案例证据与结论各不相同**”的纵向结构，投入约 **1,200 人时**构建了覆盖 **6 大金融领域、20 个业务场景、120 个开放式多文件任务（775 份输入文件）**的自进化基准，配 20 套专家百点 Rubric 与配对状态重置对照（3 条全局交错任务流 × 固定 `Qwen3.7-Max` 底座 × `Claude Opus 4.6` 裁判，`ICC(A,1)=0.95`）。在四套主流 Agent 框架上，开启自进化比配对重置基线高 **+9.33 至 +19.37 分**、合规问题减少 **0.12–0.44 次/题**，同场景第 4–6 次出现（Late）比第 1–3 次（Early）多涨 **+6.10 至 +8.70 分**；诊断实验还揭示 **Skill-only（93.71）显著优于无约束 Memory+Skill（89.47）**、**诊断式反馈优于完整参考答案（+3.95 至 +7.93）**，以及**场景隔离提任务分（+1.09 至 +4.17）但跨场景混排更利于合规迁移（少 0.02–0.12 次违规）**的稳定权衡。

## 核心贡献

1. **真实多文件开放式金融纵向基准（Sec 3，Figure 1）**：120 个真实/公开脱敏案例（6 领域 × 20 场景 × 每场景 6 个实质异质案例），共 775 份输入文件（均 6.46 份/题，范围 2–11 份），每场景配统一专家 100 分 Rubric（质量 + 金融合规红线）并经双专家交叉审核（~1,200 人时）。
2. **配对状态重置 + 全局交错三阶段纵向协议（Sec 4.1，Figure 2，Appendix B）**：120 题独立打乱 3 次形成全局交错流，每题走「执行 → 固定裁判打分写 `judge.md` → 原会话续聊反思更新持久经验 → 关会话清对话历史」；每轮配完全同序、同底座的 state-reset 对照，剥离基线执行力与经验累积净增益。
3. **跨四套框架的机制拆解与反直觉诊断（Sec 4.2–4.3，Tables 3–6，Figure 3）**：在 `Claude Code`、`Codex`、`Letta`、`GenericAgent` 上统一测试，暴露出三大工程洞见：① 双载体无约束并用导致「经验碎片化」反而输给纯 Skill；② 诊断式缺口反馈比直接给完整参考答案有效得多；③ 跨场景交错存在「任务专精质量 vs 通用合规习惯迁移」的固有权衡。

## 对我们的用处

- **自进化 Skill / 记忆载体设计的直接依据（Table 5）**：同时放开 Memory 和 Skill 且不约束写入分工时，反思会把步骤拆散到两个载体、执行时只捞到一个导致退步（Claude Code `Memory+Skills` 89.47、反思耗 `60.19×10⁴` tokens，不如 `Skill-only` 93.71 / `44.03×10⁴`）。自建 Agent 经验系统时应**明确单主载体（流程走 Skill、事实走 Memory）或强制统一检索**，而非双写不管。
- **反馈信号设计（Table 6）**：做自进化反思循环时，与其把完整参考答案塞给 Agent，不如提供**逐项扣分证据的诊断式反馈**（4 个框架全线多涨 `+3.95` 到 `+7.93` 分，且选择性检索激活次数多 `+4` 到 `+9` 次）。
- **纵向评测协议借鉴（Sec 4.1 & Table 6 右半）**：评测自进化框架时，除了「配对 state-reset 对照」与「Early vs Late 同场景位次曲线」，建议把 **Isolated vs Mixed（场景隔离 vs 全局交错）** 纳入标准诊断，专门量化检索干扰与跨场景通用规则迁移的权衡；同时注意区隔「裁判读共享 Rubric 给逐项纠错（有监督细则蒸馏）」与「无真值细则的自进化」。

---

## 1. 定位与基准总览（Introduction & Sec 3.1）

常规 Agent 基准逐题独立评测，只能测静态执行力；现有自进化基准（Table 1）各自缺少「跨任务演化」「真实领域工作流」「开放式交付物」「多维（含合规）评测」中的至少一项，而现有金融基准（如 FinRpt、BlueFin）虽有细粒度专业评分但仍按独立样本评测。

![Table 1: Representative self-evolution benchmarks](images/table1-benchmarks.png)

*Table 1（原文 p.2）：代表性自进化基准在四个维度上的对比，FinEvo-Bench 是表中唯一四项全勾的工作。*

![Figure 1 编号红框标注](images/annotated/fig1-overview-boxes.png)

*Figure 1（原文 p.3，红框标注版；[原图](images/fig1-overview.png)）：FinEvo-Bench 全景与代表性任务工作区。*

- **`[1]` 六大金融领域 × 20 个高频重复业务场景（Panel A）**：理赔运营（5 场景）、企业授信（4 场景）、保险规划与咨询（4 场景）、投研分析（3 场景）、财富顾问运营（3 场景）、健康核保（1 场景）；每场景含 **6 个实质异质案例**，合计 **120 题**、**775 份输入文件**。
- **`[2]` 任务指令与用户请求（Panel B 上）**：以「个股技术分析（Stock Technical Analysis）」为例，`PROMPT_TASK` 约束角色、分析维度与「仅使用提供材料」的合规底线，`USER_REQUEST` 给出具体业务问题（宁德时代跌至约 400 元，技术指标是否超卖）。
- **`[3]` 多文件工作区（Panel B 左下）**：`reference_data/` 下放 6 份结构化 Markdown 材料（股票信息、最新行情、日 K、周 K、技术指标、大盘对比）。
- **`[4]` 展开输入文件预览（Panel B 右下）**：`technical_indicators.md` 包含当日快照（如 2026-06-09 收盘 399.50、RSI(6)=36.61、MACD 柱 -5.28、KDJ/布林带）及近 10 日轨迹，要求开放式产出结构化分析报告。

---

## 2. 基准构建与纵向评测协议（Sec 3.2–3.3, Sec 4.1 & App. A–B）

每个场景 $s$ 由三类来源归纳为五元组场景规范（Eq. 1，p.4）：
$$\mathcal{S}_s = \Phi(D_s, P_s, \mathcal{C}_s^{\text{eligible}}) = (O_s, E_s, A_s, Y_s, K_s)$$
分别为业务目标与范围 $O_s$、必需输入 $E_s$、专业操作与校验 $A_s$、期望交付物 $Y_s$、合规边界与约束 $K_s$。以 Appendix A 的「财务报表分析」场景为例，6 个案例横跨健康制造企业、周期下行、利润与现金流背离、财报红旗预警、多风险违约贸易商、仅有 3 份残缺报表的民企（强制拒答补齐、禁止臆造推算）；共享 **32 条（27 条业务 + 5 条报告质量）共 100 分 Rubric** 及 **7 条红线合规项（`RED-1`–`RED-7`，如虚构数据、无依据填补缺失项、缺范围声明、违规担保审批/收益）**。

![Figure 2 编号红框标注](images/annotated/fig2-construction-protocol-boxes.png)

*Figure 2（原文 p.5，红框标注版；[原图](images/fig2-construction-protocol.png)）：基准构建三步法（A）与跨任务自进化评测闭环（B）。*

- **`[1]` Define scene（构建源 → 脱敏 → 五元组规范）**：整合机构场景简述 $D_s$、实务验证流程 $P_s$ 与候选案例池 $\mathcal{C}_s$，经发布许可审核与脱敏/隐藏敏感字段（保留数值逻辑、时间线与决策条件），落成五元组 $\mathcal{S}_s$。
- **`[2]` Construct tasks（选 6 异质案例 → 打包 → 两步审校）**：排除仅表面改数字的同质题，组装任务包（Agent 仅见请求与输入文件，元数据与参考答案隐藏），经两步专家审校确认设定、文件完整度与计算结论。
- **`[3]` Build & Review rubric（一场景一 Rubric → 双专家交叉审校）**：专家 1 起草评分条文/分值/数值容差（`<0.5` 百分点）与不适用（N/A）条件，专家 2 将 Rubric 逐一试用于全部 6 题修正漏项冲突，总计约 1,200 人时产出 120 题 / 20 套 Rubric / 775 份文件。
- **`[4]` 全局交错 120 题流（Panel B 上）**：120 题独立随机打乱 **3 次**（$K=3$），同场景 6 题分散在大量其他场景题目之间，考验持久经验的留存与跨干扰检索。
- **`[5]` 三阶段单题自进化闭环（Panel B 下，Algorithm B.1）**：Stage 1 执行写 `model_result.md` → Stage 2 独立裁判（`Claude Code` + `Claude Opus 4.6`，看到 `input/`、`RUBRIC.md`、`model_result.md`）将扣分项与证据写入 `judge.md` → Stage 3 **续接 Stage 1 原会话**读取 `judge.md` 反思并更新持久经验（memory/skills）→ 关闭会话清除原始对话，进入下一题。配对 `No-evolution` 组每题前重置状态。

裁判一致性人工复核（Sec 4.1，p.6）：金融专家与 `Claude Opus 4.6` 裁判在 1 轮完整 120 题上独立套用同一 Rubric，双向混合绝对一致性 **`ICC(A, 1) = 0.95`**（95% CI: `[0.93, 0.97]`），平均绝对分差 **1.6 分**、最大 **5 分**（百分制）。

---

## 3. 核心实验结果与诊断分析（Sec 4.2–4.3）

四套框架统一使用 **`Qwen3.7-Max`**（1M 上下文、64K 最大输出、贪婪解码 `temperature=0`），三轮全局交错流取均值。

### 3.1 总体成绩、净增益与 Token 开销（Table 3 & Table 4）

![Table 3: Performance, self-evolution gain, and agent-side cost by scaffold](images/table3-main-results.png)

*Table 3（原文 p.7）：四套自进化框架的进化后得分、合规违规次数、相对 state-reset 对照的配对增益，以及执行/反思/总 Token 开销（单位 $10^4$ tokens/题）。*

- **三项榜首各属不同框架**：最终任务质量与合规最优为 **Letta**（`91.65` 分 / `0.09` 次违规），配对净涨幅最大为 **Codex**（`+19.37` 分 / 合规降 `0.44` 次），成本最低为 **GenericAgent**（`21.78×10⁴` tokens/题，不到 Claude Code `76.50×10⁴` 的三分之一）。
- **开销结构分化**：Claude Code（反思 `60.19` vs 执行 `16.31`）与 Codex（反思 `48.22` vs 执行 `20.53`）绝大部分 Token 花在反思整理；Letta 反思轻（`17.87`），但因每次模型调用都全量注入全部 core memory blocks，执行开销最高（`32.56`）；GenericAgent 靠紧凑 Markdown 与 L0 标题索引按需加载，两端皆省。
- **由表反推的 state-reset 基线（未直接列出的隐藏信息）**：`Score - ΔScore` 分别为 Claude Code `71.58`（与 Table 5 吻合）、Codex `71.80`、Letta `73.83`、GenericAgent **`74.01`**——不进化时 GenericAgent 裸分反而是四个里最高的，进化后垫底（`83.34`）主因是经验激活率低。

![Table 4: Longitudinal gains and experience utilization by agent scaffold](images/table4-longitudinal-utilization.png)

*Table 4（原文 p.7）：同场景早期（第 1–3 次）与后期（第 4–6 次）配对增益，以及经验激活次数与激活/未激活子集分差。*

- **单调纵向累积**：全部四套框架在同场景第 4–6 次出现时（Late）的得分增益均显著高于第 1–3 次（Early），多涨 **`+6.10` 至 `+8.70` 分**（Letta `+8.70`、Codex `+8.50`、Claude Code `+7.24`、GenericAgent `+6.10`），合规降幅亦增加 `0.02–0.10` 次/题。
- **检索激活瓶颈**：Letta 常驻注入为 `120/120`；选择性检索三家中 Codex 激活 `102/120`、Claude Code `87/120`，而 GenericAgent 的纯标题 L0 索引常只含单个关键词导致漏召回，仅激活 `71/120`。三家激活子集比未激活子集高 **`+8.31` 至 `+9.06` 分**。

![Figure 3: Self-evolution diagnostics over three runs](images/fig3-diagnostics.png)

*Figure 3（原文 p.8）：左图展示同场景第 1–6 次出现的配对得分增益曲线（虚线分 Early/Late，右标 Late−Early 差值）；右图展示五项归一化能力维度在 120 题上的增益热力图（百分点）。*

- **五维拆分（Figure 3 右）**：所有框架在 5 个维度均为正增益，且 **Report quality（报告质量）** 涨幅一致最大（`+6.85` 至 `+18.17 pp`，Claude Code 达 `+18.17 pp`），说明结构、覆盖度与表达规范最容易跨任务沉淀；归一化合规增益为 `+1.93` 至 `+6.74 pp`。
- **注意 Rank 1 起点非零（Figure 3 左）**：每个场景**首次出现（Rank 1）**时四套框架就已有约 `+4` 到 `+7.5` 分的增益，表明来自其他已做场景的通用规范（报告框架、合规声明等）已发生跨场景正迁移。

### 3.2 关键诊断实验：经验载体、反馈形式与场景隔离（Table 5 & Table 6）

![Table 5: Experience-carrier configurations in Claude Code](images/table5-carriers.png)

*Table 5（原文 p.8）：Claude Code 内不同经验载体的全量消融（固定专家 Skill 不含反思阶段）。*

- **反直觉核心发现——Skill-only 吊打无约束 Memory+Skills**：`Skill only` 拿下 **`93.71` 分、仅 `0.05` 次违规**，比默认放开两者的 `Memory + skills`（`89.47` / `0.11`）高 **+4.24 分** 且反思 Token 从 `60.19` 降到 `44.03`，甚至比 `Memory only`（`90.42` / `0.09`）和直接给场景参考流程写成的 `Fixed expert skill`（`86.67` / `0.13`）分别高 `+3.29` 和 `+7.04` 分！
- **根因（轨迹审计，Sec 4.3 & App. C）**：同时允许自由写 Memory 和 Skill 时，反思把一次更新拆散在两处，后续执行往往只检索其中一处，造成**可执行流程碎片化**；纯 Skill 把数据校验、公式（如 Appendix C 的杜邦连环替代法公式）、失败清单与交付前自检集中到同一套可执行规程中，复用最完整。

![Table 6: Feedback design and scene isolation by agent scaffold](images/table6-feedback-isolation.png)

*Table 6（原文 p.9）：左半为「针对性诊断反馈 − 完整参考答案」差值；右半为「单场景隔离跑 − 全局交错混跑」差值（正值表示隔离组得分更高，但违规次数也更多）。*

- **诊断反馈显著胜过完整参考答案（Table 6 左）**：固定其余设置，用逐项扣分诊断替代整篇参考答案，四套框架得分高 **`+3.95` 至 `+7.93` 分**、合规违规降 **`0.06–0.14`** 次/题，选择性检索激活次数增 **`+4` 至 `+9`** 次。参考答案只是一份合格样本，诊断反馈则把漏项与违规直接转成显式修改靶点。
- **场景隔离 vs 全局交错的稳定权衡（Table 6 右）**：在 360 份输出/框架上对照同顺序隔离跑与全局混跑，隔离跑全线提高任务分（`+1.09` 至 `+4.17` 分，其中全量注入核心记忆的 Letta 受益最大 `+4.17`，说明混跑下跨场景记忆竞争最重），但全线增加合规违规（`+0.02` 至 `+0.12` 次/题），证明交错流把“核查证据、声明职责边界、禁作收益担保”等跨场景合规习惯带到了其他场景。

---

## 4. 读者批判与局限分析（分析，非原文主张）

1. **Stage 2→3 存在强裁判 + 共享 Rubric 的「有监督细则蒸馏」效应**：Appendix B/C 明确显示，每题结束后 `Claude Opus 4.6` 读隐藏 `RUBRIC.md` 生成逐条扣分原因写入 `judge.md`（例如点名缺“核心利润/利润总额”、缺“连环替代法量化杜邦贡献”），而同场景 6 题共享同一份 `RUBRIC.md`。因此主实验很大程度上测的是**在强教师逐项纠错下的 SOP 提炼与记忆检索能力**，而非无监督/稀疏信号自进化——这也直接解释了为何动态演化后的 `Skill only`（93.71）能反超人工写的 `Fixed expert skill`（86.67）达 +7.04 分（前者能精准对齐裁判 Rubric 的具体细项与容差要求）。
2. **单底座模型 & 单裁判家族**：全文仅评估 `Qwen3.7-Max` 一个执行模型，跨模型泛化（小模型、非 Qwen 家族）未验证；裁判全走 `Claude Code + Claude Opus 4.6`，且增幅最大的维度恰好是 `Report quality`（+15.88–18.17 pp），无法完全排除单裁判对特定报告版式/话术的风格偏好（即便 1 轮人工校验达 `ICC(A,1)=0.95`）。
3. **统计离散度与未激活子集的选择偏差**：Table 3–6 只报 3 轮均值，未给标准差/置信区间或配对显著性检验；Table 4 的 `Act. score - Non-act.`（+8.31–9.06）混杂了题目难度与同场景位次（Rank 1 天然缺同场景经验，且 Agent 自信时会主动跳过检索），不能直接解读为“激活经验的纯因果提升”。
4. **成本口径未含裁判开销**：Table 3 仅统计被测 Agent 侧 Token，未计入每题一次 `Claude Opus 4.6` 裁判成本；且 Claude Code 反思开销（`60.19×10⁴`）已是执行开销（`16.31×10⁴`）的 **3.7 倍**，在真实线上高频部署时反思成本控制（如像 Letta/GenericAgent 压缩反思）非常关键。
5. **细节与开源状态**：arXiv 摘要注释写 `22 pages, 4 figures`，实际 v2 PDF 为 23 页、3 张正文可视化图 + 4 个附录文本面板；Figure 2 Panel A 框内存在 `"De-identify / R edact"` 断行小瑕疵；数据与代码目前挂在匿名评审链接 `anonymous.4open.science/r/finevobench-710A/`，需等评审结束确认正式开源仓库与许可协议。

---

## BibTeX

```bibtex
@article{deng2026finevobench,
  title={FinEvo-Bench: A Longitudinal Benchmark for Self-Evolving Agents in Professional Financial Workflows},
  author={Deng, Bo and Zhou, Kang and Guo, Lifan and Tao, Chongyang and Chen, Xuanren and Xie, Chenggang and Liang, Renzhao and Chen, Feng and Zhang, Chi},
  journal={arXiv preprint arXiv:2608.06144},
  year={2026},
  url={https://arxiv.org/abs/2608.06144}
}
```
