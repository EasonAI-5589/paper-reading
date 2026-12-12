# Subagents vs Agent Skills: Executing Reusable Knowledge for Long-Horizon Agentic Tasks

> **元信息**
> | 字段 | 内容 |
> |---|---|
> | 标题 | Subagents vs Agent Skills: Executing Reusable Knowledge for Long-Horizon Agentic Tasks |
> | 作者 | Wasu Top Piriyakulkij, Rachel Lawrence, Alicia Curth, Sushrut Karmalkar, Niranjani Prasad |
> | 单位 | Cornell University, Microsoft Research Cambridge |
> | 发表 | NeurIPS 2026 Poster |
> | arXiv | [2609.09233](https://arxiv.org/abs/2609.09233) |
> | 主方向 | [Agent / Skills](../README.md)（关联 [Agent / Harness](../../Harness-RSI/README.md) 与 [SkillsBench](../../Evaluation-Benchmark/%5BNeurIPS%202026%5D%20SkillsBench%20%28Berkeley-Stanford-CMU%29%20%E2%AD%90/)） |
> | 状态 | `✅` 已完成全文精读与红框图表解析 |

---

## 当前深度

`全文精读（执行范式对比图 + 准确率主图红框精讲 + 全量扩展性/层级树/提示词图表留档）`

## 一句话总结

在相同的 `SKILL.md` 技能包下，到底该把指令直接塞进主上下文（**Agent Skill**）还是派生独立窗口的子代理执行（**Subagent**）？这篇来自微软研究院剑桥分部与康奈尔大学的工作在 **OpenHands SDK** 上做了严格受控对照实验，得出三点颠覆工程直觉的结论：**（1）过程化 + 显式输入输出契约（Procedural + I/O Contracts）的质量远大于执行范式本身；（2）在中小推理模型与高干扰词库下，Subagent 凭借上下文隔离大幅胜过 Agent Skill（且为 GPT-5.3-Codex 95.3% 任务压低峰值上下文长度），但总计费 Token 高出一截；（3）一旦技能库进入多层目录树/图检索结构，纯 Subagent 几乎归零瘫痪，最优架构是「高层 Agent Skill 路由 + 底层 Subagent 执行」的混合模式（Hybrid）。**

## 核心贡献

1. **首个隔离「技能包质量」与「执行形态」的严格受控基线**：在 [SkillsBench](../../Evaluation-Benchmark/%5BNeurIPS%202026%5D%20SkillsBench%20%28Berkeley-Stanford-CMU%29%20%E2%AD%90/) 上筛选出成功轨迹可合成为「显式 I/O 契约过程包」的 **64 题子集**，改造 **OpenHands SDK**（放开 MCP 工具超时至 **2 小时**、关闭自动后台检索干扰），横跨 7 个开源/闭源模型（`Ministral-8B` 至 `gpt-5.3-codex`）比较两种形态的真实收益与成本。
2. **揭示「I/O 契约重写」比换框架更关键**：人类手写的原始 SkillsBench 技能大多只讲领域背景而缺少明确的 `Expected input / Output` 规范；将其改写成具备明确输入输出界面的过程包后，不论 Agent Skill 还是 Subagent，中强模型的任务准确率立刻跨越式翻倍甚至三倍。
3. **拆解峰值上下文 vs 总 Token、干扰抗性与层级库崩溃机制**：定量证明 Subagent 虽然通过剥离中间过程成功将强模型任务峰值窗口压低（70.3%–95.3% 任务显著降低 peak context），代价却是总消耗翻倍级的跨上下文通信与重初始化开销（Figure 4）；但在多达 **263 个干扰技能** 的噪音环境下抗退化能力远胜单窗口；进一步在树/图结构技能库实验（Appendix A.1 / Figure 5）发现纯 Subagent 会彻底丢掉导航全局性而坍塌，从而证明 **Hybrid（Agent Skill 读高层目录 + Subagent 跑叶子过程）** 的必要性。

## 对我们的用处

- **写任何新 Agent Skill 基准或工具框架前的「工程避坑指南」**：
  1. 不要再只往 `SKILL.md` 堆人类经验长文——按本文 Figure 10 / 11 的接口范式强制补全 `Expected input` 与 `Output` 契约，是中小型模型能不能触发和用对 skill 的决定性开关；
  2. 评测或设计多 Skill 协同系统时，不能只比单窗口 `Agent Skill`，务必区分「主上下文 Peak Length 敏感场景（选 Subagent）」vs「总计费 Token 敏感 + 前沿模型饱和场景（选 Agent Skill）」；
  3. 只要技能库超过几十个、开始分层建树（如 `skill-tree` / `MemSkill` / `HyperSkill`），**绝不能从根节点就直接 spawn Subagent**，而应采用论文验证胜出的 **Hybrid 双层形态**（主上下文浏览/路由，叶子过程外包给子上下文隔离运行）。

---

## Subagents vs Agent Skills：论文大纲

### 1. 形式化对比：单窗口累计 vs 隔离派生与通信代价

本文先明确定义工具调用型 Agent 的状态转移轨迹 $c_{t+1} = c_t \oplus (r_t, k_t, x_t, o_t)$，并对比两种常见开源技能标准（如 Claude Code Skills / Agent Skills 规范）的执行落地机制：

![Subagents vs Agent Skills Fig 1 Boxes](./images/annotated/fig1-execution-modes-boxes.png)
*图 1 红框精讲（基于论文 Figure 1 标注；[原始高清原图](./images/fig1-execution-modes.png)）：展示同一套 `SKILL.md` 技能在两种运行时架构里的上下文占有形态。*

**红框逐框精讲：**
- `[1]` **Agent Skill（单窗口累加型）**：用户提问（绿）、多次动态加载进来的 `SKILL.md` 正文（粉红）、以及每一次思考工具回传与推理过程（蓝）**全部堆在同一个 `Main context` 中持续滚雪球**。优点是共享全部历史推理、无派生通信代价；缺点是多技能依次调用后上下文极长、早期规则与工具噪音极易互相污染干扰。
- `[2]` **Subagent 主控上下文（主窗口极大瘦身）**：主 Agent 只保留核心规划和摘要输出，把每个子任务打包为受控提示词（黄色 `communication` 条），**完全绕开子任务的冗长中间试错痕迹**，因此主窗口体积显著缩水，代价比 Agent Skill 多出主-子交互间的参数与终态摘要通信成本。
- `[3]` **Subcontext 1 & 2 隔离窗口执行**：每个子任务都会创建一个全新的空白子上下文，只注入该技能自己的 `SKILL.md` 指令体、主代理传递的 `{task}` / `{input_info}` 与资源路径 `{skill_dir}`，在无干扰环境中独立推理完成后只按严格格式把最终产物写回主上下文。

### 2. 实验设置与核心主结论：I/O 契约与模型强弱的交互效应

作者在 **SkillsBench** 原库（87 题）中选出通过成功轨迹能够稳定合成为「带清晰接口声明过程技能包」的 **64 个核心任务**，在 **OpenHands SDK**（工具超时放宽至 2 小时并关闭框架自带隐式 skill 召回）下系统对比 7 个基础模型（`Ministral-8B`、`Gemma-4-12B`、`Qwen3.5-9B`、`Mistral-Large-3.1`、`gpt-5.4-mini`、`Kimi-K2.6`、`gpt-5.3-codex`）与 5 种配置：无技能、人工原版技能（`no I/O contracts`）下的 Agent Skill / Subagent、作者合成带输入输出契约的过程包（`procedural + I/O contracts`）下的 Agent Skill / Subagent。

![Subagents vs Agent Skills Fig 2 Boxes](./images/annotated/fig2-main-accuracy-boxes.png)
*图 2 红框精讲（基于论文 Figure 2 标注；[原始高清原图](./images/fig2-main-accuracy.png)）：跨越 7 个能力梯度的基础模型与 5 组技能/执行对照。*

**红框逐框精讲：**
- `[1]` **中小模型区（Gemma-4-12B / Qwen3.5-9B / Mistral-Large-3.1）是 Subagent 的绝对主场**：当使用原版缺 I/O 契约的技能时，两种执行方式成绩全部贴在 0.17 以下几乎失效；换成作者合成的 `procedural + I/O contracts` 后，**Subagent（深红柱）表现显著压制 Agent Skill（深绿柱）**——分别抬升至约 `~0.40` vs `~0.17`（Gemma-4-12B）、约 `~0.45` vs `~0.22`（Qwen3.5-9B）与约 `~0.55` vs `~0.26`（Mistral-Large-3.1）。原因在于小模型在单窗口里极易被多轮无关轨迹冲散对 `SKILL.md` 约束的遵循，隔离窗口强迫其“专心干这一步”。
- `[2]` **强模型区（gpt-5.4-mini → Kimi-K2.6 → gpt-5.3-codex）分歧逐渐弥合**：在 `gpt-5.4-mini` 上 Subagent 依然保持明显优势（约 `~0.71` vs `~0.55`）；但进入 `Kimi-K2.6`（均接近 ~0.80）与顶级编码模型 `gpt-5.3-codex`（均稳定在 **~0.85**）时，长上下文抗干扰能力让 **Agent Skill 完全追平 Subagent**。说明前沿模型本身具备极强的工作记忆隔离力。
- `[3]` **接口定义（I/O Contracts）是全表第一推动力**：对比浅绿/浅粉柱（`no I/O contracts`）与深绿/深红柱（`procedural + I/O contracts`），几乎在每一个非极弱模型上**重写接口规范带来的跨度远大于切换执行模式的差异**（例如 `gpt-5.3-codex` 在原版 Subagent 仅约 ~0.61，补全过程 I/O 契约后跃升至 ~0.85；原版 Skill 下 Agent Skill 在 gpt-5.3-codex 上约 ~0.71 甚至反超原版 Subagent ~0.61）。

### 3. 上下文峰值 vs 总 Token 消耗、干扰技能压测与调用频次

![Subagents vs Agent Skills Fig 4](./images/fig4-peak-and-tokens.png)
*图 4（论文 Figure 4）：**左图**展示单任务上 Subagent 比 Agent Skill 拥有更低峰值上下文长度（Peak Context Length）的任务占比——中小弱模型经常迷失或提前结束所以不占优（Ministral-8B `28.1%`、Mistral-Large-3.1 `32.8%`），而中强模型 **59.4%（Qwen3.5-9B）→ 70.3%（gpt-5.4-mini）→ 79.7%（Kimi-K2.6）→ 95.3%（gpt-5.3-codex）** 的任务峰值窗口显著变窄；**右图**揭示硬币背面——由于每次派生子代理都要重新装载 prompt 并往返传递参数/结果，**Subagent 的总平均消耗 Token（红柱）全面高于 Agent Skill（绿柱）**（在多个模型上接近 `175k–200k` vs `100k–140k` tokens/task）。*

![Subagents vs Agent Skills Fig 3 Distractors](./images/fig3-distractors.png)
![Subagents vs Agent Skills Fig 6 All Distractors](./images/fig6-all-distractors.png)
*图 3 与图 6（论文 Figure 3 & 6）：向可用列表注入 **0 / 100 / 200 / 263** 个混淆干扰技能（Distracting Skills）后的抗压曲线。当干扰工具膨胀到 263 个时，中小型模型的 **Agent Skill（虚线）剧烈坍塌**（`Qwen3.5-9B` 从约 ~0.48 暴跌到 ~0.16–0.22、`Mistral-Large-3.1` 从约 ~0.63 跌至 ~0.26、`gpt-5.4-mini` 从 ~0.80 跌至 ~0.55），而 **Subagent（实线）退化明显平缓**（`gpt-5.4-mini` 仍稳守 ~0.71 以上，`Qwen3.5-9B` 守在 ~0.41–0.46）；只有 `gpt-5.3-codex` 在两条线上都几乎不受 263 个干扰项影响（横平在 ~0.85）。*

![Subagents vs Agent Skills Fig 7 Skill Calls](./images/fig7-skill-calls.png)
*图 7（论文 Figure 7）：不同模型在每项任务上平均调用技能的次数。Subagent 模式下的技能调用频次一致高于单窗口 Agent Skill（如 `gpt-5.4-mini` 由约 0.7 次跳到 ~2.5 次、`Mistral-Large-3.1` 由 ~2.0 次升至 ~3.8 次），说明隔离封装成子代理工具后更易被模型视作清晰干净的可调用动作原语。*

### 4. 层级技能库下的崩溃陷阱与 Hybrid 混合解法 + 提示词/接口规范原件

![Subagents vs Agent Skills Fig 5 Hierarchy](./images/fig5-hierarchy.png)
*图 5（论文 Appendix A.1 Figure 5，Qwen3.5-9B）：当技能不再扁平陈列，而是组织成多级树（`hier tree h2/h3`）、有向图（`hier graph h2/h3`）或 `two-level task tree` 时，**`Fully subagent`（纯红柱）彻底崩溃至 `<0.08`！** 因为子代理只看到局部子树、缺少顶层主窗口积累的路径线索无法递归向下定位；相反，**`Hybrid`（绿色柱，顶层发现路由跑在 Agent Skill 主窗口 + 具体原子技能落地隔离到 Subagent 执行）** 在 `hier graph h2`（`~0.61`）和 `two-level task tree`（`~0.64`）一举创下全场最高分。*

![Subagents vs Agent Skills Prompts](./images/fig8-9-prompts.png)
![Subagents vs Agent Skills Spec 1](./images/fig10-skill-spec1.png)
![Subagents vs Agent Skills Spec 2](./images/fig11-skill-spec2.png)
*图 8–11（论文 Appendix Figure 8–11 原件）：**图 8** 为实验统一使用的极简 OpenHands 系统提示；**图 9** 为派生 Subagent 时的任务模板，显式注入 `TASK / INPUT INFORMATION / KNOWLEDGE ({skill_body}) / {skill_dir}` 并强制要求在 `FINAL message` 回传产物或精确路径；**图 10–11** 给出两位主角代表 `vulnerability-record-normalization` 与 `offline-vulnerability-scan` 的合成技能说明原件，核心设计即紧跟 `Expected input` 与 `Output` 契约块。*

---

## 局限与开放问题

### 读者批判与启发

1. **受控实验裁剪了 23 题并依赖“成功轨迹合成的干净技能”**：实验只保留了 SkillsBench 87 题中能成功合成出带契约技能的 **64 题子集**，且合成过程本身依赖成功轨迹提取；在尚无历史成功轨迹的零样本新领域，能否直接靠轻量改写写出同等高质量 I/O 契约尚未实证。
2. **「Hybrid 路由 + 叶子执行」与高阶图式库融合潜力极大**：Figure 5 的结论对 [SkillOS](../%5BNeurIPS%202026%5D%20SkillOS%20%28DeepMind-UIUC%29/)、[HyperSkill](../%5BNeurIPS%202026%5D%20HyperSkill%20%28Northwestern-USC%29%20%E2%9C%85/) 和 [SkillLens](../%5BNeurIPS%202026%5D%20SkillLens%20%28%E5%A4%8D%E6%97%A6-Microsoft-%E4%B8%8A%E4%BA%A4%29/) 都有极强启发——与其争论“整套体系该用 Agent Skill 还是 Subagent”，不如把**层级路由/超图检索放进主上下文，把高噪工具流与过程规范封装成带强 I/O 契约的隔离 Subagent**，既避开全量注入 263 项干扰技能时的注意力崩盘，又避免纯子代理在多层目录里“瞎人摸象”。
3. **缺少自适应开关机制（何时派 Subagent、何时留在主窗口）**：本文是静态全切，但对前沿模型 `gpt-5.3-codex` 而言留在单窗口（Agent Skill）既省了近半 total tokens 又能维持 ~0.85 同等精度；引入按任务复杂度/上下文压力动态路由执行模式的元控制器是个顺理成章的后续课题。

---

## 关键结果

| 实验维度 | 核心实证对比 |
|---|---|
| 技能接口重写收益（Fig 2） | `procedural + I/O contracts` 远胜原始人类 Skill：如 `gpt-5.3-codex` Subagent 从 ~0.61 升至 **~0.85**；`Mistral-Large-3.1` 从 `<0.18` 升至 **~0.55** |
| 中模型隔离增益（Fig 2） | `Gemma-4-12B`（~0.40 vs ~0.17）、`Qwen3.5-9B`（~0.45 vs ~0.22）、`gpt-5.4-mini`（~0.71 vs ~0.55）均显示 Subagent 明显高于 Agent Skill |
| Peak Context vs Total Tokens（Fig 4） | Subagent 压低峰值窗口任务占比：**95.3%**（codex）/ **79.7%**（Kimi-K2.6）/ **70.3%**（gpt-5.4-mini），但总耗时 Token 高出约 40%–70% |
| 263 干扰技能压测（Fig 3 / 6） | 263 干扰项下中模型单窗口 Agent Skill 暴跌过半，`gpt-5.4-mini` Subagent 仍稳守 ~0.71 以上 |
| 层级库架构对比（Fig 5） | `Qwen3.5-9B` 在层级树/图下纯 Subagent 跌破 `0.08`，**Hybrid** 冲高至 **~0.64**（`two-level task tree`） |

---

## BibTeX

```bibtex
@inproceedings{piriyakulkij2026subagents,
  title={Subagents vs Agent Skills: Executing Reusable Knowledge for Long-Horizon Agentic Tasks},
  author={Piriyakulkij, Wasu Top and Lawrence, Rachel and Curth, Alicia and Karmalkar, Sushrut and Prasad, Niranjani},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  note={arXiv:2609.09233},
  year={2026}
}
```
