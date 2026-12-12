# Agent Skills 专题地图（16 篇）

> 收录以 `SKILL.md` 等**可复用、可组合、可演化外部过程/知识包（Agent Skills）** 为核心研究对象的工作（共 **16 篇**，含 **4 篇**已完成全文精读 `✅`）。聚焦四大主题：**文本/轨迹离线优化与生产演化**、**RL 协同演化与生命周期治理**、**超图/分组检索与子代理隔离执行**、**全链路消费实证与组合兼容性**。
>
> 与周边子方向的边界：
> - 以“记忆读写与认知记忆技能”为核心（如 `MemSkill`、`AutoMem`）保留在 [Agent/Memory](../Memory/)；
> - 专门评测 Agent Skills 增益与抽样审计的纯基准工作（`SkillsBench`、`SkillsBench-Audit`、`Skill-Uptake-Audit`）保留在 [Agent/Evaluation-Benchmark](../Evaluation-Benchmark/)；
> - 泛化到代码库整仓改造或通用执行器代码的递归演化保留在 [Agent/RSI](../Harness-RSI/)；
> - 纯运行时上下文与不带自进化闭环的执行底座见 [Agent/Harness](../Harness-RSI/)。

---

## 1. 文本 / 轨迹优化、元优化与生产持续演化（6 篇）

| 论文 | 发表 / ID | 机构 | 核心机制 | 状态 |
|---|---|---|---|---|
| [SkillOpt](./%5BNeurIPS%202026%20Spotlight%5D%20SkillOpt%20%28Microsoft-%E4%B8%8A%E4%BA%A4%29%20%E2%9C%85/) | **NeurIPS 2026 Spotlight** (`2605.23904`) | **Microsoft** / SJTU / 同济 / 复旦 | 文本空间一阶优化器：mini-batch 成败分拆反思 + `ADD/DEL/REP` 编辑预算 `L_t` + 验证单调门控 + 被拒缓存 + epoch 慢/元更新；52/52 实测格最优，GPT-5.5 均值 `58.8%→82.3%` | 已通读（含红框图解） |
| [SkillGen](./%5BNeurIPS%202026%5D%20SkillGen%20%28LMU-Notre%20Dame-Microsoft%29%20%E2%9C%85/) | **NeurIPS 2026** (`2605.10999`) | LMU Munich / Notre Dame / **Microsoft Research** | 成败轨迹聚类配对对比归纳出单份 Skill，逐题净修复数门控上线，8 模型留出集平均 `+3.27~+10.08` pp | 已通读（含红框图解） |
| [Skill^∞](./%5BArxiv%202610.35434%5D%20Skill-Infinity%20%28NUS%29/) | arXiv 2610.35434 | NUS | **自指元技能**：用同一份可更新 Meta-Skill 递归优化下游任务 Skill 与 Meta-Skill 自身（原归 `RSI` 第 2 节） | 基础收录 |
| [HyperSkill-GRPO](./%5BArxiv%202611.15178%5D%20HyperSkill-GRPO%20%28NTU%29/) | arXiv 2611.15178 | **NTU Singapore** | 免权重训练全模态 GRPO：语义簇+超边组合 + **失败样本反事实翻盘检验准入**（注意与下表 NeurIPS 2026 *HyperSkill* `2608.16114` 消歧） | 基础收录 |
| ⭐ [AGL-SKILL](./%5BArxiv%202611.31794%5D%20AGL-SKILL%20%28Microsoft%29%20%E2%AD%90/) | arXiv 2611.31794 | **Microsoft Research Asia** | 直接把通用 Coding Harness 本身当作 Skill 优化器自主迭代工作流与代码，5 基准全面超越专用优化器 | 基础收录 |
| ⭐ [SKILLTIDE](./%5BArxiv%202612.04441%5D%20SKILLTIDE%20%28%E6%AD%A6%E5%A4%A7-%E8%85%BE%E8%AE%AF%29%20%E2%AD%90/) | arXiv 2612.04441 | Wuhan U. / **Tencent TEG** / CUHK | 腾讯百万卡级平台半年 30 团队 1,277 MAU 实证：执行回执转回归用例 + 局部受控演化，缺陷率 `15.29%→3.05%` | 基础收录 |

---

## 2. RL 协同演化与动态技能生命周期管理（4 篇）

| 论文 | 发表 / ID | 机构 | 核心机制 | 状态 |
|---|---|---|---|---|
| [SkillOS](./%5BNeurIPS%202026%5D%20SkillOS%20%28DeepMind-UIUC%29/) | **NeurIPS 2026** (`2605.06614`) | **Google DeepMind** / **UIUC** | 冻结强闭源执行器，RL 专训 8B **Skill Curator** 在分组任务流上学会插入/修改/删旧，利用后续题做延迟归因 | 基础收录 |
| [SkillRL](./%5BNeurIPS%202026%5D%20SkillRL%20%28UNC%29/) | **NeurIPS 2026** (`2602.08234`) | UNC | 差异化蒸馏分层 `SkillBank`（10–20× 压缩原轨）注入 GRPO 训练并与策略权重协同递归扩库 | 基础收录 |
| [SkillMaster](./%5BNeurIPS%202026%5D%20SkillMaster%20%28%E6%B8%85%E5%8D%8E-%E5%B1%B1%E5%A4%A7%29/) | **NeurIPS 2026** (`2605.08693`) | Tsinghua / 山大 | 去外部强教师：Agent 自调 `propose/update/keep_skill` + 探针反事实效用奖励 + DualAdv-GRPO，ALFWorld 达 **98.7%**（`SkillRL +8.8`） | 基础收录 |
| [SkillForge](./%5BNeurIPS%202026%5D%20SkillForge%20%28%E4%B8%AD%E7%A7%91%E9%99%A2-%E6%B8%85%E5%8D%8E%29/) | **NeurIPS 2026** (`2610.09832`) | 中科院 / Tsinghua | 预淘汰冷启动 + `Trial→Active→Stable↔Retired` 四态防抖生命周期机解决“延迟过时”并收缩库体积（开源 SkillFurnace） | 基础收录 |

---

## 3. 结构化检索、子代理隔离与可执行组合编排（4 篇）

| 论文 | 发表 / ID | 机构 | 核心机制 | 状态 |
|---|---|---|---|---|
| [HyperSkill](./%5BNeurIPS%202026%5D%20HyperSkill%20%28Northwestern-USC%29%20%E2%9C%85/) | **NeurIPS 2026** (`2608.16114`) | Northwestern / USC / UIC | $n$-元超图联结子任务与正/负技能节点 + 子任务/轨迹双路超边检索 + 共现度 $\kappa(v)$ 排序 + 周期质量剪枝与传播合并；GPT-4o GAIA **44.24%** | 已通读（含红框图解） |
| [Subagents vs Agent Skills](./%5BNeurIPS%202026%5D%20Subagents-vs-Agent-Skills%20%28Microsoft-Cornell%29%20%E2%9C%85/) | **NeurIPS 2026** (`2609.09233`) | **Cornell** / **Microsoft Research** | OpenHands 严格对照 7 模型：显式 I/O 契约胜于执行形式本身；中小模型与 263 干扰词下 Subagent 稳居上风；多层库须 **Hybrid 路由+子执行** | 已通读（含红框图解） |
| [GoSkills](./%5BNeurIPS%202026%5D%20GoSkills%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-%E4%B8%AD%E5%A4%A7-UCSD%29/) | **NeurIPS 2026** (`2605.06978`) | 港中深 / 中大 / UCSD | 不改技能内容、仅重组织检索输出：以类型化技能图合成 `START/SUPPORT/CHECK/AVOID` 角色群组并防约束丢失（Coverage Debt），TB2 逆负为正 `60.7%` | 基础收录 |
| [MetaSkill](./%5BNeurIPS%202026%5D%20MetaSkill%20%28TokenRhythm-%E8%A5%BF%E7%94%B5%29/) | **NeurIPS 2026** (`2610.24723`) | TokenRhythm / 西电 | 「内部保留自然语言，技能间边界做形式化 DAG」混合运行时，显著压低多技能组合时的漏步、乱序与中间产物丢失 | 基础收录 |

---

## 4. 全链路消费实证与组合兼容性审计（2 篇）

| 论文 | 发表 / ID | 机构 | 核心机制 | 状态 |
|---|---|---|---|---|
| [SkillLens](./%5BNeurIPS%202026%5D%20SkillLens%20%28%E5%A4%8D%E6%97%A6-Microsoft-%E4%B8%8A%E4%BA%A4%29/) | **NeurIPS 2026** (`2605.23899`) | 复旦 / **Microsoft** / SJTU | `Experience→Extraction→Consumption` 6 模型 × 5 基准交叉研究：揭露「强提取器 $\neq$ 强消费者」与表观 LLM 裁判陷阱（仅 `46.4%`），提炼三项有效规则成 Meta-Skill 令 **9/9 格正增** | 基础收录 |
| [When Skills Fail to Compose](./%5BArxiv%202611.34398%5D%20When-Skills-Fail-to-Compose/) | arXiv 2611.34398 | Newcastle U. 等 | 评估独立学得技能在多步叠加组合时的兼容性冲突与性能保持率：显式多步接口远稳于隐式混合注入 | 基础收录 |

---

## 跨子方向关联

- **Memory 中的「认知技能化」姊妹篇**：[Agent/Memory](../Memory/) 收录的 [MemSkill (NeurIPS 2026)](../Memory/%5BNeurIPS%202026%5D%20MemSkill%20%28NTU%29%20%E2%9C%85/) 与 [AutoMem (NeurIPS 2026)](../Memory/%5BNeurIPS%202026%5D%20AutoMem%20%28Stanford%29/) 把记忆写入/检索操作本身建模为可学习技能，与本目录高度互补。
- **Evaluation-Benchmark 中的 Skill 基准与审计**：[SkillsBench ⭐](../Evaluation-Benchmark/%5BNeurIPS%202026%5D%20SkillsBench%20%28Berkeley-Stanford-CMU%29%20%E2%AD%90/)、[SkillsBench-Audit ✅](../Evaluation-Benchmark/%5BArxiv%202611.33943%5D%20SkillsBench-Audit%20%28NUS%29%20%E2%9C%85/) 与 [Skill-Uptake-Audit ✅](../Evaluation-Benchmark/%5BArxiv%202612.01715%5D%20Skill-Uptake-Audit%20%E2%9C%85/) 构成技能有效性与读取率的评测锚点。
- **Harness / RSI 边界对照**：在运行时何时保留在主窗口还是派生给 Subagent 可与 [Agent/Harness](../Harness-RSI/) 对读；跨文件源码级自我重写仍保留在 [Agent/RSI](../Harness-RSI/)（如 `RRSI`、`Harness²`、`Self-Regression-Test`、`Which Failure Does an Intervention Repair?`）。
