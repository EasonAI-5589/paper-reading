# GDPval: Evaluating AI Model Performance on Real-World Economically Valuable Tasks

- **论文**: GDPval: Evaluating AI Model Performance on Real-World Economically Valuable Tasks
- **作者**: Tejal Patwardhan\*, Rachel Dias\*, Elizabeth Proehl\*, Grace Kim\*, Michele Wang\*, Olivia Watkins\*, Simón Posada Fishman\*, Marwan Aljubeh\*, Phoebe Thacker\*, Laurance Fauconnet, Natalie S. Kim, Patrick Chao, Samuel Miserendino, Gildas Chabot, David Li, Michael Sharman, Alexandra Barr, Amelia Glaese, Jerry Tworek（OpenAI）
- **发表**: ICLR 2026 Poster（[OpenReview hcuEdq6eKD](https://openreview.net/forum?id=hcuEdq6eKD)）
- **arXiv / DOI**: [arXiv:2510.04374](https://arxiv.org/abs/2510.04374)（v1 2025-10-05，29 页）
- **代码 / 数据**: 公开 220 题 Gold 子集与实验性自动裁判服务 [evals.openai.com](https://evals.openai.com)
- **Zotero**: 待补录（见 [zotero/README.md](../../../zotero/README.md)，Zotero 启动后 `zot.py add-arxiv 2510.04374`）

从美国 GDP 贡献超 5% 的前 **9 大行业**（2024 Q2）中筛选数字化任务占比 $\ge 60\%$ 且总薪酬最高的 **44 个职业**（合计年薪资 **$3T**），招募平均 **14 年从业经验**（至少 4 年、录用率 <10%、每职业至少 5 人）的行业专家基于真实工作产物构建 **1,320 道知识工作任务**（Full 集每职业 30 题；开源 **220 题 Gold 子集**每职业 5 题，覆盖 **71.4%** O\*NET 技能与 **63.4%** 工作活动）。每题经过模型预筛与平均 **5 轮人类专家复核**（最少 3 轮，89.07%/89.34% 被评为条件完备）：Full 集平均人工耗时 **8.63 小时**（中位 4.00 小时、最高 605 小时；正文中位数/概览约 7 小时），任务经济价值均值 **$391.44**（Gold 子集均值 **9.49 小时 / $398.46**；成本核算口径中基准人工完成耗时 $HT=404$ 分钟 / $HC=\$361$，人类盲评单次复核耗时 $RT=109$ 分钟 / $RC=\$86$）；**67.7%** 任务依赖多格式参考附件（表格、PPT、PDF、CAD、音视频等，Gold 集最多达 17–38 份参考文件与 36 份交付物）。主评测采用**行业专家盲态配对偏好对比（每题 3 次采样 × 3 位专家 = 9 次对比）**，同步公开基于 `GPT-5-high` 的实验性自动裁判（排除 12/220 因联网、非 Python、字体或语音转写限制不可自动判分的题目）：① **能力榜单与模态分工**：**Claude Opus 4.1** 在 Gold 子集表现居首，**47.6%** 的交付物被人类专家评为优于或持平（wins + ties）专家基准，且在 `.pdf`/`.xlsx`/`.ppt` 版式与视觉审美上占优；OpenAI 系模型随发布时间呈近似线性上升，Table 2 专家胜率依次为 `gpt-4o` **12.5%** → `o4-mini` **29.1%** → `o3` **35.2%** → `gpt-5` **39.0%**（`GPT-5 high` 在纯文本、指令精确遵循与计算准确度上领先）；② **含审校与返工成本后的生产力账本（Table 2）**：不计审核的朴素速度/成本比看似高达 90× / 474×（`gpt-5`），但计入人类审核（$RT=109$ 分钟 / $RC=\$86$）及失败返工时间后，在「Try 1x（先试一次，不达标由人工重做）」模式下 `gpt-4o` 反而变成 **0.87× 更慢、0.90× 更贵**，直到 `gpt-5` 才实现 **1.12× 提速与 1.18× 降本**（Try nx 上限为 **1.39× / 1.63×**）；③ **自动裁判对齐度（A.6.2）**：`GPT-5-high` 自动裁判与人类专家平均一致率为 **65.7%**（66%），仅比人类专家间一致率 **70.8%**（71%）低 5 pp，但在评判高能力 OpenAI 模型时存在自我偏好导致一致率下滑；④ **失败诊断与脚手架消融（Sec 3.3–3.4, A.2.6–A.2.7, A.3）**：Claude、Grok 与 Gemini 主败因在于**指令遵循遗漏**（Gemini/Grok 常只口头承诺而未给出实际文件、忽略参考数据或用错格式），而 `GPT-5 high` 主败因在于**排版格式缺陷**；在 `GPT-5` 败局复审中，最常见为「可用但偏弱」，约 **29%** 属「差或灾难性错误」（含约 **3%** 灾难性误导，另有 23% 复审专家反判模型更好）；将提示词压缩至原长度 **42%**（欠指定版本，删去定位与格式指引）会导致明显降分；而提高推理档位、并在通用提示与容器脚手架中加入「LibreOffice 渲染 PDF 并转 PNG 逐页自查 + 禁用 `U+2011` 连字符 + `CONFIDENCE[XX]` + GET 请求 + `N=4` best-of-N」，把视觉自检率从 **15% 拉高到 97%**、彻底消灭此前波及超半数 PDF 的黑方块缺陷、将 PPT 严重错版率从 **86% 压至 64%**，带来 **+5 pp** 人类胜率增益。

**后续进化原生衍生工作对比：`GDPevo`（[arXiv:2608.03764](https://arxiv.org/abs/2608.03764)，[Prism-Shadow/GDPevo](https://github.com/Prism-Shadow/GDPevo)）**：针对 `GDPval`「静态单轮、条件完备、重度依赖人工盲评且无跨任务学习状态」的局限，PrismShadow 与 NYU 团队于 2026-08 推出进化原生基准 **GDPevo**。该工作以 `GDPval`、`SOP-Bench`、`JobBench` 等 15 个公开基准为种子（Table 6），由 `Codex + GPT-5.5` 多代理全自动流水线（6 名独立审校代理 ≥5/6 票通过 + 难度校准）构建共享 SQLite/HTTP/Web 业务环境的任务组，用**规则杂交（rule hybridization）**将企业隐性原子业务规则拆散进 5 道训练题并在 5 道留出测试题中重新组合，搭配**确定性代码化 Rubric 单测**（6–10 项权重 `{1,2,3}` 的二元规则），并在两天内从 **V1（12 组 120 题：CRM/ERP/Finance）** 扩展到 **V2（24 组 240 题，新增 Healthcare/Legal/Data Analysis）** 以对抗数据污染。在 `SKILL.md` 进化设定下（Table 1 & 3，每题 3 次均值）：① `fewshot`（见训练真值）令 4 组 `Agent = Harness + Model` 配置在留出集全部提分 **+5.21 至 +16.44 pp**（`Opus-4.8 + Claude Code` `50.63% → 67.07%`、`GPT-5.5 + Codex` `49.37% → 64.51%` 且测试耗时成本降 **20.88%**、`GLM-5.2` `46.12% → 60.09%`、`DS-V4-Pro-Preview` `43.58% → 48.79%`），但仍显著低于暴露全部隐性规则的人机 Oracle 上限（**91.6%**）；② **监督形式决定跨领域泛化与负迁移**：`fewshot` 在 `CRM/ERP/Finance` 跨组矩阵中 5/6 非对角线为负（最差 **-5.0 pp**），而基于评分反馈迭代的 `reflect-3` 迁移更稳健（最高 **+6.5 pp**、最差仅 **-1.0 pp**）；③ **底座模型主导进化幅度**：在 `GPT-5.5 / Codex` 上极简 1 句话 `Naive creator`（**+15.46 pp**）优于 Claude Code / Codex / DeepAgents / OpenCode 内置技能生成器（**+11.13 至 +13.03 pp**）；④ 案例剖析（`tg018` `48.36% → 39.83%`、`tg016` `64.25% → 58.92%`）证实**技能若丢失适用边界与作用域条件，会直接引发高置信度负迁移**。

**与主题的关系**: 将职业经济价值核算、多模态办公交付物盲评与人工审核返工账本引入能力评测的标杆工作（ICLR 2026 Poster），并与后续全自动可进化的 `GDPevo` 形成「静态能力基线 vs 规则杂交自进化」的直接演化对照。

## 对我们的用处

- 「计入人工审校（109 分钟 / $86）与返工后，`gpt-4o` 从朴素 5172× 降本逆转为 0.90× 净增本」的经济核算模型，为量化“低可靠度长程交付物”在真实工作流中的净收益提供了硬公式。
- A.3「先转 PNG 逐页自查使视觉校验率从 `15% → 97%` 换取 `+5 pp` 胜率」、A.2.7「提示砍半至 `42%` 引发定位退化」以及 `GDPevo` 对「缺失作用域条件引发技能负迁移」的定量实证，直接支撑交付前检查规范与经验边界门禁设计。

## BibTeX

```bibtex
@inproceedings{patwardhan2026gdpval,
  title     = {GDPval: Evaluating AI Model Performance on Real-World Economically Valuable Tasks},
  author    = {Patwardhan, Tejal and Dias, Rachel and Proehl, Elizabeth and Kim, Grace and Wang, Michele and Watkins, Olivia and Fishman, Sim{\'o}n Posada and Aljubeh, Marwan and Thacker, Phoebe and Fauconnet, Laurance and Kim, Natalie S. and Chao, Patrick and Miserendino, Samuel and Chabot, Gildas and Li, David and Sharman, Michael and Barr, Alexandra and Glaese, Amelia and Tworek, Jerry},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=hcuEdq6eKD}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
