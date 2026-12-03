# SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks

- **论文**: SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks
- **作者**: Xiangyi Li\*, Yimin Liu\*, Wenbo Chen\*, Bingran You\* 等 78 位作者（核心贡献含 Zonglin Di‡, Yifeng He‡, Shenghan Zheng‡, Kyoung Whan Choe‡, Jiankai Sun‡ 等，末位作者 Dawn Song；覆盖 BenchFlow、OSU、Amazon、UC Berkeley、Stanford、CMU 等 36 家机构）
- **发表**: NeurIPS 2026 Evaluations and Datasets Track Poster（[OpenReview Utmr8dZbrt](https://openreview.net/forum?id=Utmr8dZbrt)）
- **arXiv / DOI**: [arXiv:2602.12670](https://arxiv.org/abs/2602.12670)（v4 2026-06-14）
- **平台 / 框架**: [AgentBeats Benchmark](https://agentbeats.dev/Yiminnn/skillsbench-agentbeats) · [BenchFlow Harness](https://github.com/benchflow-ai/benchflow)
- **Zotero**: 待补录（见 [zotero/README.md](../../../zotero/README.md)）

针对「Agent Skills 在真实生产流程中究竟带来多大增益、何时有效何时反伤」缺乏标准化配对评测的问题，团队基于 2,014,000 个去重社区 Skills 快照并从 142 位贡献者提交的 400 份候选任务中，经 4 道自动化门控（结构校验、Oracle 100% 通过、GPTZero + 人工复核确保 100% 人类编写指令、Claude Code Agent SDK CI 防泄漏审计）与至少 30 分钟维护者人工评审（低信号无区分度任务被拒），筛选沉淀 **87 道容器化任务**（基于可扩展 `task.md` 标准：YAML 元数据 + 人类指令 + Docker 环境 + `oracle/` + 确定性 `pytest` `verifier/`，全程不使用 LLM-as-a-judge）。任务覆盖 **8 大领域**（Software Engineering 16、Industrial & Physical Systems 14、Natural Science 14、Office & White Collar 14、Finance & Economics 9、Mathematics & OR 8、Cybersecurity 7、Media & Content Production 5）与三档专家无 AI 耗时难度（Core `<60 min` 6 题 `6.9%`、Extended `1–4 h` 53 题 `60.9%`、Extreme `>4 h` 28 题 `32.2%`），且任务指令绝不点名 Skill，要求 Agent 经由 Harness 原生渐进披露机制自主发现。在 `BenchFlow` 统一执行、温度 0、每组 `87 × 3 = 261` 固定三试次框架下，对 **18 组模型–Harness 配置**（4 套终端 Harness：`OpenHands`、`Codex CLI`、`Claude Code`、`Gemini CLI`）开展 `No Skills` vs `Curated Skills` 配对评测（共 **9,396 条**精选公开轨迹，运行时错误仅 `78/9,396 = 0.8%`）：① **平均显著提分但高度异质（Table 2 / 10）**：平均任务宏通过率从 **33.9% → 50.5%**（**+16.6 pp**，归一化增益 $g = \mathbf{25.5\%}$），全部 18 组配置均呈正增益（范围 **+4.1 pp 至 +25.7 pp**）；最高绝对通过率为 `OpenHands + GPT-5.5` **67.3%**（`51.5% → 67.3%`, `+15.8 pp`, `$1.67`/trial）与 `Codex + GPT-5.5` **66.5%**（`46.8% → 66.5%`, `+19.7 pp`），其次 `Claude Code + Opus 4.7` **61.2%**（`43.0% → 61.2%`, `+18.2 pp`）与 `Gemini CLI + Gemini 3.1 Pro` **60.8%**（`36.0% → 60.8%`, `+24.8 pp`, 最高 $g = \mathbf{38.7\%}$）；绝对增量榜首为 `OpenHands + GLM 5.1`（`32.7% → 58.4%`, **+25.7 pp**, $g = 38.1\%$），而高基线 `OpenHands + Gemini 3.5 Flash` 仅增 `+7.1 pp`（`41.1% → 48.2%`）、`Gemini 3.1 Flash Lite` 仅 `+4.1 pp`（`16.0% → 20.1%`）；小模型配 Skill 可匹敌无 Skill 的大模型（`MiniMax M2.7` 配 Skill `34.9%` 超过无 Skill 的 `GLM 5.1` `32.7%` 与 `MiniMax M3` `29.7%`）。② **Harness 强介导且“读完不会做”是主瓶颈（Table 11 / 14）**：同模型跨 Harness 差异显著（`Gemini 3.1 Pro`: `Gemini CLI 60.8%` vs `OpenHands 52.8%`，任务 Skill 调用率 `90.4%` vs `54.0%`；`Opus 4.7`: `Claude Code 61.2%` vs `OpenHands 53.1%`）；`Codex + GPT-5.5` 调用率达 **99.2%**（259/261），但高调用率并不保证解决，`With Skills` 失败轨迹（`49.5%`）中 **87.8%** 死于 `Verification` 未过（`No Skills` `66.1%` 失败中占 `90.3%`）。③ **自生成 Skill 全面劣于不用 Skill（Table 6 & App. D.6.1）**：在 3 组专属 Harness 上先用 `skill-creator` 自写 Skill 再由干净 Solver 求解，结果全部低于 `No Skills`——`Claude Code + Opus 4.7` `43.0% → 34.9%`（**-8.1 pp**）、`Codex + GPT-5.5` `46.8% → 35.5%`（**-11.3 pp**）、`Gemini CLI + Gemini 3.1 Pro` `36.0% → 24.5%`（**-11.5 pp**），审计归因于生成的包常未被 Solver 发现（10/12 审计轨迹零出现 `"skill"`）、写包耗尽上下文或进度、写错单位/逻辑后锁死误导 Solver，以及极个别提分实为沙盒文件泄漏。④ **领域与文档形态规律（Tables 3, 8, 9 & App. F.3–F.4）**：`Natural Science`（`+28.8 pp`）、`Media & Content Production`（`+24.1 pp`）与 `Cybersecurity`（`+18.9 pp`）收益最高，`Software Engineering`（`+11.6 pp`）与 `Mathematics & OR`（`+9.7 pp`）最低；每题配 `1` 个（`+18.0 pp`）或 `2–3` 个 Skill（`+19.0 pp`）远胜 `≥4` 个（`+10.1 pp`）；`Compact`（`+19.0 pp`）与 `Standard`（`+21.5 pp`）篇幅远胜 `Detailed`（`+14.5 pp`）与 `Comprehensive` 详尽长文（`+0.7 pp`）；**13/87 题出现负增益**（最高 `-7.4 pp` 如 `exam-block-sequencing`、`suricata-custom-exfil`），轨迹审计发现根源在于过重流程挤占轻量可行路径、通用模板压制模型原生更优策略，或指向难以调试的脆弱求解器。

**与主题的关系**: 首次将 Agent Skills 作为一等评测对象的容器化配对基准代表作，确立了「同容器配对对照、模型×Harness 拆解、自生成 Skill 失败归因与紧凑型流程文档设计」的实证标准。

## 对我们的用处

- 提供了评测指导文档/技能净增益的黄金实验协议：同 Docker 容器配对 `No Skills` vs `Curated Skills`、指令不泄题的自主发现机制，以及 100% 确定性 `pytest` 验卷，可直接排除 LLM 裁判随机性与环境混杂偏差。
- 直接给出了 Skill 编排与撰写的量化经验界：`2–3` 个聚焦型 Skill（`+19.0 pp`）与 `Compact/Standard` 篇幅（`+19.0/+21.5 pp`）显著击败 `≥4` 个叠加（`+10.1 pp`）与大部头说明（`+0.7 pp`），且 `SKILL.md` 必须声明适用边界与轻量 fallback，否则会在 `13/87` 任务上引发负迁移。
- **双面失效机制警示**：一方面“让 Agent 现场自写 Skill”在三套专属 Harness 上全线负收益（`-8.1` 到 `-11.5 pp`），另一方面即便任务 Skill 调用率达 `46.4%–99.2%`，仍有大量轨迹在读完 Skill 后倒在最终验证，说明技能文档质量、错误锁死与读后执行落实同样需要闭环校验。

## BibTeX

```bibtex
@inproceedings{li2026skillsbench,
  title     = {SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks},
  author    = {Li, Xiangyi and Liu, Yimin and Chen, Wenbo and You, Bingran and Di, Zonglin and He, Yifeng and Zheng, Shenghan and Choe, Kyoung Whan and Sun, Jiankai and Wang, Shuyi and others and Song, Dawn},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS) Evaluations and Datasets Track},
  year      = {2026},
  note      = {arXiv:2602.12670v4; OpenReview: Utmr8dZbrt},
  url       = {https://openreview.net/forum?id=Utmr8dZbrt}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
