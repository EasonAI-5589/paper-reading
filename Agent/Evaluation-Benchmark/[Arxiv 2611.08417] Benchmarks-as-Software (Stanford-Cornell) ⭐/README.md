# Benchmarks as Software: Terminal-Bench and the Case for Continuous Benchmarks

- **论文**: Benchmarks as Software: Terminal-Bench and the Case for Continuous Benchmarks
- **家族定位**: **【官方正代修订 · TB 2.1】**（基于 [TB 2.0](../%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/) 审计修补 28/89 题；后续演进至 [TB 3.0](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/) → [TB 4.0 / 4.1](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/)；官方衍生见 [TB Challenges](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-Challenges%20%28Stanford-Laude%29%20%E2%AD%90/) · [TB-Science 0.1](../../Domain-Agent/Bio-Science/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Science-0.1%20%28Stanford-Laude%29%20%E2%AD%90/) · [Harbor-Index](../%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)）
- **作者**: E. Kelly Buchanan, Crystal Zhou, Scott W. Linderman, Christopher Ré（Stanford University、Cornell University）
- **发表**: arXiv 预印本（2026-11-05，24 页 7 图 7 表，cs.AI）
- **arXiv / DOI**: [arXiv:2611.08417](https://arxiv.org/abs/2611.08417)
- **代码 / 数据**: [harbor-framework/terminal-bench-2-1](https://github.com/harbor-framework/terminal-bench-2-1) · [修复 PR #53](https://github.com/harbor-framework/terminal-bench-2/pull/53) · [项目主页](https://ekbuchanan.com/terminal-bench-2-1-paper/) · [自动化审题规范](https://github.com/harbor-framework/terminal-bench/blob/main/docs/TASK_REVIEW_AUTOMATION.md)
- **Zotero**: 待补录（Zotero 启动后 `zot.py add-arxiv 2611.08417`；见 [zotero/README.md](../../../zotero/README.md)）

针对执行式 Agent 基准在发布后随外部依赖失效、环境变化与模型找出未预期合理路径而不断累积「**基准维护债务（Benchmark Maintenance Debt）**」的问题，作者提出「把基准当作软件来持续维护」的连续验证工作流（证据收集 Agent → 基于 ABC 量表的审计 Agent → 挑战证据并跑 `/oracle` 的验证 Agent，并以仅提 PR diff 供人工把关的 GitHub Actions 落地），在经过发布前人工与红队审查的 **Terminal-Bench 2.0（89 题）** 上完成审计并发布 **Terminal-Bench 2.1**：① **约三分之一任务存在缺陷**：共修补 **28 / 89 题（~31.5%）**（整合 `Terminal-Bench 2.0 Verified` 的 11 题、社区 issue/PR 的 5 题及本工作流新发现的 14 题，含重叠；其中 19 道难题、7 道中等题、2 道简单题），缺陷分布为 **指令—验证不匹配 57%（16 题）**、**任务漂移（外部包/API/网页失效）43%（12 题）** 与 **环境/资源预算问题 29%（8 题）**（审计统一将绑定预算设为 Oracle+验证器实测需求的 $\ge 1.5\times$ 可行性下限，且倾向放宽过窄测试而非向指令泄题）；全 89 题上 `Claude Code (Opus 4.6)` 与 `Codex (GPT-5.4)` 审计员主类别一致率达 $\kappa = 0.80$，低成本模型二元初筛 $\kappa = 0.55\text{–}0.77$ 但任务漂移识别偏低（$\kappa = 0.21\text{–}0.41$，须由确定性 `/oracle` 兜底），工作流相对 TB2.1 终版的回顾式精确率/召回率为 `57.1% / 71.4%`；② **修复显著改变绝对分与局部排名**：在 **19 个 Agent**（覆盖 `Claude Opus 4.6`、`Claude Sonnet 4.6`、`GPT 5.3 Codex`、`GPT 5.4`、`GPT 5.4 mini`、`GPT 5.5`、`Gemini Flash 3`、`Gemini Pro 3.1`、`Gemma 4 31B`、`GLM 5.1`、`Kimi K2.6`、`Qwen 3.5 9B/27B` 与 `terminus-2`/`claude-code`/`codex`/`gemini-cli` 四套 Harness）上对比 TB2.0 与 TB2.1，整体秩相关极高（**Spearman $\rho = 0.958$**, `95% CI [0.881, 0.979]`），但单模型绝对正确率变动超过 **10 pp（最高 12 pp）**、榜单排名移动**最多 3 位**（如 `Claude Code + Claude Opus 4.6` 高出拟合线 `>7 pp` 并上升 3 名）；`5` 道指令—验证不匹配任务的平均通过率从 `≤15%` 跃升至 `>50%`（占修改子集总绝对变化量的 `62.7%`，如 `polyglot-c-py` `5.0% → 80.0%`、`sam-cell-seg` `0.0% → 53.3%`），而 `overfull-hbox` 等修复收紧假阳性后得分下降（`53.3% → 36.7%`）；③ **固定时间预算制造伪 Harness 差距**：TB2.1 默认预算下失败试验中 **超过 50%（总体 57%，`claude-code` 高达 68%、`terminus-2` 67%）源自超时**；将墙钟时间上限延展至 **32×** 后，TB2.1 上 `Codex` 与 `Terminus-2` 在 `GPT 5.4` 上 **~20 pp** 的差距（`74.2%` vs `53.9%`）几乎消失（`74.9%` vs `75.3%`），在 `GPT 5.4 mini` 上从 **~30 pp**（`67.0%` vs `37.1%`）缩至 **~5 pp**（`68.2%` vs `62.9%`）；④ **跨基准泛化**：在从 29 个来源基准抽取的 `Harbor-Index v0.1` 随机 **34 题** 样本上，工作流标记 14 题经人工核实 **12 题确有缺陷（86% 精确率）**，但也暴露共享评分器脚本漏洞仍需专门静态与重复检查。

**与主题的关系**: 确立「静态发布后基准仍会因环境漂移与设计假设腐化」的基准工程观，并用实证拆穿“固定超时下慢 Harness 的速度劣势常被误读为能力劣势”。

## 对我们的用处

- **基准维护与版本控制规范**：评测集应像软件一样带版本号、任务摘要哈希与公开变更记录，并配置持续运行的「`/oracle` 确定性漂移巡检 + propose-only 缺陷审计 Agent + 人工把关」闭环，修复歧义时优先完善测试接受全部合规解而非往指令写提示泄漏。
- **区分能力与算力/时间预算（Sec 6.2 & Fig 6）**：报告 Harness 对比或单模型分数时，不能只锁死 `1×` 墙钟上限报标量榜——大量“弱脚手架/小模型失败”实为 `AgentTimeoutError`，做跨框架效率前沿扫参（如时间与输出 token 曲线）才能分清是“速度不够”还是“真解不出”。

## BibTeX

```bibtex
@article{buchanan2026benchmarks,
  title={Benchmarks as Software: Terminal-Bench and the Case for Continuous Benchmarks},
  author={Buchanan, E. Kelly and Zhou, Crystal and Linderman, Scott W. and R{\'e}, Christopher},
  journal={arXiv preprint arXiv:2611.08417},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
