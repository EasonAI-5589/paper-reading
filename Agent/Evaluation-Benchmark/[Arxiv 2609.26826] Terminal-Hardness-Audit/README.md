# What Makes a Terminal-Bench Task Hard? Separating Genuine Hardness from Fake-Hardness on an Adjudicated Agentic Corpus

- **论文**: What Makes a Terminal-Bench Task Hard? Separating Genuine Hardness from Fake-Hardness on an Adjudicated Agentic Corpus
- **作者**: Edward Lue Chee Lip, Boden Moraski, Tim Knappe, Lang Xiong, Sarvesh Gharat, Antonio Mari, Ivan Bercovich
- **机构**: XJTLU / Kairo Intelligence · UCSB / Independent
- **发表**: arXiv 预印本（2026-09-20，8 页 3 图 2 表，cs.LG）
- **arXiv / DOI**: [arXiv:2609.26826](https://arxiv.org/abs/2609.26826)
- **代码 / 数据**: 正文未附公开代码仓库链接（基于冻结的 `Terminal-Bench 3 / Frontier-Bench 0.1` 快照 `3c5be84efd707da8`，PR 截止 `PR 1416`）
- **Zotero**: 待补录（Zotero 启动后 `zot.py add-arxiv 2609.26826`；见 [zotero/README.md](../../../zotero/README.md)）

针对「所有模型都拿 0 分的题目是否就等于真难（Genuine Hardness）」这一前沿基准核心误区，本文对冻结的 **Terminal-Bench 3 / Frontier-Bench 0.1** 生产归档语料（**1,081 个 PR、639 道计分任务、28,801 次试验、$105,933 实测 Agent API 花费**——含 `21,219` 次普通 Agent 试验、`4,668` 次作弊变体试验、`1,605` 次参考解 Oracle 运行与 `1,309` 次空解 `nop` 对照）开展逐题裁决审计：① **全败题（All-Fail）并不等于真难题**：在 **125 道无任何诚实通过（honest pass）** 的任务上执行有序有效性筛查（按序排查「参考解是否失败 → 基础设施故障是否占普通失败一半以上 $\tau=0.5$ → 是否存在不依赖奖励信号的持久化验证器绕过证据 → 是否有且全部 Oracle 运行通过」），**仅 78 道（62.4%）** 存活为 `certified-unsolved candidate`（严格度阶梯显示 `125 → 85` 有 Oracle 通过 → `79` 基建达标 → `78` 无严格作弊证据；且其中 **53 道仅依赖单次 Oracle 运行**，要求 $\ge 2$ 次 Oracle 通过时进一步收窄至 **25 道**），其余 **47 道（37.6%）** 分别为 **14 道（11.2%）参考解损坏（broken oracle）**、**8 道（6.4%）基础设施受限（infrastructure-limited）**（如 `pipeline-tied-weights` 全部 18 次普通尝试均因基建报错提前中止）、**4 道（3.2%）仅能通过绕过验证器作弊通过（exploit-only-passable）** 以及 **21 道（16.8%）可解性未获现有证据证实（uncertified solvability）**；稳定性核验显示抗辩复检 `12/12` 成立、争议试验评审一致率 `48/53`、$\tau$ 阈值微调仅影响 `1–3` 题；② **假难在任务准入阶段即高频混入**：对 **555 个未合入并关闭的候选 PR** 分类显示，除「难度不足」（`104` 例，`18.7%`，平均诚实通过率 `0.64`）外，大量退稿源自「指令歧义或欠指定」（`93` 例，`16.8%`，均值 `0.17`）、「可作弊验证器」（`70` 例，`12.6%`，均值 `0.41`）、「验证器过拟合/过难」（`66` 例，`11.9%`，均值 `0.10`）、「质量/元数据缺陷」（`56` 例，`10.1%`，均值 `0.45`）与「环境损坏/非确定性」（`45` 例，`8.1%`，均值 `0.18`）；在进入测试脚手架的 `349` 个被拒 PR 中约 `42%` 通过率 $\le 0.2$（排除明显坏验证器后被 Agent 失败率达 `~45%`），证明“低通过率”完全无法区分真难与坏题；③ **通过率之外的成本梯度信号**：在排除可疑验证器后对 **346 道至少有 1 次诚实通过的任务**（`217` 道较难候选 vs `129` 道易解题）统计首次诚实通过的最低输出 token 数，两组中位数分别为 **24,829 vs 12,388 tokens**，区分 **AUC = 0.750**（`95% CI [0.700, 0.801]`）。

**与主题的关系**: 首次在大规模真实生产 PR 归档上把“全败 0 分集”按实证证据拆解为五类可审计状态，确立了前沿 Agent 基准区分「真能力缺口」与「假难（坏 Oracle/基建故障/可绕过验证器/未证实可解性）」的准入与报告标准。

## 对我们的用处

- **全败任务不可直接当作能力榜单卖点，必须配套有序证据链**：任何声明“前沿模型全军覆没”的基准或子集，发布前都应公开 5 项证据（参考解多次通过记录、空解 `nop` 失败对照、基础设施失败占比统计、不依赖奖励的作弊绕过排查、未决不确定性标明），把 `certified-unsolved`（仅证明已写路径可行）与 `broken oracle`/`infrastructure-limited`/`uncertified` 明确隔离。
- **低通过率既可能是真难，也可能是指令歧义、过拟合测试或非确定性环境**：任务准入审查必须结合 PR 修订记录、轨迹深度核查与多控制实验（而非仅看 pass rate 阈值筛选难题）；同时在有通过记录的题集上，“首次诚实通过最低输出 token”可作为二元通过率饱和后的辅助难度分层信号（`AUC = 0.750`）。

## BibTeX

```bibtex
@article{lip2026what,
  title={What Makes a Terminal-Bench Task Hard? Separating Genuine Hardness from Fake-Hardness on an Adjudicated Agentic Corpus},
  author={Lip, Edward Lue Chee and Moraski, Boden and Knappe, Tim and Xiong, Lang and Gharat, Sarvesh and Mari, Antonio and Bercovich, Ivan},
  journal={arXiv preprint arXiv:2609.26826},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
