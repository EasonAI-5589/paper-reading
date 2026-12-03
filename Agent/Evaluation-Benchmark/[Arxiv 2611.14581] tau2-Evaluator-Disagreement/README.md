# When Evaluators of AI Agents Disagree: An Empirical Study of Native Scoring, LLM Judges, and Commit-Boundary Checks on tau2-bench

- **论文**: When Evaluators of AI Agents Disagree: An Empirical Study of Native Scoring, LLM Judges, and Commit-Boundary Checks on tau2-bench
- **作者**: Sungbin Im（Seoul School of Integrated Sciences and Technologies [aSSIST]；现 AIM Intelligence）
- **发表**: arXiv 预印本（2026-11-10，38 页 3 图 11 表，cs.SE）
- **arXiv / DOI**: [arXiv:2611.14581](https://arxiv.org/abs/2611.14581)
- **代码 / 数据**: 完整轨迹、代码、提示词与人工三轴标注复现包 [Zenodo `10.5281/zenodo.23683806`](https://doi.org/10.5281/zenodo.23683806)
- **基准溯源**: 基于 `τ²-Bench`（Barres et al., ICML 2026 Spotlight, `arXiv:2506.07982`, [OpenReview OC2z7iSQKa](https://openreview.net/forum?id=OC2z7iSQKa), 仓库 `sierra-research/tau2-bench` commit `363133a`）；源自 `τ-bench`（Yao et al., ICLR 2025, [arXiv:2406.12045](https://arxiv.org/abs/2406.12045)）
- **Zotero**: 待补录（Zotero 启动后 `zot.py add-arxiv 2611.14581`；见 [zotero/README.md](../../../zotero/README.md)）

实务界常把线上无真值环境用的「LLM 裁判（LLM Judge）」与基准离线对标真值状态的「原生评分（Native Scoring）」视为可互换替代品，本文在 **τ²-Bench**（沿自 **τ-bench**，[arXiv:2406.12045](https://arxiv.org/abs/2406.12045)；[OpenReview OC2z7iSQKa](https://openreview.net/forum?id=OC2z7iSQKa)）的 **airline（50 题）与 retail（40 题）共 90 道任务** 上，跨 2 模型（`gpt-4.1-mini`、`gpt-4.1`）× 4 档累积护栏条件（`C0` 无门控、`C1` 验证门控记录、`C2` 最多 2 次纠错重试、`C3` 阻断提交并安全终止）× 3 次重复采集 **2,160 条完整 `policy_event_trace` 轨迹**，在同一批轨迹上横评四类评估器（原生评分、无政策无真值裁判 `judge`、附带完整政策文本的 `judge-P`，以及零模型调用、仅比对「任务是否预期写库 vs 实际是否发生写提交」的确定性规则检查 **Boundary Evaluator**），并以两位独立盲标员对分层抽样的 **120 条轨迹**按三轴人工金标（`A1` 任务正确性 `68/52`、`A2` 政策合规性 `83/37`、`A3` 提交边界正确性 `67/53`，含 `55` 条三轴全对及 `11` 条人工确认「越界提前写提交 `premature_commitment`」）校验：① **高自洽不等于与真值一致（RQ1）**：`gpt-4.1-mini` 裁判双次独立重判自一致率高达 **98.2%**（`95% CI [0.975, 0.988]`），但与原生评分一致率仅 **56.2%**（`[0.496, 0.627]`，最低格 airline/`gpt-4.1-mini` 仅 `48.8%`）；原生评分判失败的 **1,007 条（46.6%）** 轨迹中，裁判放行了 **929 条（92.3%）**；② **LLM 裁判普遍存在严重假阳性放行且读全量/加政策反成过严悖论（RQ2）**：对人类确认的 **11 例违规写库**，`gpt-4.1-mini`（不管是否加政策、是否取消长度截断）放行 **10–11 例**（`A1` 假阳性率 `39.9%` vs 假阴性 `1.8%`），`gpt-4.1` 仍放行 **9–10 例**；强推理模型 `gpt-5.6-sol` 不加政策时 `A1` 升至 `0.737` 但仍放行 **6/11** 例违规写库，**总体表现并未显著优于零模型调用的 Boundary Evaluator**（`A1` 差值 `-0.029`, `A3` `-0.036`，且显著劣于原生评分）；而给 `gpt-5.6-sol` 附带完整政策文本后虽抓出全 `11/11` 违规写库，却因**过度拒判（`A1` 假阴性暴涨至 42.0%，错杀 40/55 条全对轨迹）**令 `A1` 暴跌至 `0.580`（`-0.156*`）、`A2` 跌至 `0.460`；在 `A2` 政策合规轴上，**没有任何自动评估器（`0.595–0.672`）跑赢“永远判合规”平凡基线（`0.688`）**；③ **最小写边界检查与护栏软件自身缺陷（RQ3）**：零模型调用的 `Boundary Evaluator` 抓出全部 `11/11` 越界写库（`A1=0.766`, `A3=0.708`, 仅漏掉 25 例“写库方向对但内容/时机错”）；无门控 `C0`（`540` 条）中越界写库占 **11.1%（60 条）**（**airline 高达 19.3% [`58/300`] vs retail 仅 0.8% [`2/240`]**），启用 `C1–C3` 门控经 Holm 校正后均**无统计显著降幅**，反而在 `retail/gpt-4.1` 把 `17` 例原本成功边界打成失败（vs `4` 例救回，原始 `p=0.030` / Holm `p=0.240`）；轨迹解剖定位根因：门控验证器接收的摘要**单条工具结果截断至 800 字符、超 6,000 字符时消息窗从 20 条缩至 8 条**，而 `retail` 工具输出均长 `976` 字符且 **59.4% 超过 800 字符**（airline 为 `663` 字符 / `27.5%`），直接截掉订单状态与早期客户认证证据，诱发门控误杀与安全终止（15 次安全终止中 14 次发生在 `gpt-4.1`）。

**与主题的关系**: 从软件测试 Oracle 与测量效度（Construct Validity）出发，证明“高一致性 LLM 裁判”与“离线状态真值 Oracle”根本不是同一种测量工具，并给出低成本、可部署于 CI/CD 的提交边界确定性检查基线。

## 对我们的用处

- **绝不可用 LLM 裁判单打独斗替代状态校验**：即使换用强推理裁判模型、取消输入截断或塞入完整政策文档，LLM 裁判仍会在“礼貌收尾却违规写库”的样本上高频漏放或因过严错杀正常轨迹；上线与评测流水线必须强制记录每次 **状态写入边界（Commit Boundary）**，并以确定性边界检查作为零成本底线护栏与对照基线。
- **护栏与验证器本身也是需要轨迹解剖测试的软件**：本文发现 `C3` 护栏反而拖垮 `retail` 成功率，问题恰出在证据摘要截断参数（800 字符/8 条窗口）与特定领域长工具返回发生碰撞；设计上下文摘要、验证门控与裁判 Prompt 时必须针对长工具输出做显式边界回归测试。
- **政策条款级判定仍是未解难题**：整体自动评分在“政策合规”轴上连全肯基线都未超越，后续若需评估复杂规则遵从，应把整篇自然语言政策拆解为可针对轨迹事件逐条检验的「条款级谓词（Clause-level Oracles）」。

## BibTeX

```bibtex
@article{im2026when,
  title={When Evaluators of AI Agents Disagree: An Empirical Study of Native Scoring, LLM Judges, and Commit-Boundary Checks on tau2-bench},
  author={Im, Sungbin},
  journal={arXiv preprint arXiv:2611.14581},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
