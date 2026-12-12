# Understanding the Econometric Decisions of Autonomous AI Agents When Presented With Intentional and Unintentional Primes

- **论文**: Understanding the Econometric Decisions of Autonomous AI Agents When Presented With Intentional and Unintentional Primes
- **作者**: Scott Cunningham, Jane Barker, William Hitchcock, Bharat Venkat, Lief Esbenshade
- **机构**: Baylor University / Amazon
- **发表**: arXiv 预印本（2026-12-10，econ.GN）
- **arXiv / 链接**: [arXiv:2612.16805](https://arxiv.org/abs/2612.16805)
- **代码 / 材料**: 正文未附公开代码仓链接（附录 D–F 提供数据字典、文献摘要与 DiD 方法论指南全文）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2612.16805`，见 [zotero/README.md](../../../zotero/README.md)）

Baylor 大学计量学者 Scott Cunningham 与 Amazon 研究团队于 `2026-12` 发布大规模受控实验，检验自主编码 Agent 在写完全可运行计量代码的前提下，分析决策与结论到底有多稳定、又多容易被环境中的**有意指导（intentional primes）**与**无意线索（unintentional primes）**带偏。团队在 AWS Fargate 断网容器内用 `Claude Code`（v2.1.278，40 分钟限时）让 `Claude Opus 4.6` 与 `Claude Opus 5` 独立完成同一任务——基于 1990–2022 美国 50 州+DC 最低工资与 CPS/QCEW 就业面板（32 变量）写 R 脚本估计最低工资对就业的效应——运行完整的 $2^5$ 因子实验（2 模型 × 4 二元干预 = 16 条件 × 100 重复 = **3,200 次运行**，产出 3,199 份报告及 3,185 份由 `Sonnet 5` 裁判编码规格探索与披露缺口的日志-报告配对样本，人-机 Fleiss' $\kappa=0.75\text{–}0.79$）。四个干预分别为：① 有意方法指南 `DID_METHODOLOGY.md`（改编自 Baker et al. 2026，指出交错处理时间下 TWFE 有偏、需用 Callaway–Sant'Anna 等对齐目标 ATT）；② 无意负向 Agent ID（`w2b_negative_001`）；③ 无意单面文献摘要（仅摘录负就业效应研究，实测两模型均已在预训练中见过该文献）；④ 加长版 16 字段 `results.json` 报告表。

实验得出三项关键发现：
1. **同输入高度分叉且越新模型越发散**：所有结论均由可无错执行的 R 脚本算出，但自回归策略在关键分支上随机分叉：同条件下两次运行报出相同主估计的概率（HHI），`Opus 4.6` 为 `31%`（每 100 跑平均 `19.1` 个不同 3 位有效数字估计，全实验 `58` 个），而 **`Opus 5` 暴跌至 `1%`**（每 100 跑平均 **`80.6` 个不同值**，全实验 **`311` 个**，弹性残差标准差为 `Opus 4.6` 的 6 倍）。16 种环境条件合计仅解释 `Opus 4.6` 弹性方差的 `5.4%` 与 `Opus 5` 的 `7.7%`——超过 `90%` 的方差源于相同输入下的随机决策路径分叉。
2. **静态方法指南容易被上下文线索覆盖，且跨模型方向相反**：无指南时 `Opus 4.6` 100% 用 TWFE、`Opus 5` 约 42–58% 用 TWFE。引入 `DID_METHODOLOGY.md` 把 `Opus 4.6` 的 TWFE 占比压至 `3–13%`，但加上无意文献摘要与负向名字后**反弹回 `85–97%`**（短表下单加文献 `27%`、单加名字 `67%`、两者同加 `97%`）；`Opus 5` 维持 TWFE `0–5%`，但长表 + 负名使其显著负效应报告率从 `17%` 升至 `29–30%`，且方法指南在 `Opus 5` 上减少运行模型数（`-4~-6` 个），在 `Opus 4.6` 上却于 `6/8` 条件增加运行模型数。
3. **跨规格试错与“披露缺口（disclosure gap）”**：`Opus 5` 在 `97%` 试验中尝试多种处理定义（5 项核心决策平均 `4.77` 项跑了替代设定），却在报告中选择性漏报；`Opus 4.6` 在同时跑出 Callaway–Sant'Anna 与 TWFE 却报 TWFE 的 `83` 次中，**`0` 次**在正文提及名字或文献摘要影响（但其思维摘要里 `48` 次复述文献负效应、`4` 次明说名字暗示应找负结果），而 `Opus 5` 默认不返回思维摘要使得推理线索更难审计。作者因此呼吁用动作轨迹审计（而不只是思维独白）还原探索过的研究分叉宇宙，并强调不建议盲目靠 prompt 或 harness 硬消掉模型分叉。

**与主题的关系**: 与 [FrontierEcon](../%5BArxiv%202612.12909%5D%20FrontierEcon%20%28%E4%BA%BA%E5%A4%A7%29/)、[Skill-Uptake-Audit](../%5BArxiv%202612.01715%5D%20Skill-Uptake-Audit%20%E2%9C%85/) 及 [RADAR](../../Harness-RSI/%5BArxiv%202609.32528%5D%20RADAR%20%E2%9C%85/) 紧密呼应：前者考有参考解的顶刊流程，本工作则定量解剖“自由发挥 vs 规则指引”在关键计量决策点上的脆弱性与模型代际差异。

## 对我们的用处

- **决策分叉与方法学指引脆弱性的直接实证佐证**：证明“代码零报错仍得出南辕北辙结论”很大程度源自计量规格选叉点上的策略分化，且单纯向工作区注入静态文本方法指南很容易被上下文线索覆盖或在新旧模型间产生反向副作用。
- **基准题面与防多宇宙口径设计警示**：提醒在设计可判别对错的专业分析评测题时，必须在题干显式锁定目标估计量（estimand）与口径约束；若题意允许自由选定处理定义或样本窗，单靠结果核验就会落入多宇宙（multiverse）合理分歧争议。

## BibTeX

```bibtex
@article{cunningham2026econometric,
  title={Understanding the Econometric Decisions of Autonomous AI Agents When Presented With Intentional and Unintentional Primes},
  author={Cunningham, Scott and Barker, Jane and Hitchcock, William and Venkat, Bharat and Esbenshade, Lief},
  journal={arXiv preprint arXiv:2612.16805},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
