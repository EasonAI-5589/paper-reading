# NovaHarness: Recursive Self-Improvement of Financial Agent Harnesses

- **论文**: NovaHarness: Recursive Self-Improvement of Financial Agent Harnesses
- **作者**: Ziyang He, Yong Hu（NashNova Research）
- **机构**: NashNova Research
- **发表**: arXiv 预印本（2026-12-04）
- **arXiv / 链接**: [arXiv:2612.07186](https://arxiv.org/abs/2612.07186) · [GitHub (NashnovaResearch/NovaHarness)](https://github.com/NashnovaResearch/NovaHarness)

针对金融 Agent 缺乏代码场景那样二元可验证反馈、且执行方差极大（同一任务多次运行分数标准差平均达 **10 分**、同分轨迹 Token 消耗差最高 **9.24×**）导致常规 Harness RSI 难归因、评测成本高的问题，**NovaHarness** 从极简 Pi 底座出发端到端自进化全栈金融 Harness（涵盖 tool、sandbox、skill、prompt、middleware、subagent 与 workflow）。框架包含两个核心机制：① **对比诊断（Contrastive Diagnosis）**：将高波动转化为进化信号，沿 **7 环金融证据链**（实体、期间/版本、口径定义、来源检索、推导、引用、判断覆盖）对比同任务高分与低分轨迹定位故障点；② **随机开关池（Randomized On/Off Pool）**：将 $K$ 个候选改动在任务均衡下随机开关混测，理想情况下把评测运行从 $O(K)$ 压向 $O(1)$，判定 8 个变更比逐一测试节省 **62.2%** 时间，再经两级准入与回归回滚合入下一代 $H_{t+1}$。

在 [FrontierFinance](../../Domain-Agent/Finance/%5BArxiv%202608.11683%20TR%5D%20FrontierFinance/)、[FinFIRST](../../Domain-Agent/Finance/%5BArxiv%202609.25192%5D%20FinFIRST%20%28%E8%9A%82%E8%9A%81InclusionAI%29/) 与 [Hedge-Bench](../../Domain-Agent/Finance/%5BArxiv%202606.03918%5D%20Hedge-Bench%20%28Trata%29/) 三个基准上独立演化后，NovaHarness 相对通用 [Self-Harness](../%5BArxiv%202606.09498%5D%20Self-Harness%20%28%E4%B8%8A%E6%B5%B7AI%20Lab%29/) 平均领先 **+13.4%** 且成本更低，并在三张基准上全部超越手工设计的 Finance Agent v2（Table 2 `Mean@3`：`GLM-5.3-Flash` 为 `55.69 / 46.38 / 53.48`，均价 `$0.038–0.050`；`DeepSeek-V4.1-Flash` 为 `56.46 / 55.07 / 56.77`，均价 `$0.110–0.245`）。演化产物自发沉淀了统一 ticker 映射、As-of 截止日期抓取、财务重述追溯、PDF/OCR 图表读数、一键公司快照及无工具草稿复核等金融领域原语。

**与主题的关系**: 面向高方差、非二元可验证垂直领域的冻结权重 Harness RSI 代表作，将 `Self-Harness` / `ASSAY` 一系的局部演化推进到金融证据链归因与批量开关混测。

## 对我们的用处

- **高方差任务 RSI 混测范式**：随机开关池（factorial on/off regression）可大幅压缩多改动评估预算，直接适用于 Token 成本高、单题波动大的非编程 Agent 评测与迭代。
- **可迁移的金融证据链故障分类**：将失败沿 7 环证据链对比高低分轨迹，比单纯标量分或泛化反思更易沉淀出可复用的工具/护栏改动。

## BibTeX

```bibtex
@article{he2026novaharness,
  title   = {NovaHarness: Recursive Self-Improvement of Financial Agent Harnesses},
  author  = {He, Ziyang and Hu, Yong},
  journal = {arXiv preprint arXiv:2612.07186},
  year    = {2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
