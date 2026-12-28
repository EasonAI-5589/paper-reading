# FrontierFinance: A Challenging Benchmark for Measuring Frontier Intelligence of Finance Agents

- **论文**: FrontierFinance: A Challenging Benchmark for Measuring Frontier Intelligence of Finance Agents
- **作者**: Yuhao Zhang, O. Ozan Koyluoglu, Thejas Venkatesh, Richard Diehl Martinez, Vishank Bhatia, Arash Alidoust, Ashwin Paranjape（Samaya AI）
- **发表**: arXiv 预印本 / Samaya AI Technical Report（arXiv 2026-08-12 / 报告 2026-08-13，35 页）
- **arXiv / DOI**: [arXiv:2608.11683](https://arxiv.org/abs/2608.11683)
- **代码 / 数据**: [项目主页](https://research.samaya.ai/benchmarks/frontier-finance) · [HF Dataset (samaya-ai/FrontierFinance)](https://huggingface.co/datasets/samaya-ai/FrontierFinance)（公开完整 220 题、11,543 条 Rubric 及判分代码）
- **同名消歧**: 需与早先发表的同名 **长程电脑操作 / 电子表格建模基准** [FrontierFinance-CU (arXiv:2604.05912)](../%5BArxiv%202604.05912%5D%20FrontierFinance-CU/)（Michael Krumdick、Varshini Reddy、Chris Tanner 等，2026-04-07，25 道平均需 >18 小时人工完成的多步骤金融建模 Computer-Use 任务，即本报告 Ref `[31]`）严格区分；本条目为 **Samaya AI 团队发布的开放域投资研究长文问答基准 `arXiv:2608.11683`**，也是 [HSAD](../../../Harness-RSI/%5BArxiv%202610.13000%20TR%5D%20HSAD%20%E2%9C%85/) 所用主评测集。
- **Zotero**: 待补录（见 [zotero/README.md](../../../../zotero/README.md)，Zotero 启动后 `zot.py add-arxiv 2608.11683`）

针对已有金融基准多偏重窄口径财务数据抽取（`FinanceBench` 等）或缺乏真实分析师开放域工作流覆盖的缺口，Samaya AI 组织前买方权益分析师、卖方研究助理与投行从业者经四阶段编审清洗（Workflow 映射出题 → 溯源 Rubric 编写 → Agent 辅助去主观与双审校 → 分层均衡），从 **>4,500 道内部全标注池**（留出 ~4,300 题）中抽取公开 **220 道带锚定日期（Query Date，剔除未来预测题）的开放域投资研究问题**与 **11,543 条二元溯源 Rubric**（平均 **52.5 条/题**，标有 `must-have` 必选项与 `supplementary` 补充项）。题库均衡覆盖投资全流程 **6 类核心用例**（Table 6）：`Financial Data Extraction`（70 题 / 31.8%）、`Sector, Industry & Macro`（38 题 / 17.3%）、`Earnings & Events`（36 题 / 16.4%）、`Company Research`（32 题 / 14.5%）、`Coverage & Catalyst Monitoring`（27 题 / 12.3%）与 `Screening & Discovery`（17 题 / 7.7%）；能力维度跨定性综合（45.0%）、跨期/跨实体/主题穷举检索（合计 147 题次）、数值推理（26.8%）与多跳工作流（24.1%）；**数据源突破纯财报限制**（Table 9）：SEC 文件仅占 **39%**（4,538 条），其余分散于公司材料（电话会纪要/新闻稿等 **25%**）、行业专业知识（**19%**）、行情数据（**7%**）、新闻（**3%**）与监管数据（**1%**）。经 ~77K 条三裁判两两难度判别拟合 Bradley–Terry（BT）标尺（n=4,212 内部池，Table 13–14）：`FrontierFinance` 中位难度达 **80.0 百分位**（均分 4.84、中位 +3.73、IQR 10.38，按 +0.94 / +7.25 均分 Hard 73 / Medium 74 / Easy 73），显著难于 `Finance Agent v2`（n=27，中位 48.6%，0% Hard）、`BigFinanceBench`（n=50，41.2%，2.0% Hard）与 `FinanceBench`（n=150，15.9%，0% Hard）。评分以 **GPT 5.4 + Gemini 3.1 Pro + Claude Sonnet 4.6** 三裁判多数表决宏平均 Rubric 合格率 $R_{\text{all}}$ 与 $R_{\text{must-have}}$（两者相关 $r=0.99$），统一限定 200 次工具调用与 300 秒预算。在 **3 套 Harness** 上测得核心发现（Table 4 & Table 16–17）：① **Harness 架构主导质量与成本帕累托边界**——**Samaya 自研生产 Harness**（`high effort`）以 **$R_{\text{all}}=56.0\%$ / $R_{\text{must-have}}=61.7\%$** 夺冠（277.8s、**$1.81/题**），默认档为 **52.9%** / 58.5%（218.1s、**$0.93/题**）；② **开源 6 工具 Harness（Finance Agent v2，含 SEC EDGAR、行情、网页搜索、HTML 解析、长网页检索与计算器）**下，`Claude Fable 5`（high）居底座模型第一但仅 **49.2%** / 57.6%（164.5s、**$4.06/题**，Samaya high effort 高出 6.8 pp 且单题成本低约 **2.2×**），`GPT 5.6 Sol`（medium）**46.8%** / 57.2%（170.7s、$3.03），最强开源权重模型 **`Kimi K3`**（max）拿到 **46.4%** / 56.4%（336.0s、**$0.90/题**，仅落后 Fable 5 2.8 pp 而便宜 **4.5×**）；其余模型为 `Gemini 3.6 Flash`（46.3% / $2.41）、`Claude Opus 4.8`（45.0% / $2.61）、`GPT 5.5`（43.5% / $2.80）、`GLM 5.2`（42.8% / $0.63）、`DeepSeek V4 Pro`（40.5% / $0.68）与 `Gemini 3.1 Pro`（30.5% / $1.72）；而仅带内置网页搜索的 `Web Search Harness` 全面受限（`Claude Opus 4.8` **33.0%**、`Gemini 3.1 Pro` **30.7%**、`GPT 5.5` **20.7%**）；③ **开放式投研长尾远未饱和（Table 16）**：在 `Screening & Discovery`（最高 `Kimi K3` **36.9%**、`GPT 5.6 Sol` **36.5%**、`Samaya high effort` **36.2%**、`Claude Fable 5` **33.3%**；摘要约 33%）与 `Sector, Industry & Macro`（最高 `GPT 5.6 Sol` **40.9%**、`Samaya` **38.7%**、`Samaya high effort` **38.5%**、`Claude Fable 5` **38.1%**；摘要约 39%）全线低于 41%；④ **轨迹诊断揭示直跳 URL 幻觉与三阶段收敛（Sec 7, Fig. 10–11）**：所有模型呈现「前 10% ≥80% 搜索 → 中期解析检索 → 末期计算器收口（Fable 5 末 10% 占 80%）」三阶段轨迹且顶级系统延迟均收敛于 164–171s，但并发度差异巨大（`GPT 5.6 Sol` 5.86 次/轮 vs `Gemini 3.6 Flash` 1.00 次/轮）；更关键的是 `Claude Fable 5`（906 次 HTML 解析中 **26.7%**）、`Kimi K3`（14.7%）与 `Claude Opus 4.8`（13.9%）高频绕过搜索直接凭参数记忆拼接 URL（如 `sec.gov`），其解析失败率远高于搜索发现链接（**27.7% vs 18.5%**、**30.3% vs 25.0%**、**33.8% vs 20.5%**，`GPT 5.6 Sol` 达 **38.8% vs 15.7%**），持续浪费 Token 并污染上下文（`Gemini 3.6 Flash` 在 1,093 次解析中直跳率为 **0.0%**）。

**与主题的关系**: 当前规模最大的完全公开开放域投研工作流基准（220 题 / 11,543 条溯源 Rubric），从“Harness 主导帕累托前沿、非 SEC 证据源协同、开放筛选瓶颈与参数记忆直跳 URL 失败模式”四个侧面为专业研究代理评测提供对照基准。

## 对我们的用处

- 实证证明「同一批模型在仅网页搜索（20.7–33.0%）、通用 Finance Agent v2 工具箱（40.5–49.2%）与深度优化 Harness（52.9–56.0%）间存在跨档差距」，直接警示评测与对比专业代理时必须先拉齐工具与数据检索基座。
- 其对「参数记忆直接拼 URL 导致 27.7–38.8% 访问失败并污染上下文」的轨迹归因切面，可直接用于检查长程研究代理检索阶段的幻觉与无效轮次损耗。

## BibTeX

```bibtex
@techreport{zhang2026frontierfinance,
  title       = {FrontierFinance: A Challenging Benchmark for Measuring Frontier Intelligence of Finance Agents},
  author      = {Zhang, Yuhao and Koyluoglu, O. Ozan and Venkatesh, Thejas and Martinez, Richard Diehl and Bhatia, Vishank and Alidoust, Arash and Paranjape, Ashwin},
  institution = {Samaya AI},
  year        = {2026},
  month       = aug,
  number      = {arXiv:2608.11683},
  url         = {https://arxiv.org/abs/2608.11683}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
