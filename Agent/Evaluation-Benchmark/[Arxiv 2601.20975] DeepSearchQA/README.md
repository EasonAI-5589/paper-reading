# DeepSearchQA: Bridging the Comprehensiveness Gap for Deep Research Agents

- **论文**: DeepSearchQA: Bridging the Comprehensiveness Gap for Deep Research Agents
- **作者**: Nikita Gupta\*, Riju Chatterjee\*, Lukas Haas\*, Connie Tao\*, Andrew Wang, Chang Liu, Hidekazu Oiwa, Elena Gribovskaya, Jan Ackermann, John Blitzer, Sasha Goldshtein, Dipanjan Das（Google DeepMind、Google Search、Kaggle、Google Research）
- **发表**: arXiv 预印本（2026-01-28；报告首页标注 2026-01-30）
- **arXiv / DOI**: [arXiv:2601.20975](https://arxiv.org/abs/2601.20975)
- **榜单**: [Kaggle DeepSearchQA Leaderboard](https://www.kaggle.com/benchmarks/google/dsqa/leaderboard)
- **Zotero**: 待补录（见 [zotero/README.md](../../../zotero/README.md)）

针对 SimpleQA、GAIA、HLE、BrowseComp 等传统基准普遍采用“单实体答案”、只奖励精确找到“草堆里的针”而无法度量真实科研与分析所需的「穷举完整清单」能力的 **完备性鸿沟（Comprehensiveness Gap）**，Google 团队提出面向开放网页多跳信息搜寻的 **DeepSearchQA**，集中检验三项关键能力：① 跨数百异构来源的 **系统性汇总（Systematic Collation）**、② 跨表面变体的 **实体消歧与去重（Entity Resolution）**，以及 ③ 无显式结束信号下的 **动态停搜判准（Stopping Criteria，“尚未找到” vs “确实不存在”）**。全基准含 **900 道**手工编写的因果依赖链提示词，覆盖 **17 个领域**（政治与政府、金融与经济、科学、健康、历史、地理、媒体等），全部问题均锚定特定年份或静态官方数据源（如人口普查、CDC、NHTSA、World Bank、SEC 财报）以降低在线网页飘移；真值空间兼顾单答案（Single Answer）与集合答案（Set Answer，含枚举列表与复合子问），每题均经过「3 位审校员无答案盲检索 → 与原始答案交叉比对 → 冲突消解并剔除歧义题」三阶段质检协议。评测仅面向最终交付集合（outcome-based），采用零样本 `Gemini 2.5 Flash` 语义对齐裁判，同时报告平衡精确率与召回率的 **F1-Score** 及四类互斥分桶（`Fully Correct` $S=G$、`Fully Incorrect` $S\cap G=\emptyset$、`Partially Correct`，以及识别出全部真值却夹带误报的 `Correct with Extraneous Answers` $G\subset S$ 即对冲失败）。由 Kaggle 独立执行的榜单评测（Table 4）揭示：① **专研 Agent 迭代闭环显著领跑纯模型**：`Gemini Deep Research Agent`（`Fully Correct` **66.09 ± 3.16%**、`Fully Incorrect` **9.95 ± 2.00%**、夹带冗余 `10.30 ± 2.03%`、**F1 81.90**）与 `GPT-5 Pro High Reasoning`（**65.18 ± 3.11%**、`14.13 ± 2.28%`、`8.12 ± 1.79%`、**F1 78.98**）居首，其后为 `GPT-5 High Reasoning`（`59.41%` / F1 `73.24`）、`Gemini 3 Pro Preview`（`56.56%` / F1 `76.86`）、`o3 Deep Research`（`44.24%` / F1 `66.45`，冗余最高达 `11.74%`）及 `o4 Mini Deep Research`（`40.36%` / F1 `61.76`）；② **陡峭的推理能力门槛与测试时扩展效应**：中小模型出现阶跃式崩溃——`Gemini 2.5 Flash` `Fully Correct` 骤降至 `25.92%`（`Fully Incorrect` 飙升至 `45.27%` / F1 `42.99`），`Claude 4.5 Opus / Sonnet / Haiku` 分别为 `24.01% / 16.04% / 12.78%`（F1 `40.20 / 27.85 / 22.24`）；而在测试时增加采样次数 $n$，`Gemini Deep Research Agent` 可从 $n=1$ 的 `67.18%` 单调升至 $n=2$ `74.51%`、$n=4$ `81.72%`、$n=8$ **`85.71%`**；③ **“最后一英里问题”与典型败因（Table 5）**：榜首模型 F1（`81.90` / `78.98`）与严格全对率（`66.09%` / `65.18%`）之间均存 **~13–15 pp** 差距，源自「长尾实体漏检（under-retrieval）」与「边界不清导致的过检对冲（over-retrieval）」，典型失败包括缺乏具体数据时擅自估数排序、无法读取网页提供的 Excel 下载文件而中断或改搜残缺二手来源，以及已找到原始文献列表却未按题干限定条件过滤收尾。

**与主题的关系**: 将深度搜索 Agent 的评测范式从「单答案精准检索」扩展至「完备集合召回 + 去重精度 + 动态停搜」，是 Deep Research 类工作流评估与防对冲计分的重要参照基准。

## 对我们的用处

- **集合级四分桶指标与防“宽撒网对冲”机制**：将 `Correct with Extraneous Answers`（$G \subset S$）单列并与 `F1` / `Fully Correct` 并报，可直接惩罚模型为保召回率而并列多个候选答案或附带近似项的投机行为。
- **三阶段盲检 + 静态时间锚点构题协议**：针对依赖开放互联网的检索基准，通过“明确历史口径或静态权威数据源 + 3 人独立重现冲突消解”控制题目漂移与真值争议。
- **暴露表格附件盲区与阶跃式能力门槛**：`GPT-5 Pro` 在遇 Excel 下载链路时停摆以及小模型 `Fully Incorrect` 暴涨（`45.27%–71.00%`）表明，深度检索评测必须覆盖非 HTML 文件解析工具链与停搜校验。

## BibTeX

```bibtex
@article{gupta2026deepsearchqa,
  title   = {DeepSearchQA: Bridging the Comprehensiveness Gap for Deep Research Agents},
  author  = {Gupta, Nikita and Chatterjee, Riju and Haas, Lukas and Tao, Connie and Wang, Andrew and Liu, Chang and Oiwa, Hidekazu and Gribovskaya, Elena and Ackermann, Jan and Blitzer, John and Goldshtein, Sasha and Das, Dipanjan},
  journal = {arXiv preprint arXiv:2601.20975},
  year    = {2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
