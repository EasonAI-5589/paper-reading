# OdysseyBench: Evaluating LLM Agents on Long-Horizon Complex Office Application Workflows

- **论文**: ODYSSEYBENCH: EVALUATING LLM AGENTS ON LONG-HORIZON COMPLEX OFFICE APPLICATION WORKFLOWS
- **作者**: Weixuan Wang†, Dongge Han†, Daniel Madrigal Diaz, Jin Xu, Victor Rühle, Saravan Rajmohan（University of Edinburgh；Microsoft）
- **发表**: arXiv 预印本（2025-08-12）
- **arXiv / DOI**: [arXiv:2508.09124](https://arxiv.org/abs/2508.09124)
- **代码 / 数据**: [microsoft/OdysseyBench](https://github.com/microsoft/OdysseyBench)
- **Zotero**: 待补录（见 [zotero/README.md](../../../zotero/README.md)）

针对现有办公与工具评测多为自包含、互不依赖的“原子任务”，难以评估 Agent 在多日交互、混杂闲聊且信息零散的历史上下文中提炼任务意图并跨应用协同的能力，微软与爱丁堡大学联合提出跨 **Word、Excel、PDF、Email、Calendar** 五大办公应用的长程工作流基准 **OdysseyBench** 及基于 `GPT-4.1` 的自动化多智能体构造框架 **HOMERAGENTS**。全基准共计 **602 道任务**（单应用 `153`、双应用 `166`、三应用 `283`），在 Docker 文件系统沙盒内运行（典型需 `3–15` 步执行）并结合精确匹配、模糊匹配与代码执行验卷，分为两大互补子集（Table 1）：① **OdysseyBench+**（**300** 题：`93` 单 / `95` 双 / `112` 三应用），通过双智能体迭代精修管线 `HOMERAGENTS+`（Generator–Verifier 最多 $N_{\max}=5$ 轮反馈）将 `OfficeBench` 原子任务扩充为均含 **27.9 个会话、3,468.9 tokens** 的碎片化跨日对话（≥5 天、≥10 轮）；② **OdysseyBench-Neo**（**302** 题：`60` 单 / `71` 双 / `171` 三应用），由基于 `Magentic-One` 的四阶段架构 `HOMERAGENTS-NEO`（规划 Orchestrator → 应用探索 Surfers → 任务生成 → 5 日对话合成）从零创建，固定 **5.0 个会话/对话**、均值 **73.2 轮/会话**、**5,169.9 tokens/对话**（对话体量较前者高出约 **49%**）。数据集经由 `o3` 双路一致性校验（完整任务描述 $T$ vs 仅抽象意图与子指令 $(I,K)$ 均可解）、5 位 `GPT-4.1` 裁判多数投票（Table 2：`Completeness / Appropriateness / Both` 在 `OdysseyBench+` 为 `81.33 / 88.33 / 72.67`，在 `OdysseyBench-Neo` 为 `93.71 / 88.08 / 83.77`）以及 3 位英语母语标注员人工精选，人类在 `OdysseyBench-Neo` 抽样实测通过率达 **91.43%**（1/2/3 应用分别为 `92.31% / 90.00% / 91.67%`，Table 3）。在 10 款专有与开源模型上的系统评测（Tables 4–6）揭示三项核心规律：① **跨应用协作导致全线性能陡降（Table 4，长上下文基线）**——在 `OdysseyBench+` 上，榜首 `o3` 总通过率 **56.19%**（`1-app 72.83% → 2-app 70.53% → 3-app 30.36%`）、`GPT-5` **54.00%**（`75.27% → 66.32% → 25.89%`）、`GPT-5-chat` **40.33%**、`DeepSeek-R1` **39.33%**、`GPT-4.1` **35.67%**、`GPT-4o` **33.67%**、`Qwen-3-32b` **27.00%**、`o3-mini` **23.75%**、`GPT-4o-mini` **19.00%**、`DS.-Distill-Qwen-32b` **15.33%**；在 `OdysseyBench-Neo` 上，`o3` **61.26%**（`68.33% → 60.56% → 59.06%`）、`GPT-5-chat` **57.62%**、`GPT-4.1` **56.62%**、`GPT-5` **55.96%**、`DeepSeek-R1` **54.97%**、`GPT-4o` **51.99%**、`o3-mini` **49.34%**、`GPT-4o-mini` **37.75%**、`Qwen-3-32b` **25.50%**、`DS.-Distill-Qwen-32b` **19.21%**。② **连贯语义摘要 RAG 胜过全量长上下文与碎片检索（Tables 5–6，`GPT-4o` + `text-embedding-3-large`）**——在上下文更连贯稠密的 `OdysseyBench-Neo` 上，直接输入全历史长上下文基线为 **51.99%**（`6,700` tokens），切分成单轮 `raw utterance` top-50 暴跌至 **38.74%**（`915` tokens），而采用 `summary session` top-5 即升至 **53.64%**（`2,200` tokens），**跨会话 `summary chunk` top-25 达到最高 `56.29%`（仅耗 `1,360` tokens，约基线 20%）**，且把 `top-k` 进一步扩至 50 反会因噪音稀释微降至 `54.97%`（`1,460` tokens）；在短碎会话的 `OdysseyBench+` 上，`summary chunk` top-25 亦以 `600` tokens 逼近长上下文全量（`33.33%` vs `33.67%` @ `8,000` tokens）。③ **四类主要失败模式与文件热点（Sec 6, Figs 4–5）**：人工轨迹分析归纳为漏读对话提及文件、漏做关键分析动作、错调应用工具（如应先用 Word 撰写再转 PDF 却直接调用 PDF 工具）与规划顺序颠倒，且报错集中于 `docx` 与 `xlsx` 文件创建及写入阶段。

**与主题的关系**: 将办公自动化评测从「自包含单步指令」升级为「多日长对话意图抽取 + 跨应用文件协同」的代表性基准，同时为长程记忆/RAG 存储粒度提供了严格的定量消融对照。

## 对我们的用处

- **“语义连贯块摘要（Chunk Summary）”记忆策略的实证支撑**：在长对话办公工作流中，`summary chunk`（top-25）仅用约 20% Token 即可反超全量长上下文基线（`56.29% vs 51.99%`），而单轮碎片检索在 3-app 任务上劣于摘要 2–3 倍，直接指导长程 Agent 记忆/上下文压缩的粒度设计。
- **双路可解性验证的合成质控技巧**：`HOMERAGENTS` 要求强模型同时在“完整任务书 $T$”与“仅有抽象意图+多日对话提取源”下可解，并辅以多裁判投票过滤意图泄漏，能低成本防止合成长程基准出现欠指定不可解任务。
- **暴露跨应用工具顺序与办公文件写入瓶颈**：模型从 1-app 到 3-app 急剧跌分（如 `GPT-5` 在 `OdysseyBench+` 从 `75.27%` 跌至 `25.89%`）且错误集中于 `docx/xlsx` 写入与工具前置条件顺序，可作为多工具规划错误分类的重要参考维度。

## BibTeX

```bibtex
@article{wang2025odysseybench,
  title   = {OdysseyBench: Evaluating LLM Agents on Long-Horizon Complex Office Application Workflows},
  author  = {Wang, Weixuan and Han, Dongge and Diaz, Daniel Madrigal and Xu, Jin and R{\"u}hle, Victor and Rajmohan, Saravan},
  journal = {arXiv preprint arXiv:2508.09124},
  year    = {2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
