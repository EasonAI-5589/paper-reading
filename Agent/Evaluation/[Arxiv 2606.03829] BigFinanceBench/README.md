# BIGFINANCEBENCH: A Workflow-Grounded Benchmark for Financial-Research Agents

- **论文**: BIGFINANCEBENCH: A Workflow-Grounded Benchmark for Financial-Research Agents
- **作者**: Alex Wang\*, Georg Meinhardt\*, Jacob Katz, Joseph H. Kim, Pratyush K. Chaudhary, Chase Blagden, Eric Xu（Rogo；OpenAI）
- **发表**: arXiv 预印本（2026-06-02）；同时在审 ICLR 2027（[OpenReview ZdxKV3FJxn](https://openreview.net/forum?id=ZdxKV3FJxn)）
- **arXiv / DOI**: [arXiv:2606.03829](https://arxiv.org/abs/2606.03829)
- **代码 / 数据**: [Rogo-Technologies/big-finance-benchmark](https://github.com/Rogo-Technologies/big-finance-benchmark) · [HF Subset (50 题)](https://huggingface.co/datasets/RogoAI/big-finance-benchmark)（全量 928 题未公开以防污染）
- **Zotero**: 待补录（Zotero 启动后 `zot.py add-arxiv 2606.03829`）

由 52 位投行、PE 与买方从业专家撰写并经 12 位独立审校员逐题复算审核（81% 条目留有实质返工修改记录），构建 **928 道开放式金融研究任务**，覆盖 **9 类金融工作流 × 6 类分析技能**，并为每道题配真值参考答案与按分步权重拆解的专家 Rubric（共 **15,656 条二元、原子、自包含细则，总计 36,241 分**，其中点权占比 Retrieval 29.5%、Definition 5.8%、Calculation 63.2%）。在统一公开源 ReAct 框架（50 步预算，`web_search` / `edgar_search` / `fetch_url` / `python_exec`）与双裁判均值（`Gemini 3.1 Pro Preview` + `Claude Opus 4.7`，最终答案一致率 $\kappa \in [0.952, 0.973]$）下评测 10 个模型（每题 3 次）：① 基准远未饱和，并列榜首 `Claude Opus 4.7` 与 `GPT-5.5` 加权 Rubric 得分均仅 **58.8%**（最终答案准确率 `41.5%` / `44.3%`），`Claude Sonnet 4.6` **58.5%**（`38.4%`），`Qwen 3.6 27B` **47.3%**；② 最终答案准确率平均比 Rubric 低 `15.95 pp`（是有损代理，且 `Gemini 3.1 Pro` 与 `Gemini 3 Flash` 在两项指标上排名反转）；③ **阶段拆解发现（Sec 4.2 & App. E）**：模型间的主要差距发生在进入「干净设定（Retrieval 与 Definition 全对）」之前；一旦进入干净设定（2,909 条 RD-clean 样本），模型间残余计算差异仅 **5.1 pp**，远小于题目自身难度跨度（`p10–p90` 达 `49.7 pp`）；④ Top-3 模型在不同工作流上互有专精，简单特征路由即可在 Rubric / 最终准确率上相对超单模型最高点 `+4.5 pp` / `+4.7 pp`。

**与主题的关系**: 强调「可审计推导过程（数据源、会计期、会计定义、假设、公式）」而非只测最终数字的金融研究工作流基准，在「推导细则颗粒度与检索/定义前置瓶颈」上直接关联长程专业任务评测设计。

## 对我们的用处

- 明确了金融专业任务中「先定对数据源与口径定义（clean setup）vs 后续计算」的贡献分解思路，可直接借鉴用于区分“策略/口径选错”与“纯执行计算错误”。
- 揭示了单一 LLM 裁判对 Rubric 的偏好偏移（Opus 裁判给 GPT-5.5 多打 `+5.3 pp` 足以改写第 1/第 3 排序），提醒多指标、多裁判或确定性校验在专业评测中的必要性。
- **定位边界参考**：该工作聚焦公开 SEC/网页问答型研究（ReAct 工具调用），不测容器内多文件工程交付件与跨 Harness 框架对照，也不做失败因果干预与指导文档修复对比。

## BibTeX

```bibtex
@article{wang2026bigfinancebench,
  title={BIGFINANCEBENCH: A Workflow-Grounded Benchmark for Financial-Research Agents},
  author={Wang, Alex and Meinhardt, Georg and Katz, Jacob and Kim, Joseph H. and Chaudhary, Pratyush K. and Blagden, Chase and Xu, Eric},
  journal={arXiv preprint arXiv:2606.03829},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
