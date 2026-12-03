# InsightPro: Condensed Domain Knowledge as a First Step toward Autonomous Research

| 元信息 | |
|---|---|
| **标题** | InsightPro: Condensed Domain Knowledge as a First Step toward Autonomous Research |
| **作者** | Hanzuo Liu\*†, Kaicheng Yang\*, Junfeng Tian\*, Defeng Zhou\*, Zhihan Shan\*, Xianglong Yan, Yibai Chen, Xin Yan, Wenyi Li, Chunyu Liu, Yizhe Chi, Yong Yan, Youjie Zheng, Zheng Jiang, Calvin Xiao‡, Kaisen Yang‡, Huan-ang Gao‡ |
| **机构** | Navers Lab, Einsia.AI；Tsinghua University |
| **发表** | arXiv 预印本（v1 2026-11-30 提交，封面日期 2026-12-01；实际 PDF 32 页，arXiv 注释记 35 页、5 图、10 表） |
| **arXiv** | [arXiv:2611.40962](https://arxiv.org/abs/2611.40962) |
| **官网 / Demo** | [Homepage](https://lab.einsia.ai/insightpro) · [Demo](https://insightpro-demo.einsia.ai) |
| **代码 / 数据** | [GitHub: Einsia/InsightPro](https://github.com/Einsia/InsightPro) · [Hugging Face: Einsia/InsightPro](https://huggingface.co/datasets/Einsia/InsightPro)（arXiv 注释旧名 `Einsia/LitGraph`） |
| **类型** | 方法与资源论文（面向自主科研构想的离线领域知识蒸馏库 + 提示词工作流） |
| **Zotero** | 待补录（2026-12-03 阅读时本机 Zotero 桌面端未启动，`Connection refused`；见 [zotero/README.md](../../../zotero/README.md)） |

> **当前深度**：完整通读 + 全图表视觉核验（2026-12-03 通读 v1 全文 32 页，含 Appendix A 完整单/多 Agent 提示词与 API 规范、Appendix B 全部基线适配细节与 Native Failures 统计、Appendix C 属性图形式化定义、语料来源占比与评测口径说明）。

## 一句话总结

**InsightPro** 针对自主科研构想（Research Ideation）中“原始论文体量远超 Agent 上下文窗口”的痛点，将 2016–2026 年 **256,227 篇 AI 论文（外推全文 ~4.2B tokens）**离线按核心问题聚为 **856 个研究领域**，综合为 **53,301 条可复用 `insights`** 与 **51,858 条待解 `problems`**（保留适用/失败条件、冲突双方证据与源论文指针），使单个典型领域从 ~16M 全文 tokens 浓缩至 **~116k tokens（约 137× 体积压缩，1M 上下文可容纳 ~8 个完整领域）**。配合 `Problem → Insight → Mechanism → Idea Card → Research Blueprint` 提示词工作流，在 **38 域 × 5 生成模型 × 2 独立 LLM 裁判**下，Multi 较最强基线在 Importance 领先 **+10.7%**（3.42 vs. 3.09）、Novelty 领先 **+9.0%**（3.38 vs. 3.10）、Lit. novelty 跨各模型领先 **2.3%–4.9%**；在 **37 域 / 69 目标论文**历史贡献重建中均分高约 **1/3**（0.84 vs. 0.63）、机制命中率近翻倍（`21%/11%` vs. `11%/6%`）。

## 核心贡献

1. **开源多层级紧凑科研知识库 InsightPro（Sec 2.2, Fig 1–3, Table 9–10）**：构建四节点三边属性图 $G_L=(V_L, E_L)$（Domain / Paper / Insight / Problem），覆盖 38 个 AI 会议标签与 256,227 篇论文，按研究对象归并重复发现并区分 domain/case 两层支持度，以 SQLite + Parquet 及本地只读 HTTP/BM25 API 开源。
2. **基于外部浓缩知识的构想工作流与两阶段交付（Sec 2.3, Fig 2, App. A）**：设计六大探索视角（`G01–G06`）、强制 ≥3 组不同检索式查重与 Single/Multi-Agent 协作流程，并将「锁定核心机制的极简 **Idea Card**」与「扩写技术细节的 **Research Blueprint**」显式解耦。
3. **三轨评测与裁判诊断（Sec 3–4, Fig 4–5, Tables 1–4, 7–8）**：联合开放式 Generation（双独立裁判分列）、时间截断历史 Reconstruction 与外部 IdeaScientist 指标，配合 72 题盲评人类专家一致性检验（GPT-6 Astra $r=0.59$ vs. 专家间 $0.57$）与配对 Card–Blueprint 消融，证实 Soundness/Quality 主要反映表述详略度而非原创想法价值。

## 对我们的用处

- **外部记忆与文献库压缩范式**：InsightPro 的「按研究对象跨论文归并 → 保留适用/失败边界与冲突双方 → 源论文降级为按需回查指针」可直接用于设计 `Agent/Memory` 的离线知识蒸馏层，也适合指导本仓库课题路线图的跨论文归纳写法。
- **研究方案防漂移流程（Card → Blueprint）**：构想与写方案时先用极简 Card 锁定核心问题、机制、≥3 篇真实验证前作与证伪条件，通过筛选后再单独扩写 Blueprint（Table 3 证明长文扩写只会拉高 Soundness/Quality 而不会提升 Contribution/Importance）。
- **LLM-as-Judge 评测避坑**：评开放式科研提案时应双独立裁判分列汇报、显式解耦「想法价值」与「篇幅详略度」，并警惕固定输出上限在 thinking 模型下引发大面积 native failure（Table 8 中 CycleResearcher 在 GLM-5.3-Flash 上失败 155/190）。

---

## 1. 定位与上下文量级压缩（Introduction & Fig 1）

自主科研构想依赖两件事：模型推理能力与有限工作上下文内的知识密度。单篇 AI 论文平均约 **16,335.6 tokens**（180 篇 PDF 抽样，`o200k_base`，App. B.3），1M 上下文最多塞 ~61 篇全文；而单一细分领域动辄上千篇（~16M tokens）、全库 256,227 篇外推全文约 **4.2B tokens**。InsightPro 类比人类工作记忆的 chunking 机制，把重复背景与实现细节离线剥离，只留紧凑、可溯源、带适用边界的领域知识。

![首页总览 Bento 图](images/teaser-overview.png)

*首页总览图（原文 p.1）：浓缩领域知识规模、1M 窗口容纳 ~8 完整域的亮点、单/多 Agent 构想流程与评测雷达图（注：右下 Evaluation 卡片所列 Multi 数值 `3.41/4.18/3.93/4.00/59.9/82.1` 及 `0.93/79%/21%` 均为 GPT-6 Astra 单裁判口径）。*

![Figure 1: Organizing literature for a limited working context](images/fig1-context-scale.png)

*Figure 1（原文 p.3）：双环 ∞ 形尺度图。左环为可装入 1M 上下文的区间（Human focus ~1.3k → One paper ~16k → Domain insights+problems 116k → Agent context 1M），右环为超限原始文献区间（One domain 1,063 篇 ~16M → InsightPro 源库 ~4.2B → AI 全库 ~160B）。以 Knowledge Distillation 为例，1,063 篇估算全文 ~15.92M tokens 被压为 191 insights + 175 problems 的 **116,331 tokens**（体积比约 137×）。*

---

## 2. 知识库构建与科研构想流水线（Sec 2 & App. A, C.1）

InsightPro 形式化为属性图 $G_L = (V_L, E_L, \tau_V, \tau_E, \phi_V, \phi_E)$，四类节点 $V_L = D \cup P \cup I \cup Q$（856 domains、256,227 papers、53,301 insights、51,858 problems）通过 `contains`、`organizes`、`source_for` 三类边相连（Table 10）。分域由初始 529 条顶会研究线起步，经 `Qwen3-Embedding-0.6B` + 共享引用近邻图 + 分层 Leiden 聚类 + LLM 合并拆分得 950 条线，再把不足 100 篇的小线按语义合并（合并上限 500 篇）形成 **856 个 domain units**。

![Figure 2 编号红框标注](images/annotated/fig2-pipeline-boxes.png)

*Figure 2（原文 p.4，编号红框版；[原图](images/fig2-pipeline.png)）：(a) 离线构建 InsightPro 知识库与 (b) 在线单/多 Agent 构想与两阶段交付全流程。*

- **`[1]` 论文聚类分域（Sec 2.2 & App. C.1.2）**：Agent 将 256,227 篇论文按核心问题分派到 856 个研究领域，单篇论文可跨多个领域。
- **`[2]` 域内匹配、蒸馏压缩与溯源挂接（Sec 2.2）**：域内按发表时间顺序抽取每篇 paper card 的 insights（青圆）与 problems（粉方），判断是否匹配同研究对象的已有族（`join` 或 `new`），经 `refine & compress` 合并重复、保留适用/失败边界与同等条件下的冲突双方证据，并保留到源论文的显式指针。按支持论文数分 **domain tier**（13,924 insights / 14,264 problems）与 **case tier**（39,377 insights / 37,594 problems）。
- **`[3]` 按域封装的可复用知识库（App. C.1.3）**：以 SQLite + Parquet 发布并自带本地只读 HTTP/BM25 API，支持分页导出完整域（38 评测域中位数 51,316.5 tokens，范围 4,762–246,483）与批量回查论文卡片。
- **`[4]` 跨领域取料、共创机制与先验查重循环（Sec 2.3 & App. A.1）**：围绕目标域核心问题，从本域与其他域按六大视角（`G01` 互补组合、`G02` 跨域迁移、`G03` 重审默认假设、`G04` 诊断归因、`G05` 拓展能力边界、`G06` 自由探索）设计机制；强制执行 **≥3 组不同检索式**查最接近前作并实际阅读，若核心贡献重叠则实质修订或废弃重做（`check prior work → revise`）。
- **`[5]` 两阶段解耦交付（Sec 2.3 & App. A.3）**：先定稿极简 **Idea Card**（`IDEAS.json` + `IDEA.md` + `SEARCH_LOG.md`），再在**核心问题与机制冻结不变**的约束下扩写为 **Research Blueprint**，显式区分文献事实、推论、新增设计选择与未验证假设。Single 模式为每域 5 个隔离会话各交 1 张顶卡；Multi 模式为 6 位作者各出 5 张（30 候选）→ 1 轮公开讨论回应 → 独立 Selector 选 5 张。

![Figure 3: Domain distributions in InsightPro](images/fig3-domain-dist.png)

*Figure 3（原文 p.6）：856 个领域的论文数、insights 数与 problems 数分布。中位数分别为 198 篇（范围 15–3,568）、45 条 insights（1–520）与 44.5 条 problems（1–450）。*

---

## 3. 三轨评测体系与核心实验结果（Sec 3–4 & App. B–C）

![Figure 4 编号红框标注](images/annotated/fig4-evaluation-boxes.png)

*Figure 4（原文 p.7，编号红框版；[原图](images/fig4-evaluation.png)）：Generation、Reconstruction 与外部 IdeaScientist 三套互补评测协议。*

- **`[1]` Generation 盲评（Sec 3.1 & App. C.2）**：C（Contribution, 1–5）、I（Importance, 1–5）、S（Soundness, 1–5）基于从原始论文离线库统一检索并冻结的参考资料打分（不含 InsightPro 浓缩条目）；概念新颖性 $N_{\text{gen}}$（0–5）无额外检索、单卡独立盲评。由 `GPT-6 Astra (xhigh)` 与 `Claude Opus 5.5 (xhigh)` 两位裁判完全独立评估并分列汇报。
- **`[2]` Reconstruction 时间截断与四级量表（Sec 3.2）**：文献截断到目标论文提交月 1 号，双裁判按 `0`（无关）、`1`（方向一致）、`2`（机制相同/相近）、`3`（问题与机制实质相同）打分。
- **`[3]` Reconstruction 聚合口径（Sec 3.2 & App. C.3）**：每任务每方法提交 ≤10 候选（Opus 4.6/4.8 生成），取单目标最高分（$\ge 1$ 方向命中，$\ge 2$ 机制命中），域内均值再跨域等权平均。*（注：图右下误标 `38 domains`，正文 Sec 3.2 与 Table 2 实际为 **37 domains / 58 tasks / 69 targets**。）*
- **`[4]` IdeaScientist 文献新颖性 $N$（Sec 3.3 & App. C.5）**：仅用相关文献的结构化「问题–难点–机制」摘要（剔除摘要与实验结果）评机制级创新，映射到 0–100。*（注：图中画了 `in-domain`，但 App. C.5 说明实际仅计算 `All`，未算 `in-domain` 与 `Overall`。）*
- **`[5]` IdeaScientist 六维质量 $Q$（Sec 3.3）**：Actionability、Specificity、Clarity、Impact、Soundness、Relevance 等权均值，统一映射到 0–100 分。

### 3.1 主实验：38 域开放生成与 37 域历史贡献重建（Tables 1–2）

在 5 个主测生成模型（`GPT-6 Astra`、`Qwen3.8-27B`、`Qwen3.8-Flash-Next`、`DeepSeek-V4.1-Flash-1017`、`GLM-5.3-Flash`）+ 附录 `Claude Opus 5.5` 上，InsightPro 的 Multi 工作流在全部 5 个主测模型上均于 Contribution、Importance、Novelty、Lit. novelty 四项压过 9 个适配基线（跨 5 模型双裁判均值 Importance **3.42 vs. 3.09, +10.7%**；Novelty **3.38 vs. 3.10, +9.0%**；Lit. novelty 各模型领先 **2.3%–4.9%**），Single 紧随其后排第二；Soundness 与 Quality 处于第一梯队（与 CoI / ResearchAgent 差值在 1% 内）。

| 生成器 / 系统（Table 1 精选 & App. Table 7） | Contribution (1–5) | Importance (1–5) | Soundness (1–5) | Novelty (0–5) | Lit. novelty (0–100) | Quality (0–100) |
|---|---:|---:|---:|---:|---:|---:|
| **GPT-6 Astra · IdeaScientist** | 3.01 / 2.66 | 3.55 / 2.99 | 3.75 / 3.37 | 3.76 / 3.08 | 53.80 / 52.40 | 79.30 / 68.40 |
| **GPT-6 Astra · CoI** | 3.06 / 2.83 | 3.46 / 3.11 | 3.82 / 3.48 | 3.84 / 3.11 | 52.80 / 50.40 | 80.00 / 70.40 |
| **GPT-6 Astra · DeepScientist** | 3.00 / 2.77 | 3.38 / 3.09 | 3.93 / 3.48 | 3.55 / 3.13 | 47.70 / 48.30 | **82.80** / 75.10 |
| **GPT-6 Astra · ResearchAgent** | 3.02 / 2.83 | 3.61 / 2.97 | **4.01** / 3.48 | 3.76 / 3.17 | 58.50 / 55.30 | 81.20 / 76.30 |
| **GPT-6 Astra · AI Scientist v3** | 3.06 / 2.52 | 3.64 / 3.05 | 3.38 / 3.19 | 3.70 / 2.93 | 50.20 / 47.90 | 78.30 / 67.20 |
| **GPT-6 Astra · Single (ours)** | 3.35 / **3.02** | 4.12 / 3.24 | 3.58 / 3.47 | 3.92 / 3.48 | 57.74 / 55.26 | 81.40 / 75.00 |
| **GPT-6 Astra · Multi (ours)** | **3.41** / **3.02** | **4.18** / **3.26** | 3.93 / **3.65** | **4.00** / **3.55** | **59.89** / **57.37** | 82.10 / **76.70** |
| *Claude Opus 5.5 · Single (Table 7)* | 3.29 / 3.09 | 4.07 / 3.39 | 3.20 / 3.80 | 3.97 / 3.62 | 59.10 / 57.10 | 81.70 / 76.30 |
| *Claude Opus 5.5 · Multi (Table 7)* | 3.34 / 3.11 | 4.13 / 3.43 | 3.28 / 3.87 | 3.98 / 3.68 | 59.00 / 58.60 | 81.10 / 77.90 |

*注：每格为 `Astra 裁判 / Opus 5.5 裁判`；跨系统与裁判的模型强弱单调排序为 `GPT-6 Astra (3.28) > GLM-5.3-Flash ≈ DeepSeek-V4.1-Flash-1017 ≥ Qwen3.8-Flash-Next > Qwen3.8-27B (2.63)`。*

![Table 2: Reconstruction results by method](images/table2-reconstruction.png)

*Table 2（原文 p.12）：37 域历史贡献重建结果。Single（`0.94/0.73`）与 Multi（`0.93/0.75`）双裁判均分 0.84，高于最强基线 SciAgents（0.63）约 1/3；Multi 机制命中率 `21% / 11%` 接近最强基线 DeepScientist（`11% / 6%`）的两倍，也大幅领先 Raw-paper RAG（`0.62/0.44`，方向 `48%/36%`，机制 `11%/8%`）。*

### 3.2 人工一致性核验与核心消融（Fig 5, Tables 3–4）

![Figure 5: Agreement between LLM judges and human experts](images/fig5-human-agreement.png)

*Figure 5（原文 p.13）：12 个非开发域 × 6 系统 = 72 题盲评上，人类专家间一致性（均值 `0.57`）与 5 位 LLM 裁判（Qwen3.8-27B `0.43` → GPT-6 Astra `0.59`）的逐项 Pearson 相关。Soundness 是人类（`0.52`）与所有裁判（最高 `0.49`，Astra `0.47`）一致性最低的维度。*

![Table 3: Paired Idea Cards and Research Blueprints](images/table3-card-vs-blueprint.png)

*Table 3（原文 p.13）：同一批 Idea 分别以 Card 与 Blueprint 形态评分的配对对照（Astra 生成器）。扩写为 Blueprint 后，Soundness（Multi 双裁判均 `3.79→4.08`）、Quality（`79.4→82.2`）和 Lit. novelty（`58.6→61.3`）显著上升，而 Contribution 基本不变（≤0.14）、Importance 略降，证明 Soundness 与 Quality 主要反映论述详略度。*

![Table 4: Comparison with raw-paper retrieval](images/table4-rag-ablation.png)

*Table 4（原文 p.14）：与同源原始论文 RAG 的 4 模型消融对比（不含 DeepSeek-V4.1-Flash-1017）。Multi 在均值上全面领先（Lit. novelty 双裁判均 `51.5 vs. 43.4`，Importance `3.38 vs. 2.78`）；但两个 Qwen3.8 模型上 RAG 的 Soundness 高于 Single/Multi，再次印证 Card 较短篇幅对 Soundness 的影响。此外，Table 8 显示 Single/Multi 在 4 模型 × 190 槽中均为 **0 native failure**，而 CycleResearcher（因 19k 输出上限被 thinking token 耗尽）与 IdeaScientist 在 GLM-5.3-Flash 上分别失败 **155/190** 与 **106/190**。*

---

## 4. 读者批判与局限分析（分析，非原文主张）

1. **知识库全文占比仅 11%，137× 为体积比而非等价信息压缩比**：Appendix C.1.2 披露 256k 篇卡片中 **46% 仅基于摘要、43% 来源未知、仅 11% 基于全文**（App. B.3 亦坦承 Table 9 对比的是体积而非信息量）。因此不能把 137× 误读为无损全文蒸馏。
2. **生成算力/候选预算不对称且缺成本账单**：Single 单回合限时 4–24h、Multi 先生成 6×5=30 候选再讨论选 5 张，而多个基线（如 AI Scientist v3 仅给 5 篇冻结摘要、Raw-paper RAG 单次生成 1 张）检索深度与采样预算显著更低；全文未报告各系统 token 消耗与耗时，难以剥离「浓缩知识表示」与「长程搜索 + 30 选 5」各自的净贡献（作者在 Limitations 中也明确承认未做等 token 预算同源摘要对照）。
3. **同系裁判偏置与历史重建数据污染**：Table 1 的 Astra 块和 Table 7 的 Opus 5.5 块均含「生成器与裁判同模型」配对（Opus 5.5 给自产 Multi 的 Soundness 比 Astra 高出 `0.59` 分）；Reconstruction 的 Opus 4.6/4.8 生成器可能已在预训练见过部分目标论文，且各基线在重建时的辅助组件并不完全对齐（如 CoI 缺引用图、目标论文取自 InsightPro 底层语料，App. C.3）；另提示词开发的 3 个域（efficiency / latent-reasoning / distillation）仍留在 38 评测域中（人工验证 12 域已剔除）。
4. **可核验的展示口径与细节瑕疵**：① p.1 首页 Evaluation 卡片全取 **GPT-6 Astra 单裁判**高分而非双裁判均值；② Figure 4 中 Reconstruction 误标 `mean over 38 domains`（实为 37 域），并画出了实际未计算的 `in-domain` 指标；③ arXiv 注释写 `35 pages`、`Einsia/LitGraph`，实际 PDF 为 32 页、正文定名 `Einsia/InsightPro`。
5. **未验证执行闭环**：所有生成结果停留在提案与 Blueprint 阶段，未真实写代码跑下游基准，仍存在 *The Ideation-Execution Gap*（Si et al., 2025）风险。

---

## BibTeX

```bibtex
@article{liu2026insightpro,
  title={InsightPro: Condensed Domain Knowledge as a First Step toward Autonomous Research},
  author={Liu, Hanzuo and Yang, Kaicheng and Tian, Junfeng and Zhou, Defeng and Shan, Zhihan and Yan, Xianglong and Chen, Yibai and Yan, Xin and Li, Wenyi and Liu, Chunyu and Chi, Yizhe and Yan, Yong and Zheng, Youjie and Jiang, Zheng and Xiao, Calvin and Yang, Kaisen and Gao, Huan-ang},
  journal={arXiv preprint arXiv:2611.40962},
  year={2026},
  url={https://arxiv.org/abs/2611.40962}
}
```
