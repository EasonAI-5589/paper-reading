# HSCodeComp: A Realistic and Expert-level Agent Benchmark for Hierarchical Rule Application

| 元信息 | |
|---|---|
| **标题** | HSCodeComp: A Realistic and Expert-level Agent Benchmark for Hierarchical Rule Application |
| **作者** | Tian Lan\*, Yiqian Yang\*, Qianghuai Jia†, Li Zhu, Hui Jiang, Hang Zhu, Weihua Luo, Longyue Wang（共同一作 `*`；通讯作者 `†`: `qianghuai.jqh@alibaba-inc.com`） |
| **机构** | Alibaba Group（官方代码仓署名：Alibaba Group · MarcoPolo Team） |
| **发表** | **ACL 2026（Main-Oral · Best Resource Paper）**（*Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 20458–20489, July 2–7, 2026, San Diego, CA · [ACL Anthology 页面](https://aclanthology.org/2026.acl-long.937/) · [Official PDF](https://aclanthology.org/2026.acl-long.937.pdf) · [DOI `10.18653/v1/2026.acl-long.937`](https://doi.org/10.18653/v1/2026.acl-long.937) · [ACL 2026 Best Papers 官方页](https://2026.aclweb.org/program/best_papers/)） |
| **arXiv** | [arXiv:2510.19631](https://arxiv.org/abs/2510.19631)（v1: 2025-10-22，`cs.CL`） |
| **代码 / 数据** | [GitHub: AIDC-AI/Marco-DeepResearch (`HSCodeComp`)](https://github.com/AIDC-AI/Marco-DeepResearch/tree/main/Marco-DeepResearch-Family/HSCodeComp) · [HuggingFace: AIDC-AI/HSCodeComp](https://huggingface.co/datasets/AIDC-AI/HSCodeComp)（632 条专家标注商品样本、评测脚本 `eval/test_llm.py`，Apache-2.0 协议） |
| **类型** | 基准与层次规则推理实证研究（面向跨境电商 10 位 HSCode 归类的多级专家规则应用基准，含 26 名资深领域专家双盲+仲裁标注、23 套模型/Agent 横评与反直觉消融剖析） |

> **当前深度**：完整通读 + 核心图表提取与编号红框标注 + 官方信息核验（2026-12-13 通读 **ACL 2026 正式版 32 页**全正文及 Appendix A–K，对照官方 `.bib`、ACL Anthology 元数据及 `AIDC-AI/Marco-DeepResearch` 开源仓文档；提取 7 张原图/主表并对其中的核心总图、标注流水线与主结果表作零遮挡红框标注；未使用 Zotero 与 MinerU，仅经本地 PyMuPDF 全文抽取精读）。

---

## 一句话总结

针对现有 Agent 基准大多停留在开放域网页检索（Level 1，如 `GAIA`、`BrowseComp`）或结构化数据库/图谱查询（Level 2，如 `MedBrowseComp`、`FinSearchComp`）、忽视法律/医疗/贸易中“从大类到细则与例外条款逐层裁决”的 **Level 3 层次规则应用（Hierarchical Rule Application）** 能力，本文推出 **HSCodeComp**：按真实电商销量与类目分布抽取 **632 个**含噪声标题、属性与图片的商品，配套美国官方 **HTSUS 税则树（`>19,000` 个有效 10 位编码）**、6 条专家决策规则与 **U.S. CBP CROSS** 历史裁定库，并由 **26 名**平均从业超 5 年的关务专家（时薪 `$34.6`）双盲标注与仲裁（`10%` 抽样复核分歧率仅 `2%`）。对 **14 个**基座模型、**6 套**开源 Agent 框架与 **3 套**商业 Deep Research 系统的评测揭示了悬殊差距：人类专家准确率达 **`95.0%`**，而最强 AI 系统 `SmolAgents (GPT-5 VLM)` 10 位精确匹配率仅 **`46.83%`**（开源高于闭源商业系统如 `Gemini Deep Researcher 40.81%`、`Manus 30.61%`）；且标准 Test-Time Scaling 彻底失效（`Voting@16` 停滞、`Self-Reflection` 反降 `42.72% → 42.57%`），**过度思考反而诱发“推理漂移（Reasoning Drift）”**（限制 `WebSailor` 思考深度从 `Overthink` 到 `No-Think` 使其反升 `+5.38 pp` 至 `40.82%`），而将专家决策规则直接塞入提示词甚至令 `SmolAgents (VLM)` 下跌 **`-3.00 pp`**（`46.83% → 43.83%`）。

---

## 核心贡献

1. **提出“三级 Agent 知识复杂度阶梯”并构建专家级基准 HSCodeComp（§1, §3–4, App. B–C, Figs 1–3 & 6, Tables 7–9）**：将 Agent 能力需求抽象为 `Open-Domain (Level 1) → Structured Data (Level 2) → Hierarchical Rule Data (Level 3)`，以 10 位 HSCode 税则归类为真实载体（`632` 商品、`32` 一级电商类目、`27` HS 章、`352` 个独立 10 位编码且 `72.73%` 仅出现一次），并通过 `N=200→632` Bootstrap 95% CI 收敛证明（`600→632` 区间宽度仅缩窄 `0.21%` 至 `7.78%`）与平坦分类 SFT 反例（`Qwen3-8B` 在 `175,000` 条历史裁定上微调仅得 `0.16%`，App. G）确立任务不可绕过的规则推理本质。
2. **揭示全层级准确率断崖衰减与“开源工具 Agent 胜过商业 Deep Research”格局（§5–6, App. E.1 & E.3, Tables 1–3, 10 & 12）**：所有系统在 2 位章级尚可达 `71.52%–82.59%`，但到 10 位国别细目呈单调崩塌（最弱 `O3-mini` 仅 `1.27%`、`Qwen-Max` `3.80%`、`Claude Sonnet 4` `11.23%–11.87%`、`GPT-5` 裸模 `28.96%–29.27%`，最强 `SmolAgents (GPT-5 VLM)` `46.83%`）；在子集对比中，轻量工具编排 `SmolAgents` 与 `AWorld`（均 `42.86%`）优于 `Gemini Deep Researcher`（`40.81%`）、`Manus`（`30.61%`）与 `Grok DeepSearch`（`26.53%`）。
3. **揭露三大反直觉推理失效机制：Test-Time Scaling 失灵、Overthinking 漂移与“天真规则注入负增益”（§6.4, §7.1–7.2, App. E.2 & E.4–E.5, Fig 4, Tables 4–6 & 11）**：证明外部规则密集任务中，多轮投票（`Voting@1..16`）与自我反思均无法弥合规则误用；在工具信息充分时，减少 `WebSailor` 内部推演（`Overthink → No-Think`）带来 `+5.38 pp` 提升；直接提供专家书面决策规则反而诱发机械套用字面规则或信息过载（`-3.00 pp`）；完整网页浏览引入营销噪声也会降分（`-0.63 pp`），而移除核心税则表则暴跌 **`-10.10 pp`**。
4. **建立三层错误分类法、瀑布归因与视觉编码器“干扰现象”量化（§7.3–7.4, App. F & H–K, Figs 5 & 8–9, Tables 13–15）**：将失败拆解为感知（信息误处理、领域本体缺失）、推理规划（过早定调、规则优先级错配、推理幻觉）与反思（错误自我修正）三类；证明 `SmolAgents` 相对裸 `GPT-5` 的涨分（`183 → 270`）主要来自压缩过时编码（`16% → 5%`）与规则幻觉（`14% → 1%`）；同时量化出多模态图像带来的 `+6.42%` 收益被 `6.17%` 的视觉干扰（纯文本做对、加图后做错）严重对冲。

---

## 对我们的用处

- **评估或设计强规则、多层级垂直领域的 Agent 基准时，复用“平坦分类负基线 + 样本量 CI 收敛表 + 条件准确率”三件套**：直接依赖大模型记忆或大规模微调在长尾层级规则任务中几乎无效（17.5 万条数据微调仅 `0.16%`），而 `Table 9` 用 Bootstrap CI 宽度收窄曲线（`N=600→632` 仅变化 `0.21%`）与单题成本核算（`$1.38` 专家标注 vs `$0.11–$0.23` API）为“小而精”的专家基准提供了极具说服力的统计学背书；同时 `Table 10` 的逐层条件准确率（2 位 → 4 位 → 6 位 → 10 位）能精确定位推理到底断在粗分类还是深层例外条款。
- **在需要严格遵守外部制度/规则树的执行框架（Harness）中，抑制盲目长思考与直接长规则灌注**：本文证明“多想 = 更好”和“把完整专家守则贴进 System Prompt = 更好”在强约束任务中均可能反噬——长思考在缺乏每步工具校验时会引发推理漂移（`Overthink 35.44%` vs `No-Think 40.82%`），而整段决策规则直接注入会触发机械字面匹配（`-3.00 pp`）或与真实商品营销噪声冲突；未来更有效的 Harness 应把层级规则拆成**按步骤可查询、带排他交叉引用校验的确定性工具接口**，并辅以“视觉特征仅作结构化证据而非覆盖文本规格”的门控策略。
- **ACL Best Resource Paper 的版面、标题叙事与审稿防线设计（重点借鉴）**：
  1. **用“能力阶梯”把垂直场景升格为通用科学问题**：开篇 `Figure 1` 不写“电商关务多难”，而是左侧三栏阶梯把“网页搜索（Level 1）→ 数据库查询（Level 2）→ 带模糊边界与排他逻辑依赖的层级规则应用（Level 3）”抽象成领域无关的方法论缺口，右侧紧接 `Human 95.0%` vs `Best AI 46.83%` 灰底落差柱状图，一图完成动机定调与难度立论。
  2. **以“结论句 / 发现句”作小节与段落标题（Conclusion-as-Header Craft）**：`§6.4 Inefficacy of Test-Time Scaling`、`§7.1 Overthinking Decrease Performance`，以及 `§7.2` 四个连续 `\paragraph` 粗体断言句（*The Naive Rule Injection Gap.* / *Hierarchical Tariff Rules are Essential.* / *Supplementary Role of Knowledge Base.* / *Visual Signal are Helpful.*）乃至表格标题后缀（`Table 4: ... Less thinking leads to higher accuracy for WebSailor.`、`Table 12: ... Results indicate that GPT-5 consistently outperforms...`），让评审在 30 秒扫读时直接吸收完整因果链，无需自己从表格数字里反向归纳观点。
  3. **把所有反直觉数字做成“双栏微表 + 机理瀑布图 + 反驳附录”闭环**：主文用极紧凑的 `Table 4 / Table 5 + Table 6` 并排小表给出单一变量受控增减（`+5.38 / -3.00 / +4.11`），把庞大的长尾分布（`Fig 6`、`Tables 7–8`）、样本量置信区间稳定度（`Table 9`）、平坦微调不可行性（`App. G`）与 30 页级全流程失效案例（`Figs 10–20`、`Tables 13–15`）全部沉入附录，主文 9 页零废话、逻辑密度极高。

---

## 1. 任务定义、三级知识阶梯与数据集构建（§1–4, App. B–D, Figs 1–3 & 6, Tables 7–9）

![Figure 1 编号红框标注](images/annotated/fig1-overview-and-gap-boxes.png)

*Figure 1（ACL 2026 p.2，编号红框标注版；[原图](images/fig1-overview-and-gap.png)）：HSCodeComp 的问题定位总览与人机准确率落差。*

- **`[1]` 知识复杂度与 Agent 能力三级阶梯（§1）**：作者将现有 Agent 评测划分为三层——**Level 1（Open-Domain Data）** 测长文网页理解与检索（如 `BrowseComp`、`GAIA`）；**Level 2（Structured Data）** 测数据库与知识图谱的精确查询（如 `MedBrowseComp`、`FinSearchComp`）；**Level 3（Hierarchical Rule Data）** 要求在开放与结构化知识之上，**严格沿专家成文规则树进行多步裁决**，难点集中在三处：（a）自然语言规则边界模糊（`Fig 10` 蓝框示例）；（b）规则间存在显式排他条款与跨章节交叉引用（`Fig 10` 红框逻辑依赖）；（c）长链推理中各层级必须前后一致。
- **`[2]` 人机准确率鸿沟（§1, §6.1）**：右侧 10 位 HSCode 精确匹配对比显示，具备 5 年以上经验的人类专家达 **`95.0%`**，而所有评测系统中最优的 `SmolAgents (GPT-5)` 仅 **`46.83%`**（图中标 `46.8%`），与人类之间存在近 **`48.2 pp`** 的巨大灰色缺口；裸推理模型如 `GPT-5` 仅 `29.0%`、`Claude Sonnet 4` `11.9%`、`O3-mini` 跌至 `1.3%`。
- **`[3]` 顶级 AI 上限标尺（`Best AI: 46.83%`）**：即便挂载全套检索与多模态视觉工具，当前最强 Agent 仍无法跨越 50% 及格线，且该上界无法通过常规 Test-Time Scaling 突破。

![Figure 2: Product profile example](images/fig2-product-profile.png)

*Figure 2（ACL 2026 p.4，[原图](images/fig2-product-profile.png)）：HSCodeComp 真实电商商品输入模式 $x = (t, A, c, i, p, u, r)$ 与 10 位目标输出树路径示例。*

任务形式化为 $f : (\mathcal{X}, \mathcal{R}, \mathcal{K}) \rightarrow \mathcal{Y}$（§3, p.3–4）：
- **输入空间 $\mathcal{X}$**：保留真实全球电商平台的噪声特征，包括冗长含营销词的标题 $t$、结构化（常含缺漏或冲突）键值对属性 $A = \{(k_j, v_j)\}_{j=1}^K$、电商平台三级类目 $c$、商品主图 $i$、价格与币种 $(p, u)$（图中游戏机示例为 `831.55 CNY`）。
- **层次规则 $\mathcal{R}$ 与领域知识 $\mathcal{K}$**：包括（1）来自官方 **eWTP** 平台的美国统一关税表 **HTSUS** 法律条文与章节注释（含 `Section → Chapter → Heading → Subheading` 排他逻辑）；（2）资深关务专家提炼的 **6 条递进决策规则（Decision Rules 1–6，见 `Fig 12`）**（必须从 Rule 1 顺序执行到 Rule 6，不可跳步：品目与注释优先 → 不完整/混合物品 → Rule 3 具体列名/基本特征/从后归类 → 最相类似 → 包装容器 → 子目逐级确定）；（3）**U.S. CBP CROSS** 历史海关裁定数据库（含有效裁定与已被撤销的失效裁定，要求 Agent 自行甄别时效与语境）。
- **输出空间 $\mathcal{Y}$**：唯一合法的 **10 位数字编码**（前 2 位 Chapter 章、前 4 位 Heading 品目、前 6 位 Sub-heading 子目、后 4 位 Country-specific 国别统计细目；图中掌机示例为 `9504904000`）。

![Figure 3 编号红框标注](images/annotated/fig3-annotation-pipeline-boxes.png)

*Figure 3（ACL 2026 p.5，编号红框标注版；[原图](images/fig3-annotation-pipeline.png)）：弃用众包、由 26 名资深关务专家执行的六步标注与双重质量验证流水线。*

- **`[1]` Steps 1–2 商品采集与结构化抽取（§4.1）**：按真实电商销量与类目分布抽样，通过语义冗余过滤剔除「同一平台类目 + 同一 HSCode」的重复样本（确保 **`72.73%`** 的编码在全集仅出现 1 次，覆盖长尾而非刻意堆砌偏题）；专家浏览商品原网页提取文本与视觉特征并保留真实噪声。
- **`[2]` Step 3 CROSS 先例检索与迭代修正**：专家查询 U.S. CROSS 裁定库；若找到相似有效案例则送 eWTP 校验，否则返回 Step 2 调整核心属性关键词并 `Repeat x N`。
- **`[3]` Steps 4–5 决策规则执行与官方系统校验**：对无现成裁定的商品，按 **Rule 1–6** 手工逐级推演 **HTSUS** 税则树（并引用排除条款与注释），最终输入官方 **eWTP** 门户核验编码合法性与有效状态（避免输出已废止编码）。
- **`[4]` Step 6 双盲背靠背标注与四级复核**：每件商品由**两名专家独立完成 Steps 1–5**；编码一致直接录用（`Agreed → Answer`），不一致则交第三名高级关务专家仲裁（若仍无共识则直接丢弃 `Discard`）。此外，第四名未参与初标的资深专家随机重标 **`10%`** 样本，分歧率仅 **`2%`**。

**数据集统计与样本量收敛证明（App. B–C, Tables 7–9, Fig 6）**：全集 **632** 个商品横跨 **32** 个一级平台类目（最大类为 `Jewelry & Accessories` 106/17%、`Home & Garden` 83/13%，长尾类包含 `Phones & Telecom`、`Security & Protection` 各 2/0%）、**27** 个 HS 章（共 `151` 个 4 位品目、`268` 个 6 位子目、`322` 个 8 位编码、`352` 个独立 10 位编码）。为证明 632 样本的统计效能，`Table 9` 给出 `N = 200 → 632` 的 Bootstrap 95% 置信区间宽度收敛分析：从 600 扩到 632 时，`SmolAgents (VLM)` CI 宽度仅再降 `0.21%`（至 `7.78%`，`[42.9, 50.7]`），`AWorld` 降 `0.17%`（`7.68%`），`WebSailor` 降 `0.08%`（`7.46%`），优于 `GAIA` 文献报道的 `±8.2%–8.7%`；同时全人工标注均价 **`$1.38/样本`**（`$34.6/h`），相比 `GPT-5` API 单题推理成本（LLM `$0.11`、VLM `$0.23`）存在 `6x–12x` 的成本与精度权衡。

---

## 2. 主实验结果：跨层级崩塌、开源 Agent 优势与 Test-Time Scaling 失效（§5–6, App. E.1 & E.3 & G, Table 1, Fig 4）

![Table 1 编号红框标注](images/annotated/table1-main-results-boxes.png)

*Table 1（ACL 2026 p.6，编号红框标注版；[原表](images/table1-main-results.png)）：12 组独立 LLM/VLM 与 7 组基于 GPT-5 的开源 Agent 系统在 HSCodeComp 2/4/6/8/10 位精确匹配准确率（%）对比。*

- **`[1]` 独立 LLM/VLM 随层深急剧坍塌**：不接外部检索与税则工具时，多数强基座在前 2 位 Chapter 都能拿 `75%–83%`（`GPT-5 LLM 82.59%`、`Gemini-2.5-PRO VLM 82.28%`），但 6 位起急速滑坡，到了 10 位国别编码全线溃败：`GPT-5 VLM` 仅 **`29.27%`**（LLM `28.96%`），`Gemini-2.5-PRO` `24.21%`（LLM `23.42%`），`GPT-4o` `18.51%`，`Kimi-K2` `12.18%`，`Claude Sonnet 4` 仅 `11.23%–11.87%`，`DeepSeek-R1` `6.65%`，`Qwen-Max` `3.80%`，而强推理小模型 `O3-mini` 仅 **`1.27%`**。
- **`[2]` 开源工具增强 Agent 显着拉开中后段差距（4–8 位）**：统一替换为 `GPT-5` 底座并接入标准化 Google 搜索、CROSS 裁定与 HTSUS 税则检索工具后，所有主流框架 4/6/8 位准确率普遍跃升（如 `SmolAgents VLM` 4 位 `72.06%`、6 位 `62.38%`、8 位 `52.38%`）；`Table 10` 的逐层**条件准确率**（给定前几级正确时下一级的准确率）进一步印证瓶颈所在——各基线平均在 2→4 位（`75.16%`）与 4→6 位（`64.78%`）仍较稳，但从 6 位跳到 10 位国别细目骤降至 **`35.32%`**（`GPT-5 VLM` 仅 `48.81%`，`SmolAgents VLM` 为 `75.07%`）。
- **`[3]` 10 位终局得分与横向补充结论**：
  - **框架排序（Table 1）**：`SmolAgents (VLM)` 以 **`46.83%`** 居首，`SmolAgents (LLM)` `42.72%` 次之，`Aworld` 与 `Agentorchestra` 并列 `41.30%`，`OWL` `37.34%`，高推理型 `WebSailor` 反倒仅 `35.44%`，`Cognitive Kernel` `26.42%`。
  - **开源 vs 商业闭源（Table 2, p.6）**：在代表性子集上，开源 `SmolAgents` 与 `AWorld`（均 **`42.86%`**）反超商业系统 `Gemini Deep Researcher`（`40.81%`）、`Manus`（`30.61%`）与 `Grok DeepSearch`（`26.53%`），因后者在长研究循环中常过早锁定假设或漏掉关键参数。
  - **底座不可替代性与平坦 SFT 失败（Tables 3 & 12, App. G）**：在 `SmolAgents` 下将底座从 `GPT-5`（`42.72%`）换为 `Gemini-2.5-Pro`（`34.49%`）、`Claude 4 Sonnet`（`33.70%`）或 `Qwen-Max`（`17.43%`）依次暴跌 `-8.23 / -9.02 / -25.29 pp`（跨 4 个框架均是 GPT-5 领先 Gemini-2.5-Pro `4–12 pp`）；同时 `App. G` 验证了**平坦有监督微调完全不可行**：将 `Qwen3-8B` 在 `175,000` 条历史海关裁定上微调直接预测 10 位编码，10 位准确率仅为 **`0.16%`**。

![Figure 4: Test-time scaling analysis](images/fig4-test-time-scaling.png)

*Figure 4（ACL 2026 p.7，[原图](images/fig4-test-time-scaling.png)）：`SmolAgents (GPT-5)` 在 `Voting@K`（$K \in \{1, 2, 4, 8, 16\}$）下的 2/4/6/10 位准确率曲线。*

**Test-Time Scaling 失效（§6.4）**：无论是把 `SmolAgent (GPT-5)` 的多次独立采样投票从 $K=1$ 扩到 $K=16$（`Fig 4` 四条层级曲线几乎全平，10 位稳定在约 `43%–45%` 区间未见持续攀升），还是在 `SmolAgent (GPT-5)` 中嵌入显式 **Self-Reflection** 自我检视与修正模块（准确率反而从 `42.72%` 微降至 **`42.57%`**），两条常规推理期扩展路径均未能改善层次规则应用的准确性——根本原因在于模型出错往往源于“稳定的系统性误解或幻觉”，而非随机噪声。

---

## 3. 机制剖析：Overthinking 漂移、规则注入负增益与视觉干扰悖论（§7.1–7.2, App. E.2 & E.4–E.5, Tables 4–6 & 11）

论文在 `§7.1–7.2` 与 `Appendix E` 通过一组设计极紧凑的受控消融，打破了当前 Agent 领域的四条默认直觉（均以 `GPT-5` 为核心对照）：

| 消融实验维度（来源） | 对照设定（Baseline） | 干预设定（Ablated / Modified） | 10 位准确率变化 | 核心机理洞察 |
|---|---|---|---|---|
| **降低思考深度**（Table 4, p.7） | `WebSailor (Overthink)` | `Medium` → `No-Think`（直接调工具） | `35.44% → 37.34% →` **`40.82%`（`+5.38`）** | 强规则任务中脱离工具反馈的长推理诱发 **Reasoning Drift**，少想直查更接近 `SmolAgents (42.72%)` |
| **注入专家决策规则**（Table 5 & 11） | `SmolAgents VLM (w/o DR)` | 加入 6 条专家书面规则 `w/ DR` | `46.83% →` **`43.83%`（`-3.00`）** | 文本规则引发信息过载与机械字面套用（`WebSailor` 亦 `35.44% → 35.34%`） |
| **剥离官方税则表**（Table 11 & §7.2） | `SmolAgents VLM (w/ Tariff)` | 移除 HTSUS 层次税则检索 `w/o Tariff` | `46.83% →` **`36.73%`（`-10.10`）** | 最大跌分源，证伪“靠开放搜索/内化记忆即可替代税则” |
| **剥离 CROSS 裁定库**（Table 11 & §7.2） | `SmolAgents VLM (w/ CROSS)` | 移除历史裁定库 `w/o CROSS` | `46.83% →` **`46.53%`（`-0.30`）** | 历史裁定仅在局部边界歧义中起辅助参考（注：`App. E.2` 口径有分歧） |
| **加入商品图像**（Table 6, p.8） | `SmolAgents GPT-5 / Claude 4 / GPT-4o` | 启用视觉输入 `w/ Image` | `42.72% → 46.83%`（**`+4.11`**） / `Claude +0.95` / `4o +0.28` | 补充文本缺失的材质表面、总成完整性（有无刀片）与工艺线索（`Table 15`） |
| **接入原始网页访问**（App. E.4, p.15） | `SmolAgents LLM (默认关网页)` | 开放实时浏览电商原网页 | `42.72% →` **`42.09%`（`-0.63`）** | 电商页面促销与营销文本淹没关键规格属性，故默认禁用 |

重点机制解读：
1. **Overthinking 与 Reasoning Drift（§7.1, Figs 18–19）**：`WebSailor` 在没有税则条目即时锚定时，往往在第一步先用内化先验“自信推理”出一个看似合理的 10 位码再去搜证据（如 `Fig 18` 把男装纯涤纶 T 恤凭常识硬套女装编码 `6109.90.1050`，`Fig 19` 把工业高压喷漆枪误锁为活塞泵喷雾器 `8424.20.1000`）；强制 `No-Think` 跳过漫长内部独白、优先用工具核验后，正确率即刻回升 `+5.38 pp`。
2. **天真规则注入负增益（§7.2 & App. H Fig 13）**：直接把专家 Rule 1–6 贴给 Agent 后，反而出现机械照搬规则条文的副作用。例如 `App. H` 中的 GPS 宠物电子围栏项圈：加入规则版机械引用 `Rule 1` 字面“含 GPS 接收器”与相似裁定（反而把功能实质“宠物驯导电子围栏”与导航设备混淆），导致比无规则提示直觉判断降分 `3.00 pp`。
3. **视觉编码器“干扰现象（Interference Phenomenon）”（App. E.5, p.15）**：虽然 `SmolAgents + GPT-5` 开图像大涨 `+4.11 pp`（在 `Table 15` 中能凭图纠正人造丝/真丝花材、识别无刀片铝制手柄配件、区分串珠镂空包面而非塑料片材），但对比裸 `GPT-5` 纯文本与多模态一致率时发现：图像固然救回了 **`6.42%`** 文本错题，却同步在 **`6.17%`** 原本文本能做对的样本上引入了误导性视觉噪声（`28.96% → 29.27%` 几乎抵消），表明通用视觉编码器在工业材质纹理与微细结构识别上仍是短板。

---

## 4. 错误分类学、工具收益瀑布图与 32 类长尾难度分布（§7.3–7.4, App. F & H–K, Figs 5 & 8–9）

![Figure 8 & Figure 9: Waterfall and hallucination ratio](images/fig8-9-error-waterfall.png)

*Figure 8 & Figure 9（ACL 2026 p.15, Appendix F，[原图](images/fig8-9-error-waterfall.png)）：`GPT-5` 裸模到 `SmolAgents (GPT-5 LLM)` 的逐错因修正瀑布图（上）及过时编码/幻觉占比对照（下）。*

- **工具编排到底修好了什么（App. F, Figs 8–9）**：从 `GPT-5 (LLM)` 的 `183` 题正确升至 `SmolAgents (LLM)` 的 `270` 题正确，工具访问主要消除了三类误差：**修正事实错误 `+55`**、**修正过时编码 `+30`**（`GPT-5` 过时错误 `104` 题占 `16%` → `SmolAgents` 降至 `34` 题占 `5%`）、**修正规则/编码幻觉 `+28`**（`GPT-5` 幻觉 `93` 题占 `14%` → `SmolAgents` 降至 `10` 题占 `1%`），代价是新引入 `23` 个事实误判与 `2` 个过时错误。
- **六大典型失败模式（§7.3 & App. H, Figs 13–20, Tables 13–15）**：
  - **感知与落地失败**：① **信息误处理（Information Misprocessing）**——被标题营销词（如 `"INS style"`、`"Aesthetic"`）带偏，忽略核心材质字段 `Material: PVC`，将塑料贴纸错分入第 49 章印刷品（`Fig 15`）；② **领域知识缺失（Lack of Domain Knowledge）**——混淆化学本体（将硅胶手套错当橡胶第 40 章而非塑料第 39 章，甚至输出已废止编码 `4015.19.1010`，`Fig 16`）。
  - **推理与规划失败**：③ **过早决策（Premature Decisions）**——首轮搜索词直接写死错误品目（见“相机包”即锁死皮革箱包 `4202` 而忽略 `PU` 材质应属塑料第 39 章，`Fig 14`）；④ **规则优先级错配（Wrong Rule Application）**——见手环外观即归入第 71 章仿首饰，忽视“2 型糖尿病医疗警示（Function Over Form）”排他优先权（`Fig 17`）；⑤ **推理幻觉（Reasoning Hallucination）**——`Grok DeepSearch` 凭空捏造叉车安全笼带有自主机械旋转机构（`Table 13`）。
  - **反思失败**：⑥ **非必要错误自纠（Unnecessary Self-Correction）**——`Gemini Deep Research` 在交叉分析阶段过度纠结“零部件 vs 配件”语义微差，将本来正确的结论改错（`Table 13`）。

![Figure 5: Per-category CID and APD](images/fig5-category-cid-apd.png)

*Figure 5（ACL 2026 p.9，[原图](images/fig5-category-cid-apd.png)）：32 个一级电商类目上的全基线共错率（左 CID）与平均 10 位准确率（右 APD），左小蓝条为该类目在数据集中的占比。*

- **长尾类目失分极重、大类亦远未饱和（§7.4, Fig 5）**：
  - 左侧 **CID** 显示，所有模型全部做错的硬骨头高度集中在低频、描述非标的长尾类目：`Novelty & Special Use`（占比 `1.3%`）全败率高达 **`75%`**，`Men's Clothing`（`2.2%`）达 `71%`，`Sports Shoes, Cloth & Acc`（`1.4%`）`67%`，`Elec Comp & Supp`（`1.3%`）`62%`，`Mother & Kids`（`0.8%`）`60%`。
  - 右侧 **APD** 显示，32 个类目中除 `Hair Ext & Wigs` 平均达 `47%` 外，其余 **31 个类目平均分全部低于 `25%`**——即便占比最大的主干类目 `Jewelry & Acc`（占比 `16.8%`）与 `Home & Garden`（`13.1%`）平均仅 **`18%`**，`Tools`（`6.2%`）仅 `12%`，排除了“仅靠少数偏难怪题拉低总分”的质疑。

---

## 局限性与审视

结合原文 `§Limitation`（p.9）与通读全篇 32 页的交叉核验，指出以下边界与若干文本/数字瑕疵：

1. **原文已披露的三重结构边界（§Limitation, p.9）**：① **时效锚定**（仅静态锚定单一时间截点税则，不测跨年度税率/税则修订的动态适应能力）；② **规模与成本权衡**（因依赖 `$34.6/h` 专业关务团队，总量定在 632 条而非数千条，虽 CI 收敛但未穷尽国际贸易极端长尾）；③ **单司法辖区英文约束**（8–10 位编码仅限美国 HTSUS 体系，尚未覆盖欧盟 TARIC、中国海关等跨法域或多语种规则迁移）。
2. **多处跨页/跨图表数字与文本矛盾（独立核验实证）**：
   - **时间基准自相矛盾**：正文 `§Limitation`（p.9）写明真值锚定于 **June 30, 2025**，而 `Appendix G`（p.16）却写为 **June 30, 2024**。
   - **样本分母隐性缩水与未披露子集大小**：按 `N=632` 核算，`GPT-5 (LLM)` `183/632 = 28.96%`、`GPT-5 (VLM)` `185/632 = 29.27%`、`SmolAgents (LLM)` `270/632 = 42.72%` 均精确吻合；但榜首 **`SmolAgents (VLM)`** 在 `Table 1` 的五个百分比（`82.06 / 72.06 / 62.38 / 52.38 / 46.83`）严格对应分母 **`N = 630`**（`517 / 454 / 393 / 330 / 295 ÷ 630`），说明有 2 条样本可能因图像缺失或调用失败被悄然剔除；同样 `Table 2` 商业系统“代表性子集”的所有得分（`40.81 / 26.53 / 30.61 / 42.86`）对应 **`N = 49`**（如 `20/49, 13/49, 15/49, 21/49`），全文未披露子集样本数及抽样方式。
   - **正文/附录/图表的文字与算术不一致**：① `Fig 1` 右柱将 `WebSailor (GPT-5)` 标为 **`34.0%`**，而 `Table 1` 与 `Table 4` 均为 **`35.44%`**（同时 `Fig 1` 左侧保留了 `Progrssively`、`MedBroseComp`、`logical depdencies` 拼写笔误）；② `§6.3`（p.7）正文将 `Table 3` 中的 `Claude 4 Sonnet` 错写为 `Claude 3.5 Sonnet`；③ `§7.2` 与 `Table 11` 显示移除 `CROSS` 知识库仅降 `-0.30 pp`（`46.83% → 46.53%`），但 `App. E.2`（p.14）正文却写成 **`4.61%`** 降幅；④ `Fig 8` 瀑布图逐项加减 **`183 + 55 + 30 + 28 - 23 - 2 = 271`**，但最终深蓝柱印为 **`270`**（且正文中遗留了旧稿名 `HSCODBENCH`）；⑤ `App. H Fig 13`（p.22）顶部对照框写 `Ground-truth HSCode: 8526910040`、`without rules: Correctly predicted 8526910040`、`with rules: Incorrectly classified as 8543709860`，但紧接其下的失败分析及 p.20 正文恰恰相反——明确指出“有规则版误套字面归入 `8526`，无规则版正确识别功能归入 `8543`”，顶部正误编码正好标反；⑥ 摘要与 `§5` 称评测 14 个基座/共 23 个系统（`§5` 点名了 `Nemotron-32B`、`Table 10` 出现了 `DeepSeek-V3`），但 `Table 1 + Table 2` 实际共列 `12 + 7 + 3 = 22` 行，且 `Table 10` 的 `Average` 行（2 位 `73.80%`）低于所列 12 行均值（`79.69%`），疑系混入未展出的弱模型统计。
3. **开源数据脱敏与主文多模态配置的可复现落差**：虽然论文将 `SmolAgents (VLM)` 列为榜首配置且 `App. E.5` 围绕商品图片做深入分析，但核对官方 GitHub 仓 `HSCodeComp/README.md` 免责声明可知，公开发布版本出于版权与合规考虑**已移除商品图片与原 URL**（`remove the product image and url in the HSCodeComp`），外部研究者仅凭开源数据可直接复现文本流（`LLM-Only` / `SmolAgents LLM 42.72%`），而无法完整复现论文中最高分的 `VLM` 视觉管线（`46.83%`）。

---

## BibTeX

```bibtex
@inproceedings{lan-etal-2026-hscodecomp,
    title = "{HSC}ode{C}omp: A Realistic and Expert-level Agent Benchmark for Hierarchical Rule Application",
    author = "Lan, Tian  and
      Yang, Yiqian  and
      Jia, Qianghuai  and
      Zhu, Li  and
      Jiang, Hui  and
      Zhu, Hang  and
      Luo, Weihua  and
      Wang, Longyue",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.937/",
    doi = "10.18653/v1/2026.acl-long.937",
    pages = "20458--20489",
    ISBN = "979-8-89176-390-6"
}
```
