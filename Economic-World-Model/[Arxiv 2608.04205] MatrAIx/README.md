# MatrAIx: Simulating the World with 8.3 Billion Persona Agents

- **论文**: MatrAIx: Simulating the World with 8.3 Billion Persona Agents
- **作者**: Xiaomin Li†（Harvard）, Yuexing Hao†（MIT）领衔，共 93 位作者；顾问委员会包括 Paul Pu Liang, Mitchell Gordon, Yilun Du, Marinka Zitnik, James Zou, Prasanna Tambe, Philip Torr, Emily Fox, Asu Ozdaglar, Dawn Song
- **机构**: Harvard University、MIT、Stanford University、UC Berkeley、University of Oxford、Wharton 等 39 所高校
- **发表**: arXiv 预印本（2026-08-04）
- **类型**: 系统论文 / 基础设施论文（Simulated-User Evaluation Infrastructure）
- **arXiv**: [arXiv:2608.04205](https://arxiv.org/abs/2608.04205)
- **项目页 / 代码 / 数据**: [matraix.ai](https://matraix.ai) | [GitHub: MatrAIx-ai/MatrAIx-Persona-8B](https://github.com/MatrAIx-ai/MatrAIx-Persona-8B) | [HF: MatrAIx2026/MatrAIx_Persona_1M](https://huggingface.co/datasets/MatrAIx2026/MatrAIx_Persona_1M)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2608.04205`）

## 一句话总结

面向 AI 系统与数字产品的**人群规模模拟用户评测基础设施**：用 1,290 维统一分类 Schema 建出 83 亿条（开源 100 万条，含 ~60 万真人锚定 + 40 万 DAG 合成）Persona 人口库，在 Survey / AI Chatbot / Web / App 四类真实环境与 1,010 个任务上跑通 18,189 次端到端试验，同时在附录中极其坦诚地暴露了**跨模型产品结论剧烈漂移（极差最高 71.3 pp）与配对一致率 Cohen's $\kappa \approx 0$** 的硬瓶颈。

## 核心架构与红框图解

![Figure 1 编号红框图解](images/annotated/fig1-overview-boxes.png)
*Figure 1（原文 p.3）：MatrAIx 端到端框架总览——左栏 [1] 构建 Persona 8B 人口库，中栏 [2][4] 按需采样并经 Playground 执行、收集遥测与输出双层报告，右栏 [3] 提供四大交互环境与 1,010 个产品任务。*

- **[1] 双源人口构建 → Persona 8B（§3, Table 1–2, Figure 4–5）**：所有主体共享 **1,290 维分类 Schema**（Background 238 / Psychology 210 / Capability 331 / Behavior & Interaction 124 / Lifestyle 387）。合成路径按 1,308 节点、6,999 条有向边的 DAG 拓扑前向采样，公式 $p_\theta(X_i=v \mid x_{\text{Pa}(i)}) \propto \pi_i(v)\, r_i(v; x_{\text{Pa}(i)})\, m_i(v; x_{\text{Pa}(i)})$ 把软相关性调整 $r_i$ 与硬兼容性掩码 $m_i \in \{0,1\}$ 显式解耦；真人路径从 Wikipedia（323,438）、Stack Overflow（113,120）、Amazon Reviews（97,915）、GSS（63,532）、PRISM（1,487）与志愿者调查（355）抽取 599,847 条记录，加 40 万条按年龄/地区/性别/城乡四边际校准的合成记录构成公开的 **Persona 1M（999,847 条）**。
- **[2] 按需采样与并行运行时（§4.1, §4.3, Figure 8）**：每次评测将试验形式化为 $\tau = \langle \pi, \theta, \alpha, \mu, \sigma \rangle$（Persona、任务、接口、模型、随机种子），**各 trial 之间完全无共享状态、天然并行**；每个 trial 独立运行，不构成多智能体交互世界。
- **[3] 四大交互环境 × 1,010 任务库（§4.2, §5, Table 3）**：覆盖 **Survey（621）**、**AI Chatbot（371）**、**Web（12）** 与 **App（6，Linux/macOS/iOS 真实应用）**，以 Commerce（207）、Healthcare（168）、Finance（161）、Software（156）为四大锚点领域并覆盖 25+ 其他领域。
- **[4] 共享遥测、任务验收与双层报告（§4.3, §5.2）**：严格区分「程序化验收（产品状态/约束）」「LLM/人工裁决」「个体轨迹证据」与「子群体/总体统计」，并强制记录 persona 模型与随机种子以保证可复现。

![Figure 4 Persona 8B 三层分类法](images/fig4-persona-taxonomy.png)
*Figure 4（原文 p.24）：Persona 8B 完整三层分类树（5 大组 → 16 子组 → 55 细类，总计 1,290 个分类属性）。*

![Figure 5 全量 Persona DAG](images/fig5-persona-dag.png)
*Figure 5（原文 p.27）：1,308 节点与 6,999 条有向边构成的 Persona 依赖图，左侧为人口统计与底层潜在节点，向右逐层条件采样专业、习惯与开发者行为属性。*

![Figure 8 MatrAIx Playground 交互流程](images/fig8-playground.png)
*Figure 8（原文 p.34）：MatrAIx Playground 五步工作流——人口浏览与筛选、研究配置、实时交互与评分、群体统计与逐条可审计响应表。*

## 关键实验与验证结果（§6 & Appendix G–J）

在 8 个代表任务（四环境各 2 个）上用 **GPT 5.5、Claude Opus 4.8、Claude Haiku 4.5** 共跑 **18,189 次试验**（Survey/Chat/Web 约每模型 1,000 人；App 因真机成本高为 24 和 20 人），外加 400 次受控行为一致性探针与 1,000 条真人抽取质量评审：

![Figure 2 饮食规划聊天案例](images/fig2-meal-planning.png)
*Figure 2（原文 p.10）：Meal-planning 聊天任务（每模型 1,000 人，均值 7.1 轮）及 82 个维度与依从概率的 Cramér's $V$ 关联分布——空巢群体与转行群体虽呈 66% vs 46% 表面差异，但经 Benjamini–Hochberg 矫正后无一显著（最佳 $q = 0.51$）。*

![Figure 3 受控行为一致性探针](images/fig3-adherence.png)
*Figure 3（原文 p.11）：10 项风格/代码属性 × 4 环境 × 正反极各 5 人（共 400 次试验，Opus 4.8 扮演 + Opus 4.8 裁判）的受控依从率：总体 **91.5%（366/400）**，其中 Survey 96%、Web 95%、Chat 92%、OS-App 83%（仅 6/10 强通过）。*

![Table 12 & Table 13 跨模型产品结论剧烈漂移](images/table12-13-drift.png)
*Table 12 & 13（原文 p.40）：在**完全相同的模拟人群**上切换驱动模型，产品级结论剧烈漂移——例如 Candy Land 提价犹豫率在 GPT 5.5 为 **98.3%**、Opus 4.8 仅 **27.0%**、Haiku 4.5 为 **83.3%**（极差 71.3 pp）；Notion 选付费版在三模型间横跨 **23.2%–93.9%**。*

### 必须盯紧的附录“实话”（Appendix H–M）

| 验证维度 | 实测核心数字 | 关键含义 |
| --- | --- | --- |
| **跨模型子群体排序（Table 14）** | 8 任务中仅 **OpenBB `trust_level`** 1 项在三模型全显著且排序一致（$\rho = +1.00$）；22 对比较中位数 $\rho = +0.29$ | 只有当任务给某个属性留出明确行为通道时，跨模型子群体效应才稳定 |
| **跨模型个体一致率（Table 15）** | 88 个可对齐字段上三模型两两中位数 **Cohen's $\kappa = 0.000 / 0.000 / +0.001$**；自报年龄段匹配率（随机 16.7%）：**GPT 16.3% / Opus 16.9%（等同随机）** vs Haiku 100% | 同一个 Persona 换一个大模型来演，个体层面几乎得出不同答案 |
| **行为一致性换模型掉分（Table 16）** | 同一 400 试验换 **GPT-5.6-sol** 跌至 **79.2%（317/400）**（Web 仅 68%，`cog-verbosity` 正向全为 0/5）；Opus 4.8 在 OS-App「不礼貌」负向亦为 **0/5** | 软风格指令极易被模型自身简洁/礼貌对齐先验压制 |
| **真人抽取质量（Table 19–20）** | 6 名人类评委评 100 人子集均值 **4.135/5**（人-人 1 分内一致 97.2%）；Claude / GPT 裁判与人类均值 1 分内一致率 **93.8% / 79.2%** | 真人资料结构化抽取质量过关，可作为人口初始化语料 |
| **与多智能体世界的界限（Table 21）** | 原文明写：**persistent multi-agent social worlds 是 MatrAIx 的明确非目标（deliberate non-goal）** | 定位是“单用户 × 固定产品”评测底座，不做主体间博弈与市场出清 |

## 对我们的用处

- **人口初始化直接可复用**：开源的 **Persona 1M**（含 599,847 条多源真人锚定记录）+ **DAG 软硬解耦采样**（$\pi_i \cdot r_i \cdot m_i$），可以直接作为 Economic World Model 底层异质人群初始化底座，替代纯 Prompt 拍脑袋人设。
- **EWM 评测方法论的强警示**：Table 12–16 与 Appendix M 提供了极强文献证据——做模拟用户/经济主体研究时必须**多基座模型交叉复核**、**报告 $\kappa$ 与子群体排序 $\rho$**、避免演用户和被测系统共用同一基座带来的**自偏好混杂（self-preference bias）**。
- **差异化切入点清晰**：MatrAIx 主动放弃了“主体间交互、预算约束与市场反馈”，正好与 EWM 的“会反击的经济世界（L4–L6）”形成互补而非直接撞车。

## BibTeX

```bibtex
@article{li2026matraix,
  title={MatrAIx: Simulating the World with 8.3 Billion Persona Agents},
  author={Li, Xiaomin and Hao, Yuexing and Hou, Jianheng and Huang, Jintao and Wen, Qianfeng and Huang, Shirley and Liu, Yifan and Liu, Xiaoyi and Fan, Yilan and Wang, Yijun and others},
  journal={arXiv preprint arXiv:2608.04205},
  year={2026}
}
```

> 已完成通读与红框图解（含 Figure 1–5、Figure 8 与关键附录表 12–16/19–21 核验），未做逐节原文批读。
