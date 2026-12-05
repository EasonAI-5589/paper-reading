# ATLAS-Finance: Benchmarking AI Agents in Realistic Banking Environments

| 元信息 | |
|---|---|
| **标题** | ATLAS-Finance: Benchmarking AI Agents in Realistic Banking Environments |
| **作者** | Elaine Lau, Antoine Pangas, Alexandre Finot, Collin Schweiker, Amir Bouzidi, Hui Wen Goh, Andrew Peter Martin, Jonas Mueller |
| **机构** | Handshake AI |
| **发表** | arXiv 预印本（v1 2026-11-17，25 页，cs.AI） |
| **arXiv** | [arXiv:2611.22085](https://arxiv.org/abs/2611.22085) |
| **代码 / 数据** | [Handshake-AI-Research/ATLAS-Finance](https://github.com/Handshake-AI-Research/ATLAS-Finance) · [HF Dataset](https://huggingface.co/datasets/handshake-ai-research/ATLAS-Finance)（任务、Rubric 与评测代码公开；另维护私有题榜） |
| **类型** | 基准论文（模拟投行工作区里的端到端财务建模长程任务） |
| **Zotero** | 待补录（2026-12-06 阅读时本机 Zotero 未启动，`Connection refused`；之后 `zot.py add-arxiv 2611.22085`） |

> **当前深度**：全文通读 + 原文图表截图精讲（2026-12-06 读 v1 全文 25 页，含 Appendix A 环境构建、B 评测协议与评分稳健性、C 失败归因样例、D 任务与裁判 Prompt 全文、E 银行家付费意愿调研）。图表直接从 arXiv 官方 PDF 截取（本机无 MinerU token，未生成 `full.md`）。

## 一句话总结

**ATLAS-Finance** 把 100 道由投行从业者（最高 VP 级）按真实交易改编的财务建模任务（人工需 15–30 小时）放进 13 家模拟投行的工作区：任务提示只给一句高层目标，具体要求、输入数据和中途更正散落在 Outlook、Slack、Google Drive、Google Calendar、OneNote 里（每家平均约 1,360 封邮件、176 份文件），Agent 要自己找全、分清哪条指令优先，再交付带活公式的 Excel 并按规定发邮件提交。全基准 14,280 条专家二元 Rubric（单题中位 124.5 条），用 `Gandalf` 裁判（`Gemini 3.8 Flash`，与专家一致率 93.6%，κ=0.872）打分。统一用 OpenCode 测 11 个模型：**最强的 Claude Opus 5 `Pass@1` 只有 10.7%**（Rubric 均分 71.7%），其余 8 个模型 ≤4.7%。把信息一次性给全（Upfront）能涨 +7.5 到 +11.8 分；失败根因里**金融逻辑错误占 53.8%**；案例显示 Agent 会把同一个错误假设同时写进 Python 影子模型和 Excel，13/13 自检全过，Rubric 关键门槛却拿 0 分。

## 核心贡献

1. **真实工作区里的投行长程建模任务（Sec 3.1–3.3，Figure 1–2，Table 1–2）**：100 题覆盖 6 类工作流（M&A 32%、LBO 19%、经营/估值 17%、项目融资 15%、信贷/结构化 13%、经营模型重建 4%）。13 个模拟企业环境由专家写定任务相关事实，背景邮件和聊天由多智能体模拟（Concordia game-master 式协调器）生成，并用确定性闸门拦截“生成内容在被评交易上引入新数字”的泄题。
2. **高分辨率 Rubric 与“全关键项 + 零罚分”的通过标准（Sec 3.5–3.6，Figure 3，Appendix B.3–B.4）**：14,280 条二元标准（96.3% 正向、3.7% 罚分，权重 1–10，权重 >5 为关键项），按 section 设门槛；只有满足全部关键项且不触发任何罚分才算 Pass。裁判一致性、换权重敏感性都做了验证。
3. **11 模型评测 + 环境难度对照 + 根因归因（Sec 4–5，Figure 4–5，Table 3–7）**：给出 Pass@1/Pass@3/均分、分工作流成绩、Upfront vs Workplace 对照、六类失败根因分布，以及“自检强化错误”的单轨迹案例。

## 对我们的用处

- **长程专业任务基准的评分设计**：section gate + 关键项 + 罚分的三层结构，再配“换权重后排名是否稳定”（Table A2：Kendall τ ≥ 0.96、名次最多变 1 位）这类稳健性表，可以直接借来论证自家 Rubric 不是拍脑袋定权重。
- **把“找信息难”和“做分析难”拆开的对照法**：Upfront vs Workplace 配对、按环境聚类的 bootstrap 置信区间（Table 5），是衡量环境复杂度本身贡献多少难度的干净做法；也提醒我们，信息给全后均分仍只有约 80%，金融建模本身才是更大的瓶颈。
- **自检不等于正确**：Figure 5 的 Python 影子模型与 Excel 同错、互相印证通过的案例，适合当“Agent 自建校验需要独立信息源”这一论点的实证；Harbor 打包 + 独立裁判环境的工程形态，也和我们做金融/经济类长程 Agent 评测的方向一致。

---

## ATLAS-Finance：论文大纲

- **论文**：ATLAS-Finance: Benchmarking AI Agents in Realistic Banking Environments（arXiv, 2026-11-17；Handshake AI）
- **类型**：基准论文
- **创新点**：把投行财务建模任务的要求“藏”进逼真的多应用工作区（邮件、聊天、网盘、日历、笔记 + 运行中更正），用中位 124.5 条的专家 Rubric 和“全关键项 + 零罚分”标准评 Excel 交付物；前沿模型最高 `Pass@1` 只有 10.7%。

### Abstract

- **背景**：专业工作的任务指令往往欠指定，相关信息散落在各种办公应用里，还可能互相冲突或随时间变化。
- **问题**：前沿 Agent 在这种环境里能不能完成有经济价值的工作？
- **做法**：构建 100 道端到端投行任务、13 家模拟公司；Agent 要搜邮件、聊天、日历、笔记和文件来确认需求、收集信息、处理冲突与更新，再搭复杂财务模型；任务由有经验的银行家按真实交易改编，人工需 15–30 小时；用专家写的 Rubric（中位 124.5 条）从金融逻辑与结果、表格搭建、完整度、格式四方面评分。
- **结果**：
  - 当前 Agent 能完成相当一部分工作，但很少交出正确的交付物；
  - 最强的 Claude Opus 与 Fable 通过率都不到 11%。
- **结论**：原文摘要无单独结论句。

### Introduction（Sec 1）

- **背景**：Agent 在职场接到的任务常常不含全部所需信息，缺的细节可能在共享文件、早先邮件或之后的更正里。已有工作研究过“识别歧义”和“找出缺什么信息”，但没测“能否在工作环境里找到并用对”。
- **问题**：以投行为例，任务可能依赖共享表里的财务输入、多封邮件里的建模指示、交易频道里后来的一条更正，而派活时一条都没提。用了过期预测或理解错一个假设，整个模型都会错，即使每个公式都写对。
- **已有不足**：多职业 Agent 基准（Agents' Last Exam、APEX-Agents）覆盖面广但不深；本文选择在投行这一个高价值职业上做深，任务更有代表性、环境更逼真、评分更细。
- **本文思路**：让 Agent 扮演在做交易的分析师，用 Outlook、Slack、Google Drive、Google Calendar、OneNote 找任务细节和输入（Figure 1），交付后用 14,000 多条二元 Rubric 评分。
- **贡献**：
  - 公开基准代码、任务数据和评分 Rubric，另维护一个私有题目的排行榜；
  - 调研 43 位参与采购 AI 工具的资深银行家（Appendix E），不少人愿为能通过 99% 此类任务的 AI 每席位每年付 25 万美元以上。

![Figure 1: Project Helios 任务全流程示例](images/fig1-helios-walkthrough.png)

*Figure 1（原文 p.3）：示例任务 Project Helios 的 8 步走查，上排 1–4、下排 5–8，每格是一个应用里的真实片段。关键信息：提示只指向收件箱，答案要靠跨应用拼起来，后来的邮件会覆盖早先的数字。*

按原图自带的 8 个编号讲（原图已有编号，未再叠红框，以免撞号）：

- **①** 任务提示只有一句：你是 Kestrel Partners 的 associate Priya Nair，搭 Project Helios 500 MW 风电项目融资模型，“从收件箱开始，数据包和 VP 的简报里有你需要的一切”——**指向收件箱而不是答案**。
- **②** VP 邮件规定交付物：8 张 sheet，全部从 `Input_Sheet` 活链接，“任何地方都不许硬编码结果”，并给出文件名、收件人与抄送、邮件标题。
- **③** 数据包里的贷款条款：期限 18 年、综合利率 6.25%、目标 DSCR 1.40x、最低股本 25%。
- **④** 另一封邮件给截止时间：7 月 3 日前交初版，并且要附 `.xlsx` 附件而不是链接。
- **⑤** 同一线程后来的更正：风机造价从 5.45 亿美元改为 5.8 亿美元，对冲电价从 44.50 改为 48.00 美元/MWh，“掉期已执行……忽略 44.50，用 48.00”——**后来的邮件覆盖早先数字**。
- **⑥** 搭表：DSCR 约束下的债务 340 与 75% 成本上限 723 取小，`B4 = MIN(B2, B3)`，DSCR 这条腿起约束，债务 = 340。
- **⑦** 按要求发送：收件人、抄送、标题、附件都要对。
- **⑧** 评分示例（本题 87 条中的 4 条）：债务期限与利率（溯源到 ③→⑥）、DSCR 约束债务 340、Sponsor IRR 2.35% ±15 bps 且为活公式、收件人/抄送/标题/附件完全正确（溯源到 ④→⑦）。

### Related Work（Sec 2）

- **金融 Agent 基准（环境简单）**
  - **做什么**：金融研究类的检索、分析与综合（Finance Agent Benchmark、FinSearchComp、[BigFinanceBench](../%5BArxiv%202606.03829%5D%20BigFinanceBench%20%28OpenAI%29%20%E2%AD%90/)）；投行交付物（同团队的 BankerToolBench，用数据室和金融工具）；金融电子表格（MBABench、BlueFin）；25 道长程电脑操作建模任务（[FrontierFinance](../%5BArxiv%202608.11683%20TR%5D%20FrontierFinance/)）。
  - **本文区别**：这些基准的输入大多直接给全；ATLAS-Finance 只给高层指令，要求先从工作区还原分析范围、建模指示和适用输入。
- **复杂工具与环境中的 Agent 基准**
  - **做什么**：SWE-bench、GAIA、OSWorld、τ-bench、WebArena；模拟公司环境 TheAgentCompany；跨应用职业任务 APEX-Agents、Agents' Last Exam；44 个职业的交付物任务 GDPval；大量互相依赖文件的 Workspace-Bench。
  - **本文区别**：专门针对投行，在带真实复杂性的环境里做高保真评测。

### Method（原文 Sec 3 The ATLAS-Finance Benchmark + Appendix A–B）

- **设定**：13 个模拟企业环境，每个有同事、外部对手方和多笔进行中的交易；同一环境内的任务共享工作区，但所分配的交易和要求不同。Agent 扮演分析师，最终交付 Excel 并发邮件给指定内部审阅人。
- **流程**：专家写任务简报 → 作者写提示、输入表、标准答案和 Rubric → 定义模拟公司（同事、交易、文件、日历、消息链）→ 专家写任务相关事实，多智能体模拟生成背景通信 → 四轮人工审校 + AI 审校 + 泄题闸门 → 冻结初始状态 → 评测时 Agent 在 Docker 里经 5 个 MCP 服务操作工作区 → 独立环境里由 Gandalf 评分。
- **关键设计**：
  - **信息分散与干扰（Sec 3.2，Figure 2，Table 2）**：只有一小部分邮件线程和任务有关，其余是其他交易、全组通知、IC 准备、人事提醒等；按发件人或标题前缀过滤也分不干净，因为目标交易线程里多数消息是排期和确认，必须读正文。
  - **三种内容来源（Appendix A）**：① 专家写的消息链原样插入，承载全部任务相关信号；② 模拟事件，由专家写触发、模拟同事生成后续内容；③ 程序化模板，不调模型、批量填充收件箱。只有 ① 可以携带 Rubric 评分所需的信息；生成规则限制模拟同事对被评交易提出新数字，也不许他们替 Agent 干活。
  - **信息摆放遵循汇报关系**：每个人设有职位、上级和行为简介；比如贷款方说融资条款，资深银行家说这些条款怎么用。文件可以故意标成干扰项。Agent 只能看到它所扮演那位同事有权访问的记录。
  - **运行中更新（Appendix A）**：56 道题共有 74 条更新，通过 Outlook 在 Agent 调用一定次数的工作区工具后推送；内容和触发条件对所有模型、所有轮次一致，模拟同事在评测中不会再回复。
  - **固定软件环境（Appendix B.1）**：Harbor 0.18.0 + OpenCode 1.19.0，Debian 12、Python 3.11.2、LibreOffice Calc 7.4.7.2，10 个锁版本的 Python 库（openpyxl、pandas、NumPy、python-docx、python-pptx、pypdf、pdfplumber、reportlab、matplotlib、Pillow）；提供 `atlas-recalc` 无界面重算工作簿；网络只放行模型 API 和装软件的白名单域名，关闭网页搜索；提示词禁止派子代理。
  - **任务构建与质检（Sec 3.3–3.4）**：作者来自 Morgan Stanley、Bank of America、UBS、Rothschild & Co 等大行和精品投行，最高 VP 级；每题两位金融标注/审核员；通常经过四轮审校（清晰度、金融准确性、格式、Rubric 覆盖、跨文件一致性），VP 级审核员检查标准答案。环境生成时不输入标准答案和 Rubric，生成后用确定性闸门拦截“在被评交易上引入新数字”的内容，并自动检查时间线和文件有效性。

![Table 1: 六类工作流分布](images/table1-workflow-families.png)

*Table 1（原文 p.4）：三列分别是工作流大类、占比、包含的具体工作流。关键信息：M&A/资本市场/战略交易占 32%，LBO 19%，经营/公开股权/估值 17%，项目与基础设施融资 15%，信贷/结构化/重组 13%，多实体经营模型重建 4%（只有约 4 道题）。*

![Figure 2: Project Argos 的邮件与 Slack 片段](images/fig2-argos-correspondence.png)

*Figure 2（原文 p.4）：左为 Outlook 邮件，右为 Slack 频道和私信。关键信息：交易负责人在邮件里定建模规则（协同效应按 8 倍资本化倍数一次性计入 RMT 价值；归属 DiversiCo 股东时用内部人展期后的“有效” Parent %，而不是原始 Parent %），Slack 里同事提到 WACC 方法备忘录已更新到 v3、税务问答已回复，私信里约同步方法论——规则分散在两个应用、多个人之间。*

![Table 2: 13 个环境的平均规模](images/table2-environment-stats.png)

*Table 2（原文 p.6）：13 个环境的均值与范围。关键信息：每个环境平均 7.7 题；Outlook 1,360 封不重复邮件（996–1,912）、834 个线程、7,075 条邮箱记录；Slack 27 个会话、412 条消息；Drive 176 个文件、7.8 个文件夹；Calendar 14.5 个账号、228 个事件；OneNote 5.7 本笔记本、19.8 页；15.5 个内外部用户；每个环境平均 5.7 条运行中更新（0–13）。*

- **Rubric 与计分（Sec 3.5）**：每题一份专家写的二元 Rubric，共 14,280 条，单题 42–300 条、中位 124.5；96.3% 为正向标准、3.7% 为罚分。正向标准权重 1–10，罚分为同尺度负权重；权重 >5 的正向标准算关键项（占正向标准的 20.1%，每题平均 27.7 条，范围 8–60）。某 section 的门槛不过，该 section 记 0 分；否则得分 = 获得的正向分 − 罚分。总分 = 各 section 得分之和 ÷ 全部正向满分。**通过 = 满足所有关键项且不触发任何罚分。**

![Figure 3: 每题 Rubric 条数分布](images/fig3-rubric-size.png)

*Figure 3（原文 p.7）：横轴每题标准条数，纵轴题数，虚线为中位数。关键信息：峰值在 75–100 条（约 26 题），右侧长尾到 300 条，中位 124.5。*

- **自动评分 Gandalf（Sec 3.6，Appendix B.3，Appendix D）**：Gandalf the Grader 是面向“带交付文件、按 Rubric 评分”任务的 Agent 式裁判（Dücker et al., NeurIPS 2026），以 `Gemini 3.8 Flash` 为判官，检查交付的工作簿和 Outlook 提交记录；先读工作簿完整性证据、必要时重算、评 section 门槛，再对每条标准写二元结论、理由和证据。数值类标准默认容差 ±1%（期望值为 0 时要求精确为 0）。裁判提示里专门规定：交付文件里有缓存值就以缓存值为准，LibreOffice 重算副本只作诊断，不能据此判公式是否活链接；Drive 端提交只看工具记录的 Drive 状态和 SHA-256，不看 Agent 自己怎么说。

### Experiment（Sec 4–5，Appendix B.2、B.4–B.5、C）

- **设置**：100 题 × 每题 3 次；所有模型用同一个 OpenCode 框架（OpenCode 默认系统提示，不改动），推理强度 `high`；每次从同一初始状态出发、同一更新时间表。Pass@3 = 至少一次通过的题目占比。11 个模型：Claude Opus 5、Claude Fable 5.1、GPT-6 Astra、GPT-5.6 Sol、Gemini 3.8 Flash、Gemini 3.7 Flash、Gemini 3.1 Pro Preview、Grok 4.6、DeepSeek V4 Pro、GLM 5.3、Kimi K3（后三个经 OpenRouter 调用，其余走各家 API）。

#### 主结果：通过率与均分

![Figure 4: 各模型 Pass@1](images/fig4-pass-at-1.png)

*Figure 4（原文 p.8）：横向条形图，横轴 Pass@1（%），误差棒为 bootstrap 95% 置信区间。关键信息：Claude Opus 5 10.7%、Claude Fable 5.1 10.3%、GPT-6 Astra 9.7% 明显领先；其余 8 个模型都 ≤4.7%（Grok 4.6 4.7%、GPT-5.6 Sol 4.0%、Gemini 3.8 Flash 3.7%、Kimi K3 3.7%、Gemini 3.7 Flash 3.3%、GLM 5.3 3.0%、DeepSeek V4 Pro 1.7%、Gemini 3.1 Pro Preview 0.7%）。*

![Table 3: 均分与 Pass@3（红框标注）](images/annotated/table3-main-results-boxes.png)

*Table 3（原文 p.8，红框标注版；[原表](images/table3-main-results.png)）：列为 Rubric 均分（±95% CI）与 Pass@3。关键信息：均分普遍在 58%–72%，与 ≤11% 的通过率形成强烈反差——Agent 能做完大部分，但几乎交不出能用的成品。*

- **[1] 第一梯队**：Opus 5 `71.7 ± 0.6` / Pass@3 `15.0`，Fable 5.1 `71.5 ± 0.4` / `13.0`，GPT-6 Astra `70.0 ± 0.4` / `14.0`；三者均分差不到 2 分，Pass@3 排序（Opus > Astra > Fable）与 Pass@1 不同。
- **[2] 断崖式垫底**：DeepSeek V4 Pro `35.2 ± 0.9`、Gemini 3.1 Pro Preview `34.8 ± 0.9`，比中段（58–64）低约 25 分，Pass@3 都只有 2.0。中段里 GLM 5.3 均分 61.9 但 Pass@3 7.0，高于均分更高的 Kimi K3（64.4 / 5.0）。

#### 分工作流成绩

![Table 4: 分工作流均分（红框标注）](images/annotated/table4-workflow-family-boxes.png)

*Table 4（原文 p.9，红框标注版；[原表](images/table4-workflow-family.png)）：六类工作流各自的 Rubric 均分，粗体为该列最高。关键信息：不同模型在不同工作流上领先，没有一家通吃。*

- **[1] 信贷 / 结构化融资 / 重组最难**：多数模型在这一列得分最低；Opus 5 在这里 64.5，而在项目融资上 75.5；Gemini 3.1 Pro Preview 只有 24.5。
- 列间领先者：Fable 5.1 在 LBO（68.2）、经营/估值（75.4）、项目融资（76.8）、信贷（64.6）四类领先；Opus 5 领先 M&A/资本市场（74.3）和总分（71.7）；GPT-6 Astra 领先经营模型重建（76.9）。注意“经营模型重建”只占 4%（约 4 题），这一列波动大。

#### 工作区本身带来多少难度

![Table 5: Upfront vs Workplace](images/table5-upfront-vs-workplace.png)

*Table 5（原文 p.9）：同一批任务在“信息一次给全（Upfront）”与“完整工作区（Workplace）”两种条件下的均分及配对差，置信区间按环境聚类 bootstrap 计算。关键信息：GPT-6 Astra 80.2 vs 70.0（+10.2，[7.3, 13.4]），Claude Opus 5 79.2 vs 71.7（+7.5，[3.3, 11.7]），Grok 4.6 76.1 vs 64.3（+11.8，[7.5, 16.3]）。*

- Upfront 条件（Appendix B.2）：直接给 Agent 专家原始任务提示和输入材料（即任务构建阶段、尚未分散到工作区之前的版本），框架、软件环境、预算和 Rubric 都不变，只是不用去工作区里找。
- 三个模型全部显著上涨，说明“发现要求、定位输入”在金融分析之外额外增加了难度。但即使信息给全，均分也只到 76–80%，离通过还远。

#### 失败根因

![Table 7: 六类失败根因定义](images/table7-failure-definitions.png)

*Table 7（原文 p.10）：六类根因的定义。关键信息：金融逻辑（方法、会计处理、经济假设或计算基础错）；金融集成（组件都在，但没传导到该约束的计算或控制）；表格工程（公式连线、引用、循环、硬编码等，首个修复是机械性的）；数据处理（来源错、溯源不全、缺截至日期、读错源数据）；范围/完整性（缺必需的表、情景、输出或工作流，且找不到更具体的上游错误）；呈现/交付（格式、文件名、收件人、标题、附件、线程等提交约定违规）。*

![Table 6: 各模型失败根因分布（红框标注）](images/annotated/table6-failure-root-causes-boxes.png)

*Table 6（原文 p.9，红框标注版；[原表](images/table6-failure-root-causes.png)）：每个模型的根因构成（行内百分比，描述错误组成而非总体表现）。分析方法（Sec 5.3，Appendix C.1）：每个模型–任务对取三次中得分居中的那次，用 LLM 判官读裁判理由和证据、追踪工作簿公式依赖、对照参考工作簿，把每条失败的正向标准归到一个根因；同一个错误导致多条标准失败只算一次，未触发的罚分不计。*

- **[1] 金融逻辑是所有模型的第一大错误来源**：合计 53.8%；Fable 5.1 高达 70.9%，Opus 5 为 64.0%，Kimi K3 61.4%。
- **[2] 范围 / 完整性第二**：合计 26.0%；Gemini 3.1 Pro 35.9% 最高，DeepSeek V4 Pro 28.2%。
- 其余：表格工程合计 10.1%（DeepSeek V4 Pro 21.7%、Gemini 3.7 Flash 14.4%），呈现/交付 8.6%（Gemini 3.7 Flash 13.3%），金融集成 1.4%，数据处理只有 0.1%。作者提醒：归为金融逻辑或完整性的错误，可能其实源于 Agent 漏看了某条指令或没应用某次更新。
- 正文示例（表格工程）：增厚/稀释分析里 FY26E GAAP 应为 −14.2%，交付值 −5.78%，原因是公式引用了 `Standalone!C18`（FY25A EPS 7.339）而不是 `Standalone!D18`（FY26E EPS 8.075），错了一列。

#### 案例：自检反而固化了错误（Sec 5.4）

![Figure 5: Project Falcon 案例](images/fig5-falcon-case-study.png)

*Figure 5（原文 p.11）：Claude Opus 5 在 Project Falcon（按指定税务选择重建 PE 发起人的财务模型）上的一次轨迹，总分 151/415 = 36.4%，判定 Fail。五格按步骤展开，原图已带编号。关键信息：错误假设同时进入 Python 影子模型和 Excel，两边互相比对一致，自检全过，Rubric 门槛却给 0 分。*

- **①（第 3 步读到的指令）**：合伙人 Nathan Reiss 的邮件给出：营运资本负债（加到收购价上）20,583.6、流动资产税基（在计算中减去）39,701、可折旧资产税基（减去）10,000、摊销期 15 年（IRC 197），另单独列出“现有商誉 151,828.1”。正确算法：700,000 + 20,583.6 − 39,701 − 10,000 = 670,882.6（千美元）。
- **②（第 20 步，Python 影子模型）**：Agent 写成 `stepup = excess - existing_goodwill`，得 519.05 百万美元，比正确的 670.88 少了 151.83——邮件里商誉是单列的，并不在公式里。
- **③（第 26 步，Excel）**：同样的扣减被复制进 `338(h)(10) Comparison` 表，还把这一行改名为“结转税基（carry-over tax basis）”；年摊销算成 34.60。
- **④（第 52–67 步，自我验证）**：13/13 项 Control 表检查全过（来源 = 用途、债务和税非负等工作簿内部不变量）；摊销表加总等于工作簿自己的 519.05；第 53 和 61 步核对 Excel 与 Python 模型一致——因为两边带着同一个扣减。
- **⑤（评分）**：可摊销基数应为 6.7088 亿、交付 5.1905 亿（−22.6%）；年摊销应为 4,473 万、交付 3,460 万（−22.6%）；`338(h)(10)` 门槛不过，该 section 47 分全丢；Returns section 也是 0/146。
- 作者结论：两个实现彼此一致，并不能证明它们共享的假设是对的。

#### 评分可靠性与稳健性（Appendix B.3–B.4）

![Table A1: 裁判与专家一致性](images/tableA1-judge-agreement.png)

*Table A1（原文 p.18）：两种判官模型与专家人工评分的一致率、Cohen's κ 和每次轨迹评分成本。关键信息：Gemini 3.8 Flash 93.6%（1,082/1,156）、κ=0.872、$3.88/次；Claude Opus 4.8 92.0%（1,063/1,156）、κ=0.840、$6.45/次。专家之间一致率 95.3%（1,102/1,156，κ=0.905），关键项上裁判 91.1%、专家间 96.4%。验证样本：两位专家在不看 Gandalf 输出的情况下独立评了 5 道题、2 个 Agent 模型的 10 条轨迹，第三位专家裁决 54 处分歧。*

![Figure A1: 关键项与罚分的分布](images/figA1-critical-criteria.png)

*Figure A1（原文 p.17）：三联直方图，虚线为中位数。关键信息：(a) 每题关键项中位 24（IQR 17–36.2，范围 8–60）；(b) 关键项占正向标准中位 20.3%（范围 14.4%–23.1%），各题很一致；(c) 每题罚分标准中位 6（范围 0–13），任何一条触发都会否决通过。*

![Figure A2: 门槛失败与罚分触发比例](images/figA2-gates-penalties.png)

*Figure A2（原文 p.18）：每个模型至少一次 section 门槛失败（蓝）或至少触发一次罚分（红）的题目占比；任一次尝试出现即计入。关键信息：门槛失败比例 30.0%–79.0%，罚分触发 13.0%–54.0%；罚分一旦触发，平均扣 1.2–2.3 个百分点。*

![Table A2: 换权重后的排名敏感性](images/tableA2-weight-sensitivity.png)

*Table A2（原文 p.19）：把权重换成等权、开方、平方，或把罚分减半、加倍、取消后，模型排名与均分的变化。关键信息：Kendall τ 最低 0.96，任何模型名次最多变 1 位，均分最大变化 3.4 个百分点；第一名和前三名集合始终不变。*

#### 成本与 Token（Appendix B.5）

![Figure A3: 均分 vs 成本与输出 Token](images/figA3-cost-tokens.png)

*Figure A3（原文 p.19）：左图横轴每次轨迹美元成本（约 $3–$15，对数轴），右图横轴每次轨迹输出 Token（约 3 万–20 万），纵轴均分。关键信息：GPT-6 Astra 以更低成本、更少输出 Token 接近 Claude Opus 5 的均分；整体上花钱更多、输出更多并不稳定地对应更高分。*

#### 银行家付费意愿调研（Appendix E，未截图）

- 43 位资深投行与金融服务高管（VP 到 C-suite），对“能完成 ATLAS-Finance 任务、表现为 55%/70%/85%/95%/99%+”的假想系统报每席位年付费意愿和计划席位数。
- 55% 和 70% 时多数不付费（35/43 = 81.4%、32/43 = 74.4%）；85% 时 31/43（72.1%）愿付费，中位“最多 2.5 万美元”；95% 时全部愿付费，中位“最多 5 万美元”；99%+ 时中位升到“最多 20 万美元”，选 25 万美元以上的比例从 9.3%（4/43）升到 44.2%（19/43）。计划席位从 0（55%/70%）到每位初级银行家一个席位（99%+）。作者说明这是小样本的条件性意向，不是真实采购。

### Conclusion（Sec 6）

- **结论**：Agent 在“找到相关信息”和“用对信息”两方面都有明显困难：信息给全时表现更好，说明它们难以在专业工作区里识别需求、收集输入；金融方法错误和工作不完整仍很常见；很多交付的工作簿看上去完整、内部自洽，却含有让它无法使用的错误，这类难发现的错误阻碍了 Agent 在高风险领域落地。
- **局限**（Limitations）：工作区是模拟的，结果不能证明真实银行场景下的可靠性或省时；没覆盖上网查外部信息、与客户和同事来回迭代修改等环节；评测中只有预设更新，模拟同事不会回复 Agent 的消息；测的是端到端表现，没有通过实验单独剥离“协调冲突来源”“处理中途更新”等单项能力的影响。
- **未来工作**：开源基准，并维护私有题目排行榜持续跟踪进展。

### 读者批判与启发（分析，非原文主张）

- **“找信息难”在根因表里几乎看不见**：Table 5 说工作区让均分掉 7.5–11.8 分，但 Table 6 里“数据处理”只占 0.1%。原因很可能是归因体系把“没找到/用了过期指令”的后果记到了金融逻辑或完整性名下（作者也承认这一点）。如果想证明环境复杂度是主要难点，需要一个专门标注“信息获取失败”的根因类，或在 Upfront 条件下也做一遍根因分布对比。
- **Upfront 对照只报了均分，没报通过率**，也只测了 3 个模型。Upfront 下均分 76–80%，若通过率仍很低，结论会是“金融建模本身才是主瓶颈，找信息是次要难点”，这和论文叙事的重心不完全一致。Upfront 给的是专家原始提示，可能比工作区里拼出来的指令更清晰，两者差异同时包含“搜索难度”和“指令清晰度”。
- **裁判同时是被测模型**：判官 `Gemini 3.8 Flash` 自己也在榜上（均分 61.8）。一致性验证只用了 5 题、2 个 Agent 模型、10 条轨迹，没有检验它对自家输出是否偏宽松；关键项一致率（91.1%）也低于整体。
- **统一 OpenCode 框架的代价**：所有模型共用一个框架和默认系统提示，部分模型（尤其经 OpenRouter 调用的 DeepSeek V4 Pro、以及 Gemini 3.1 Pro Preview）断崖式低分，可能部分来自框架兼容或工具调用格式问题，而不只是金融能力；Table 6 里 DeepSeek 的表格工程错误占比 21.7% 也指向这一点。论文没有报告原生框架（如 Claude Code、Codex CLI）下的对照。
- **更新按工具调用次数触发**：74 条运行中更新在“调用若干次工作区工具后”推送。调用次数少、提前交付的 Agent 可能根本收不到更新，这会和“谨慎程度”混在一起，论文没有报告各模型实际收到更新的比例。
- **“通过”仍可能偏宽**：作者自己承认，有少数通过的输出因非关键项错太多，专家其实认为不可接受——10.7% 是上限而非下限。
- **可借鉴的做法**：① “全关键项 + 零罚分 + section 门槛”的通过判据，配合换权重敏感性表；② 泄题闸门（生成内容不得在被评交易上引入新数字）和“只有专家消息链能承载评分信号”的内容分层；③ 裁判提示里对缓存值、重算副本、Drive 状态 SHA-256 的证据优先级规定，可直接用于任何“评交付文件”的裁判；④ Figure 5 这类单轨迹逐步骤案例图，把“错在哪一步、为什么自检没抓住、丢了多少分”串成一张图。

## BibTeX

```bibtex
@article{lau2026atlasfinance,
  title={ATLAS-Finance: Benchmarking AI Agents in Realistic Banking Environments},
  author={Lau, Elaine and Pangas, Antoine and Finot, Alexandre and Schweiker, Collin and Bouzidi, Amir and Goh, Hui Wen and Martin, Andrew Peter and Mueller, Jonas},
  journal={arXiv preprint arXiv:2611.22085},
  year={2026}
}
```
