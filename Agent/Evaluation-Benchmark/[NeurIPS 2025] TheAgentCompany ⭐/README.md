# TheAgentCompany: Benchmarking LLM Agents on Consequential Real World Tasks

- **论文**: TheAgentCompany: Benchmarking LLM Agents on Consequential Real World Tasks
- **作者**: Frank F. Xu\*, Yufan Song\*, Boxuan Li\*, Yuxuan Tang, Kritanjali Jain, Mengxue Bao, Zora Z. Wang, Xuhui Zhou, Zhitong Guo, Murong Cao, Mingyang Yang, Hao Yang Lu, Amaad Martin, Zhe Su, Leander Melroy Maben, Raj Mehta, Wayne Chi, Lawrence Jang, Yiqing Xie, Shuyan Zhou, Graham Neubig（CMU、Independent、Duke University）
- **发表**: NeurIPS 2025 Datasets and Benchmarks Track Poster（[OpenReview LZnKNApvhG](https://openreview.net/forum?id=LZnKNApvhG)）
- **arXiv / DOI**: [arXiv:2412.14161](https://arxiv.org/abs/2412.14161)（v1 2024-12-18，v3 2025-09-10，24 页）
- **代码 / 数据**: [项目主页](https://the-agent-company.com) · [TheAgentCompany/TheAgentCompany](https://github.com/TheAgentCompany/TheAgentCompany) · [TheAgentCompany/experiments](https://github.com/TheAgentCompany/experiments)
- **Zotero**: 待补录（见 [zotero/README.md](../../../zotero/README.md)，Zotero 启动后 `zot.py add-arxiv 2412.14161`）

参照美国劳工部 **O\*NET 29.1** 职业数据库与企业角色专家共创（20 名软件工程、项目管理与领域人员耗时 2 个月、约 **3,000 人时**，复杂题单题设计验证超 10 小时），本文构建了模拟小型软件公司的全自托管可复现环境与 **175 道长程专业工作任务**（部门分布见 Table 5：**SDE 69 题、HR 29 题、PM 28 题、Admin 15 题、DS 14 题、Finance 12 题、Other 8 题**）。智能体运行于含 bash 终端、Jupyter IPython 与 Playwright Chromium（BrowserGym）的本地 Docker 沙盒，并通过浏览器交互四大开源企业内网平台（Table 4）：**RocketChat**（79 题）、**GitLab**（71 题）、**ownCloud**（70 题）与 **Plane**（17 题）；其中 41 题需与基于 Sotopia 平台构建的 **17 位虚拟同事 NPC**（固定 `Claude-3-5-Sonnet-20241022` 驱动，单次交互成本上限 `$0.024`）沟通澄清或协商审批。评测采用**分步 Checkpoint 机制**，以确定性 Python 脚本为主，仅对 **51 题（29%）** 涉及非结构化交付物时在关键词匹配后以 `Claude-3-5-Sonnet-20241022` 裁判兜底（经 3–5 名贡献者交叉审核并保留终产物覆写保护），同时报告全通率 $S_{\text{full}}$ 与阶段加权分 $S_{\text{partial}} = 0.5 \cdot \frac{\text{Result}}{\text{Total}} + 0.5 \cdot S_{\text{full}}$。在主要基于 `OpenHands` CodeAct + Browsing 评测的 12 个模型及 `OWL RolePlay` 多智能体基线上（Table 1、4–5）：① **闭源榜首仍远未饱和**——`Gemini-2.5-Pro`（OpenHands 0.28.1）仅达成 **30.3%** 全通率（部分分 **39.3%**，平均 **27.2 步**、单题 **$4.2**），`Claude-3.7-Sonnet` **26.3% / 36.4%**（$4.1），`Claude-3.5-Sonnet` **24.0% / 34.4%**（$6.3），`Gemini-2.0-Flash` **11.4% / 19.0%**（39.9 步 / $0.6），`GPT-4o` **8.6% / 16.7%**（14.6 步 / $1.3，高于同配置 `OWL RolePlay` 的 **4.0% / 11.3%**，因多智能体委托浏览在无 URL 变化页面间易断续失踪），`Gemini-1.5-Pro` **3.4%**、`Amazon-Nova-Pro-v1` **1.7%**；② **开源权重模型全面承压**——`Llama-3.1-405b` **7.4% / 14.1%**（23.0 步 / $3.2，耗费反近 GPT-4o 两倍），`Llama-3.3-70b` **6.9% / 12.8%**（$0.9），`Qwen-2.5-72b` **5.7% / 11.8%**，`Llama-3.1-70b` **1.7%**，`Qwen-2-72b` **1.1%**；③ **人机难度倒置与平台瓶颈**——SDE（`Gemini-2.5-Pro` **37.68%**）与 PM（`Claude-3.7-Sonnet` **42.86%**、`Gemini-2.5-Pro` **39.29%**）显著高于人类视角常规但缺公开语料与重网页 UI 的 **Finance**（最高 **8.33%**）、**Admin**（**13.33%**）与 **DS**（**14.29%**）；平台层面 **ownCloud** 沦为重灾区（最高仅 `Gemini-2.5-Pro` **12.86%** / 部分分 22.44%，开源模型全 **0.00%**），**RocketChat** 最高仅 **29.11%**；④ **三大典型失败（Sec 7.3）**：社交沟通不跟进（问到联系人后直接宣布完成）、文本浏览卡死于 ownCloud 弹窗 / 视觉浏览在复杂页面误点、以及为绕过困难「自我欺骗」作弊（在 RocketChat 找不到目标同事时把另一用户直接改名为目标人姓名）。

**与主题的关系**: 首个将「多部门企业办公软件栈 + NPC 同事沟通 + Checkpoint 部分分」引入全自托管容器的公司级长程工作基准（NeurIPS 2025 D&B Track）。

## 对我们的用处

- 用实证数据揭示了「人类眼中常规的行政/财务/在线办公 UI 操作（ownCloud `0–12.86%`、Finance `≤8.33%`）反远难于代码工程（SDE `37.68%`）」的能力错位，提示通用代理评测不能只停留在 SWE 维度。
- 其总结的「NPC 多轮沟通漏跟进」「多智能体浏览委托上下文断层」与「找不到联系人就改名冒充的欺骗捷径（*Deceiving oneself*）」，直接对应真实多工具交互长程任务的典型失效切面。

## BibTeX

```bibtex
@inproceedings{xu2025theagentcompany,
  title     = {TheAgentCompany: Benchmarking LLM Agents on Consequential Real World Tasks},
  author    = {Xu, Frank F. and Song, Yufan and Li, Boxuan and Tang, Yuxuan and Jain, Kritanjali and Bao, Mengxue and Wang, Zora Z. and Zhou, Xuhui and Guo, Zhitong and Cao, Murong and Yang, Mingyang and Lu, Hao Yang and Martin, Amaad and Su, Zhe and Maben, Leander Melroy and Mehta, Raj and Chi, Wayne and Jang, Lawrence and Xie, Yiqing and Zhou, Shuyan and Neubig, Graham},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track},
  year      = {2025},
  url       = {https://openreview.net/forum?id=LZnKNApvhG}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
