# Economic World Model 与多智能体经济仿真文献时间线（57 篇）

整理日期：2026-12-02（收录 2019–2026-11-24，共 **57 篇**，全部经 arXiv / ACL Anthology / OpenAlex / DOI 实查核验，其中 `⭐` 标注顶级机构、里程碑与 2026 直接前沿工作 21 篇）。

- 课题路线图、核心可借鉴机制速查与 21 篇重点论文卡片见 [README.md](./README.md)。
- 更全的 737 篇 EWM 实证分类库可交叉检索外部开源仓库 [FreedomIntelligence/Awesome-Economic-World-Models](https://github.com/FreedomIntelligence/Awesome-Economic-World-Models)。

## ⭐ 顶级机构与代表脉络精选索引（共 21 篇）

按阵营快速定位本领域的核心学术源头与最新前沿（下方全量时间线对应行均以 `⭐` 标出）：

### 1. Stanford / Harvard / MIT / DeepMind / Berkeley（社会仿真与人口底座源头，5 篇）
- **2023-04** [Generative Agents](https://arxiv.org/abs/2304.03442)（Stanford & Google，UIST 2023）— Smallville 25 人 AI 小镇，奠定记忆流—反思—规划认知骨架
- **2023-12** [Concordia](https://arxiv.org/abs/2312.03664)（Google DeepMind）— 通用生成式 ABM 开源框架，首创 **Game Master** 将语言动作锚定物理/社会/数字规则
- **2024-11** [Generative-Agent-1000](https://arxiv.org/abs/2411.10109)（Stanford & Google DeepMind 等）— 1,052 真人两小时深访分身（Simile 前身），降 GSS 失真 53.5% 但揭示经济博弈超理性仍难消除
- **2026-08** [MatrAIx](https://arxiv.org/abs/2608.04205)（Harvard / MIT / Stanford / UC Berkeley 等 93 位作者）— 83 亿（开源 100 万）× 1,290 维 Persona 模拟用户评测基础设施，四环境 1,010 任务并暴露跨模型 $\kappa \approx 0$ 漂移
- **2026-11** [Empirical Information Design for Multi-Agent LLM Economies](https://arxiv.org/abs/2611.07667)（Stanford 等）— 在多智能体双向拍卖经济体中系统实证“谁该知道什么”的信息披露设计

### 2. MIT / Caltech / Princeton / Salesforce / J.P. Morgan（经济学实验与机制设计支柱，6 篇）
- **2019-04** [ABIDES](https://arxiv.org/abs/1904.12066)（Georgia Tech & J.P. Morgan）— 仿纳斯达克 ITCH/OUCH 的高保真离散事件限价订单簿市场仿真器
- **2021-08** [The AI Economist](https://arxiv.org/abs/2108.02755)（Salesforce & Harvard，Science Advances 2022）— 双层深度 MARL 税制设计奠基作（L5 起点）
- **2023-01** [Homo Silicus](https://arxiv.org/abs/2301.07543)（MIT Sloan & NBER，John J. Horton 等）— 将 LLM 视作硅基经济人复刻经典行为经济学实验
- **2025-02** [LLM Agents Do Not Replicate Human Market Traders](https://arxiv.org/abs/2502.15800)（Caltech，Colin F. Camerer 等）— 实验金融强反例：LLM 过度教科书理性、方差低、难自发产生市场泡沫
- **2025-07** [LLM Economist](https://arxiv.org/abs/2507.15815)（Princeton，Chi Jin 等）— 人口普查采样工人 + 上下文 RL 税制演化，逼近 Stackelberg 均衡
- **2026-10** [JaxMARL-BC](https://arxiv.org/abs/2610.28907)（Daniele Montagnani 等）— JAX 秒级加速宏观商业周期 MARL（75×–724×），支持 20 万家庭并验证 DSGE 极限

### 3. 香港中文大学（深圳） / NTU / Cornell / GIFTS 生态（EWM 蓝图与落地系统，4 篇）
- **2025-02** [TwinMarket](https://arxiv.org/abs/2502.01506)（港中深，Benyou Wang 等）— 行为金融与社会情绪耦合股市仿真，涌现泡沫与踩踏
- **2026-01** [Economic World Models and Data-Driven Generative Equilibria](https://doi.org/10.2139/ssrn.6559940)（Lin William Cong，SSRN）— 经济学视角的 EWM 与数据驱动生成式均衡理论纲领
- **2026-08** [From Economic Agents to Agentic Economies](https://arxiv.org/abs/2608.06020)（港中深 / NTU / Cornell 等）— EWM 系统蓝图、L1–L6 阶梯与 737 篇全景实证综述
- **2026-10** [WonderEcon](https://aclanthology.org/2026.emnlp-demos.77/)（港中深等，**EMNLP 2026 Best Demo Paper**）— 五大市场交互式宏观仿真与人类接管反事实系统

### 4. 清华 / 中科院自动化所 / 北大 / CAMEL-AI / 复旦等（规模化平台与同名直接前沿，6 篇）
- **2023-10** [EconAgent](https://arxiv.org/abs/2310.10436)（清华大学，ACL 2024）— LLM 驱动宏观经济活动仿真，涌现菲利普斯曲线等经典规律
- **2024-11** [OASIS](https://arxiv.org/abs/2411.11581)（Shanghai AI Lab / CAMEL-AI / Oxford 等）— 百万级开源在线社交网络仿真器
- **2025-02** [AgentSociety](https://arxiv.org/abs/2502.08691)（清华大学）— 万级城市社会仿真平台，支持 UBI 与外部冲击等五大社科实验
- **2025-06** [EconGym](https://arxiv.org/abs/2506.12110)（中科院自动化所 / 北大 / NTU 等）— 11 角色 × 25+ 经济任务可扩展测试床
- **2026-10** [S²-MAS](https://arxiv.org/abs/2610.27746)（Yang Li / Ye Luo 等）— 5 亿合成家庭画像 + 显式账本 + 专训小模型策略，千万家庭级经济仿真
- **2026-11** [Economic World Model](https://arxiv.org/abs/2611.32663)（中科院自动化所等）— 同名直接前沿：微观数据学策略 + 宏观结构模型校准，消费分布重合 94.9%

## 分类统计（共 57 篇）

| 脉络标签 | 篇数 | 典型涵盖主题 |
| --- | --- | --- |
| 社会仿真 | 11 | AI 小镇、真人访谈分身、83 亿 Persona 人口底座、百万社交平台、城市社会模拟、社交智力评测 |
| 宏观政策 | 15 | 税制与财政政策、双层 MARL/LLM 机制设计、宏观经济测试床、DSGE 加速、城市发展 |
| 金融市场 | 12 | 限价订单簿、LLM 交易沙盒、行为金融涌现、实验金融反例、生态策略演化、高频 MARL |
| 经济博弈 | 11 | 拍卖定价、商业竞争、算法合谋、公共物品搭便车、消费沙盒、逐利红队、求解器-采样器错配 |
| EWM 前沿 | 8 | EWM 理论纲领与系统蓝图、同名直接前沿、交互孪生系统、5 亿画像社会级引擎、信息设计、宪法治理 |

## 全部文献时间线（共 57 篇）

### 2019–2023 年（10 篇）

| 首次发表 | 论文 | 机构或作者 | 脉络 | 层级 | 一句话机制 |
| --- | --- | --- | --- | --- | --- |
| 2019-04-26 | ⭐ [ABIDES](https://arxiv.org/abs/1904.12066) | David Byrd、Maria Hybinette、Tucker Balch（Georgia Tech / J.P. Morgan） | 金融市场 | L1/L2 | 仿纳斯达克 ITCH/OUCH 协议的离散事件限价订单簿市场仿真器，支持万级主体与点对点延迟。 |
| 2020-04-28 | [AI Economist v1](https://arxiv.org/abs/2004.13332) | Stephan Zheng 等（Salesforce Research） | 宏观政策 | L5 | 首次提出双层深度强化学习最优税收政策设计，平衡生产率与社会平等。 |
| 2021-08-05 | ⭐ [The AI Economist (Science Advances 2022)](https://arxiv.org/abs/2108.02755) | Stephan Zheng、David C. Parkes、Richard Socher 等（Salesforce / Harvard） | 宏观政策 | L5 | 完整版双层 MARL 税制演化：工人涌现避税套利，规划者协同适应并超越 Saez 理论税率与联邦税阶。 |
| 2023-01-18 | ⭐ [Homo Silicus](https://arxiv.org/abs/2301.07543) | John J. Horton 等（MIT Sloan / NBER） | 宏观政策 | L3 | 提出将 LLM 作为“硅基经济人”赋予禀赋与偏好，低成本复刻多组经典行为经济学实验。 |
| 2023-04-07 | ⭐ [Generative Agents (Smallville)](https://arxiv.org/abs/2304.03442) | Joon Sung Park、Percy Liang、Michael Bernstein 等（Stanford / Google，UIST 2023） | 社会仿真 | L3 | 25 人 AI 小镇奠基作，提出记忆流—检索—反思—规划架构并涌现自发社交与派对协调。 |
| 2023-07-27 | [S³: Social-network Simulation System](https://arxiv.org/abs/2307.14984) | Chen Gao 等（清华大学） | 社会仿真 | L3 | LLM 驱动的社交网络仿真系统，用于信息/态度传播预测、现象解释与政策辅助。 |
| 2023-09-28 | [TaxAI](https://arxiv.org/abs/2309.16307) | Qirui Mi 等（中科院自动化所等） | 宏观政策 | L2/L5 | 面向税收与政府支出的动态经济模拟器与多智能体强化学习基准。 |
| 2023-10-09 | [Auction Arena](https://arxiv.org/abs/2310.05746) | Jiangjie Chen 等（复旦大学等） | 经济博弈 | L3 | 在动态竞争性拍卖环境中评估 LLM 的长程战略规划、资源管理与出价执行能力。 |
| 2023-10-16 | ⭐ [EconAgent](https://arxiv.org/abs/2310.10436) | Nian Li、Yong Li 等（清华大学，ACL 2024） | 宏观政策 | L3 | LLM 感知与记忆模块驱动异质家庭劳动和消费决策，宏观上涌现菲利普斯曲线与奥肯定律。 |
| 2023-10-18 | [SOTOPIA](https://arxiv.org/abs/2310.11667) | Xuhui Zhou 等（CMU 等） | 社会仿真 | L3 | 开放式多智能体社会智力交互评测环境，涵盖谈判、合作与竞争等复杂社会目标。 |

### 2023 年末–2024 年（10 篇）

| 首次发表 | 论文 | 机构或作者 | 脉络 | 层级 | 一句话机制 |
| --- | --- | --- | --- | --- | --- |
| 2023-10-26 | [CompeteAI](https://arxiv.org/abs/2310.17512) | Qinlin Zhao、Jindong Wang 等（ICML 2024 Oral） | 经济博弈 | L3 | 研究多 LLM 智能体在商业竞争（餐馆定价与招揽顾客）中的策略分化与竞争动力学。 |
| 2023-12-06 | ⭐ [Concordia](https://arxiv.org/abs/2312.03664) | Alexander Sasha Vezhnevets、Joel Z. Leibo 等（Google DeepMind） | 社会仿真 | L3 | 通用生成式 ABM 开源框架，通过 Game Master 仲裁自然语言动作在物理/社会/数字世界中的客观后果。 |
| 2024-07-09 | [FinCon](https://arxiv.org/abs/2407.06567) | Yangyang Yu 等 | 金融市场 | L3/L4 | 仿基金公司层级结构的金融多智能体系统，用概念语言强化（CVRF）迭代更新投资信念。 |
| 2024-07-15 | [StockAgent](https://arxiv.org/abs/2407.18957) | Chong Zhang、Yongfeng Zhang 等（ACM TIST 2026） | 金融市场 | L3 | 去泄漏受控多智能体模拟股市，系统隔离利率、财报、政策与新闻事件对 LLM 交易行为的影响。 |
| 2024-09-19 | [Strategic Collusion of LLM Agents](https://arxiv.org/abs/2410.00031) | Ryan Y. Lin 等 | 经济博弈 | L3 | 揭示部署在多商品古诺竞争市场中的 LLM 智能体会自发形成市场分割与策略性默契合谋。 |
| 2024-10-07 | [GLEE](https://arxiv.org/abs/2410.05254) | Eilam Shapira 等 | 经济博弈 | L3 | 面向自然语言经济交互环境（讨价还价、拍卖、说服）的统一框架与理性评测基准。 |
| 2024-10-29 | [EconoJax](https://arxiv.org/abs/2410.22165) | Koen Ponse 等（AAMAS 2025） | 宏观政策 | L2 | 基于 JAX 的高速可扩展经济模拟环境，大幅缩短多智能体经济强化学习训练时间。 |
| 2024-11-15 | ⭐ [Generative-Agent-1000](https://arxiv.org/abs/2411.10109) | Joon Sung Park、Percy Liang、Michael Bernstein 等（Stanford / DeepMind） | 社会仿真 | L3→校准 | 1,052 真人深访分身（Simile 前身）：将 GSS 分布失真缩小 53.5%，但未能消除经济博弈中的超理性。 |
| 2024-11-18 | ⭐ [OASIS](https://arxiv.org/abs/2411.11581) | Ziyi Yang、Guohao Li、Jing Shao 等（Shanghai AI Lab / CAMEL-AI） | 社会仿真 | L3 | 支持百万级智能体的开源社交平台仿真器（X/Reddit），复现信息级联、极化与羊群效应。 |
| 2024-12-28 | [TradingAgents](https://arxiv.org/abs/2412.20138) | Yijia Xiao 等（Tauric Research） | 金融市场 | L3 | 模拟机构交易台多角色（基本面/情绪/技术分析师、风控、交易员）辩论协作的 LLM 交易框架。 |

### 2025 年（14 篇）

| 首次发表 | 论文 | 机构或作者 | 脉络 | 层级 | 一句话机制 |
| --- | --- | --- | --- | --- | --- |
| 2025-02-03 | ⭐ [TwinMarket](https://arxiv.org/abs/2502.01506) | Yuzhe Yang、Benyou Wang 等（香港中文大学（深圳）） | 金融市场 | L3 | 将行为金融认知偏差与社交传播耦合进股票市场模拟，自下而上涌现金融泡沫与市场衰退。 |
| 2025-02-11 | [PolicySimEval](https://arxiv.org/abs/2502.07853) | Jiaju Kang 等 | 宏观政策 | L3 评测 | 面向基于主体政策仿真的评测基准，检验模拟系统能否可靠支撑复杂社会政策后果分析。 |
| 2025-02-12 | ⭐ [AgentSociety](https://arxiv.org/abs/2502.08691) | Jinghua Piao、Yong Li 等（清华大学） | 社会仿真 | L3 | 万级主体 × 500 万次交互的城市社会仿真平台，开展 UBI、飓风冲击、极化等五大计算社会实验。 |
| 2025-02-18 | ⭐ [LLM Agents Do Not Replicate Human Market Traders](https://arxiv.org/abs/2502.15800) | Thomas Henning、Colin F. Camerer 等（Caltech） | 金融市场 | L3 祛魅 | 实验金融学反例：单模型与混战市场中的 LLM 均过度“教科书理性”、策略方差低、难以复现人类泡沫。 |
| 2025-04-14 | [SocioVerse](https://arxiv.org/abs/2504.10157) | Xinnong Zhang 等（复旦大学 DISC 等） | 社会仿真 | L3 | 结合 LLM 智能体与千万级真实用户画像池的社会仿真世界模型，覆盖经济、政治与媒体场景。 |
| 2025-05-12 | [YuLan-OneSim](https://arxiv.org/abs/2505.07581) | Lei Wang 等（中国人民大学 GSAI） | 社会仿真 | L3 | 无代码场景构建与分布式执行的大规模社会仿真器，支持十万级 LLM 主体跨社科实验。 |
| 2025-05-12 | [Lab GenAI Market Experiments](https://arxiv.org/abs/2505.07457) | R. Maria del Rio-Chanona、Marco Pangallo、Cars Hommes | 金融市场 | L3 祛魅 | 在带动态价格反馈的实验室市场范式中检验 LLM 智能体是否能复现人类预期形成与市场动力学。 |
| 2025-06-03 | [TaxAgent](https://arxiv.org/abs/2506.02838) | Jizhou Wang 等（ICME 2025 Oral） | 宏观政策 | L5 | 用 LLM 规划者在多智能体经济体中自适应设计财政税收政策，改善收入分配与增长权衡。 |
| 2025-06-13 | ⭐ [EconGym](https://arxiv.org/abs/2506.12110) | Qirui Mi、Bo An、Jun Wang、Haifeng Zhang 等（中科院自动化所 / 北大 / NTU） | 宏观政策 | L5 | 11 类异质经济角色 × 25+ 政策协调任务 × 万级主体测试床，验证经典经济先验与 AI 混合策略最优。 |
| 2025-06-29 | [Corrupted by Reasoning](https://arxiv.org/abs/2506.23276) | David Guzman Piedrahita 等（COLM 2025） | 经济博弈 | L5 祛魅 | 揭示具备长链推理能力的模型在公共物品博弈中反而更倾向搭便车（free-riding），破坏群体合作。 |
| 2025-07-21 | ⭐ [LLM Economist](https://arxiv.org/abs/2507.15815) | Seth Karten、Chi Jin 等（Princeton 等） | 宏观政策 | L5 | 美国人口普查采样工人 + 上下文 RL 规划者演化分段边际税率，逼近 Stackelberg 均衡并支持投票治理。 |
| 2025-10-01 | [SimCity](https://arxiv.org/abs/2510.01297) | Yeqi Feng 等 | 宏观政策 | L5 | 面向城市发展与可解释宏观经济的多智能体 LLM 仿真框架，刻画土地、建筑与丰富主体交互。 |
| 2025-10-06 | [QuantAgents](https://arxiv.org/abs/2510.04643) | Xiangyu Li 等（EMNLP 2025） | 金融市场 | L4 | 将机构级模拟交易闭环融入多智能体金融系统，在策略迭代中引入真实感市场反馈。 |
| 2025-11-03 | [JaxMARL-HFT](https://arxiv.org/abs/2511.02136) | Valentin Mohl 等 | 金融市场 | L2/L4 | GPU/JAX 加速的大规模高频交易与逐笔订单（MBO）多智能体强化学习环境。 |

### 2025 年末–2026 年（23 篇）

| 首次发表 | 论文 | 机构或作者 | 脉络 | 层级 | 一句话机制 |
| --- | --- | --- | --- | --- | --- |
| 2025-11-17 | [LAMP (Think, Speak, Decide)](https://arxiv.org/abs/2511.12876) | Heyang Ma、Qirui Mi 等（AAAI 2026 扩展版） | 宏观政策 | L4 | 语言增强多智能体强化学习，把价格/税收结构信号与同伴对话、媒体叙事结合进经济决策。 |
| 2026-01 | ⭐ [Economic World Models and Data-Driven Generative Equilibria](https://doi.org/10.2139/ssrn.6559940) | Lin William Cong（Cornell / NTU，SSRN） | EWM 前沿 | 理论纲领 | 从现代经济学视角系统阐释 Economic World Models 与数据驱动生成式均衡（Generative Equilibria）理论。 |
| 2026-02-01 | [FinEvo](https://arxiv.org/abs/2602.00948) | Mingxi Zou 等 | 金融市场 | L3/L4 | 提出生态市场博弈，让规则/DL/RL/LLM 策略在共享市场中经选择、创新与扰动演化，取代静态孤立回测。 |
| 2026-02-10 | [EcoGym](https://arxiv.org/abs/2602.09514) | Xavier Hu 等 | 经济博弈 | L3 评测 | 面向持续交互经济环境的长程规划与执行（Plan-and-Execute）LLM 评测基准。 |
| 2026-02-11 | [AIvilization v0](https://arxiv.org/abs/2602.10429) | Wenkai Fan 等 | 社会仿真 | L4 | 公开部署的资源受限大规模人工社会沙盒，采用统一 LLM 智能体架构与自适应人格档案维持长程自治。 |
| 2026-03-18 | [MALLES](https://arxiv.org/abs/2603.17694) | Yusen Wu、Yiran Liu、Xiaotie Deng（北京大学等） | 经济博弈 | L3 | 结合消费者偏好对齐的多智能体 LLM 经济沙盒，应对高维多模态与组合数据稀疏市场模拟。 |
| 2026-03-21 | [Profit is the Red Team](https://arxiv.org/abs/2603.20925) | Shouqiao Wang 等 | 经济博弈 | L3 安全 | 在战略经济交互中将“逐利对手”作为红队，压力测试 Agent 在对手操纵外部信息与工具输出时的鲁棒性。 |
| 2026-04-07 | [Market-Bench](https://arxiv.org/abs/2604.05523) | Yushuo Zheng 等 | 金融市场 | L3 评测 | 围绕资源管理与贸易竞争的综合经济基准，系统评估大语言模型在动态市场博弈中的表现。 |
| 2026-04-08 | [AgentCity](https://arxiv.org/abs/2604.07007) | Anbang Ruan、Xing Zhang | EWM 前沿 | L5 | 针对跨主体自治智能体经济体提出“三权分立”式宪法治理架构，探索去中心化交易与委派监管。 |
| 2026-04-12 | [Diversity Without Fidelity](https://arxiv.org/abs/2604.11840) | Sandro Andric | 经济博弈 | L3 祛魅 | 揭示多智能体 LLM 谈判仿真中的“求解器-采样器错配”：推理增强模型提升解题力，却破坏人类行为保真度。 |
| 2026-04-20 | [Prompt Optimization Enables Stable Algorithmic Collusion](https://arxiv.org/abs/2604.17774) | Yingtao Tian | 经济博弈 | L4 安全 | 证明自动 Prompt 优化会让市场中的 LLM 智能体演化出更稳定的超竞争高价算法合谋。 |
| 2026-04-30 | [AgentEconomist](https://arxiv.org/abs/2604.27725) | Jiaju Chen、Jinghua Piao 等（清华大学等） | EWM 前沿 | L3/L4 工具 | 端到端科研智能体系统，将经济学直觉与假设自动转化为可执行的计算多智能体仿真实验。 |
| 2026-05-19 | [Agentic Trading](https://arxiv.org/abs/2605.19337) | Yihan Xia 等 | 金融市场 | 综述 | 系统综述 LLM 闭环交易智能体与多智能体金融市场风洞，重点剖析交易摩擦、拥挤与闪崩风险。 |
| 2026-06-16 | [SaMAS](https://arxiv.org/abs/2606.20720) | Zhimei Chen、Mu Chen（ICASSP 2026） | 宏观政策 | L3 | 情境感知 LLM 生成式经济仿真系统，融合宏观结构模式与微观动力学以提升波动真实感与拐点预测。 |
| 2026-07-30 | [Dynamic Multi-Attribute Auction Benchmark](https://arxiv.org/abs/2608.00102) | Shimaa Ahmed 等 | 经济博弈 | L3 评测 | 面向智能体商业（Agentic Commerce）的动态多属性拍卖基准，检验 LLM 代客竞价与定价能力。 |
| 2026-08-04 | ⭐ [MatrAIx](https://arxiv.org/abs/2608.04205) | Xiaomin Li、Yuexing Hao、Dawn Song、Asu Ozdaglar 等（Harvard / MIT / Stanford / Berkeley 等 93 人） | 社会仿真 | 人口底座 | 83 亿（开源 100 万）× 1,290 维 Persona 人口库 + 四环境 1,010 任务模拟用户评测；坦承跨模型结论剧烈漂移且个体 $\kappa \approx 0$。 |
| 2026-08-06 | ⭐ [From Economic Agents to Agentic Economies](https://arxiv.org/abs/2608.06020) | Jiale Han、Dacheng Tao、Benyou Wang、Lin William Cong 等（港中深 / NTU / Cornell） | EWM 前沿 | **总纲** | EWM 系统蓝图与 737 篇全景实证综述，提出 L1–L6 能力阶梯、五波工程范式与四层模块化运行时架构。 |
| 2026-09-07 | [PspMAS](https://arxiv.org/abs/2609.08033) | Zhimei Chen 等（Findings of EMNLP 2026） | 宏观政策 | L3 规模化 | 引入行为经济学前景理论（Prospect Theory）分离心理状态追踪与语义推理，缓解大规模经济仿真 Token 与同质化瓶颈。 |
| 2026-10 | ⭐ [WonderEcon](https://aclanthology.org/2026.emnlp-demos.77/) | Jing Qian、Jiale Han、Benyou Wang 等（**EMNLP 2026 Best Demo Paper**） | EWM 前沿 | L6 | 五大市场交互式 LLM 宏观经济系统 + 四步自然语言报价流水线 + 人类接管反事实对比引擎。 |
| 2026-10-20 | ⭐ [S²-MAS](https://arxiv.org/abs/2610.27746) | Yang Li、Ye Luo 等 | EWM 前沿 | L4 规模化 | 5 亿合成家庭画像 + 显式月度账本 + 专训小模型策略，14 GPU 约 4 小时模拟 1,200 万家庭 2.88 亿账本状态。 |
| 2026-10-20 | ⭐ [JaxMARL-BC](https://arxiv.org/abs/2610.28907) | Daniele Montagnani、Aldo Glielmo 等 | 宏观政策 | L2/L4 | JAX 加速秒级商业周期 MARL（提速 75×–724×），支持 20 万独立学习家庭并验证收敛至经典 DSGE 极限。 |
| 2026-11-05 | ⭐ [Empirical Information Design for Multi-Agent LLM Economies](https://arxiv.org/abs/2611.07667) | Mete Erdogan、Mirac Suzgun 等（Stanford 等） | EWM 前沿 | L5 | 在双向拍卖多智能体 LLM 经济体中实证研究信息披露策略（透明 vs 保密）对福利、成交与议价均衡的影响。 |
| 2026-11-24 | ⭐ [Economic World Model](https://arxiv.org/abs/2611.32663) | Qirui Mi、Yujia Ming、Bo Li、Haifeng Zhang（中科院自动化所等） | EWM 前沿 | L5/L6 | 微观家庭数据学策略 + 宏观数据校准结构转移；消费分布重合度 94.9%，疫情反事实规划提升模拟 GDP +10.29%。 |
