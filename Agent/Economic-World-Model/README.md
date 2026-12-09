# Economic World Model（经济世界模型与多智能体仿真）路线图

本目录收录 **Economic World Models（EWM）、多智能体社会/宏观/金融市场仿真、机制共演化与 Sim-to-Real 经济数字孪生** 的核心论文与全景文献时间线。单 Agent 金融交易决策与金融工作流基准分别见 [Agent/Domain-Agent](../Domain-Agent/) 与 [Agent/Evaluation-Benchmark](../Evaluation-Benchmark/)；具身物理世界模型见 [Embodied-AI/VLA-WM](../../Embodied-AI/VLA-WM/)。

- **全景文献时间线（57 篇，2019–2026-11-24，全部经 arXiv / ACL Anthology / DOI 核验，含 `⭐` 21 篇代表作精选）**：[TIMELINE.md](./TIMELINE.md)
- **外部权威文献表参考**：[FreedomIntelligence/Awesome-Economic-World-Models](https://github.com/FreedomIntelligence/Awesome-Economic-World-Models)（`arXiv:2608.06020` 配套维护的 737 篇 EWM 实证文献库）

> Zotero 同步状态（2026-12-02）：本目录已收录 **21 篇**重点论文卡片（其中 `MatrAIx` 已完成通读与红框图解，其余 20 篇为基础收录）；由于本机 Zotero 桌面端当前未启动，待打开后按 [zotero/README.md](../../zotero/README.md) 建 `Economic-World-Model` collection 并用 `zot.py add-arxiv` / `add-doi` 补建条目与对应标签。

## 🪜 EWM L1–L6 能力阶梯 × 研究空白速查

参考系统蓝图 [Agentic-Economies-Blueprint](./%5BArxiv%202608.06020%5D%20Agentic-Economies-Blueprint%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-NTU-Cornell%29%20%E2%AD%90/)（`2608.06020`），按「主体能力 × 制度演化 × 现实对齐」三轴定位现有文献与真正的研究空白：

| 级别 | 主体能力 | 经济世界 / 制度规则 | 现实对齐 | 本目录代表论文 | 现状判断 |
| --- | --- | --- | --- | --- | --- |
| **L1** | 固定规则主体（经典 ABM） | 固定规则；内生价格/均衡 | 离线 | [ABIDES](./%5BArxiv%201904.12066%5D%20ABIDES%20%28Georgia%20Tech%29%20%E2%AD%90/) | 撮合/延迟基础设施成熟，缺少异质语义推理 |
| **L2** | 自适应算法 / RL 主体 | 固定规则 | 离线 | [JaxMARL-BC](./%5BArxiv%202610.28907%5D%20JaxMARL-BC%20%E2%AD%90/) | JAX 向量化已可秒级跑 20 万家庭，对齐 DSGE 极限 |
| **L3** | 具信念、记忆与推理的 LLM 主体 | 固定规则 | 离线 | [Generative-Agents](./%5BUIST%202023%5D%20Generative-Agents%20%28Stanford-Google%29%20%E2%AD%90/)、[EconAgent](./%5BACL%202024%5D%20EconAgent%20%28%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/)、[StockAgent](./%5BACM%20TIST%202026%5D%20StockAgent%20%28%E5%8C%97%E5%A4%A7%29/)、[TwinMarket](./%5BArxiv%202502.01506%5D%20TwinMarket%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1%29%20%E2%AD%90/)、[AgentSociety](./%5BArxiv%202502.08691%5D%20AgentSociety%20%28%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | **当前最拥挤区间**；易暴露“超理性”与缺少硬清算反击 |
| **L4** | 主体跨轮持续习得策略、技能与惯例 | 固定规则 | 离线 | [FinEvo](./%5BArxiv%202602.00948%5D%20FinEvo/)、[S2-MAS](./%5BArxiv%202610.27746%5D%20S2-MAS%20%E2%AD%90/) | 生态策略演化与微数据策略学习开始成型 |
| **L5** | 自适应 / 自治 / 自进化主体 | **制度、税制与市场机制内生演化** | 离线 | [AI-Economist](./%5BScience%20Advances%202022%5D%20AI-Economist%20%28Salesforce-Harvard%29%20%E2%AD%90/)、[EconGym](./%5BArxiv%202506.12110%5D%20EconGym%20%28%E4%B8%AD%E7%A7%91%E9%99%A2-%E5%8C%97%E5%A4%A7-NTU%29%20%E2%AD%90/)、[LLM-Economist](./%5BArxiv%202507.15815%5D%20LLM-Economist%20%28Princeton%29%20%E2%AD%90/) | **高价值空白区**：LLM 制度共演化与防套利刚起步 |
| **L6** | 自适应 EWM 运行时 | 内生演化世界 | **在线持续对齐真实观测** | [WonderEcon](./%5BEMNLP%202026%5D%20WonderEcon%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1%29%20%E2%AD%90/)、[Economic-World-Model](./%5BArxiv%202611.32663%5D%20Economic-World-Model%20%28%E4%B8%AD%E7%A7%91%E9%99%A2%29%20%E2%AD%90/) | **核心前沿**：微宏观实证对齐与 Sim-to-Real 仍稀缺 |

## ⭐ 核心可借鉴机制与避坑速查（痛点 × 做法 × 对我们的用法）

| 可借机制 / 关键教训 | 来源论文 | 解决什么问题 | 核心做法 | 对我们做 EWM 研究与评测的直接用法 |
| --- | --- | --- | --- | --- |
| **1. 认知骨架与环境仲裁解耦（GM 模式）** | [Generative-Agents](./%5BUIST%202023%5D%20Generative-Agents%20%28Stanford-Google%29%20%E2%AD%90/) / [Concordia](./%5BArxiv%202312.03664%5D%20Concordia%20%28DeepMind%29%20%E2%AD%90/) / [WonderEcon](./%5BEMNLP%202026%5D%20WonderEcon%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1%29%20%E2%AD%90/) | 纯聊天式小镇缺少硬约束，Agent 随口编造交易与余额导致世界崩坏 | 个体走「记忆流/观察 → 信念 → 报价 → 动作」流水线；由独立 **Game Master / 确定性清算引擎** 做可行性校验、撮合与记账 | 搭金融或城市 EWM 时，把 LLM 限制在“生成结构化意图与信念”，预算、订单簿、清算与会计恒等式全部交由确定性引擎强制执行 |
| **2. 真人深访校准与“超理性”红线** | [Generative-Agent-1000](./%5BArxiv%202411.10109%5D%20Generative-Agent-1000%20%28Stanford-DeepMind%29%20%E2%AD%90/) / [LLM-Not-Human-Traders](./%5BArxiv%202502.15800%5D%20LLM-Not-Human-Traders%20%28Caltech%29%20%E2%AD%90/) | 人口统计 Prompt 产生方差压缩与刻板印象；纯 LLM 交易者过于“教科书理性”不会形成真实泡沫 | 1,052 人两小时深访+问卷可把 GSS 分布失真缩小 53.5%，**但仍无法消除经济博弈超理性**；实验金融范式直接量化泡沫与策略方差缺口 | 立项防踩坑第一铁律：**不能仅靠 Prompt 人设宣称“模拟真实经济人”**；必须用真实微数据校准，并在评测里加入方差、泡沫与非理性偏差测试 |
| **3. 双层机制共演化（Stackelberg 博弈）** | [AI-Economist](./%5BScience%20Advances%202022%5D%20AI-Economist%20%28Salesforce-Harvard%29%20%E2%AD%90/) / [LLM-Economist](./%5BArxiv%202507.15815%5D%20LLM-Economist%20%28Princeton%29%20%E2%AD%90/) | 静态政策在真实世界会被理性主体迅速“避税/套利刷爆” | 底层异质主体优化个体效用，顶层规划者用双层 MARL 或上下文 RL 动态演化税制/机制参数，逼近 Stackelberg 均衡 | 做 L5 论文的核心抓手：把规则/费率/风控参数本身建成演化对象，把“底层的套利攻击能力”当作检验制度稳健性的压力测试 |
| **4. 微观数据策略 + 宏观结构转移校准** | [Economic-World-Model](./%5BArxiv%202611.32663%5D%20Economic-World-Model%20%28%E4%B8%AD%E7%A7%91%E9%99%A2%29%20%E2%AD%90/) | 纯 LLM 仿真宏观走势漂移严重；纯宏观方程缺少个体异质反事实 | 微观家庭数据学个体策略，宏观数据校准结构转移模型；消费分布重合度达 94.9%，并在举债与疫情冲击反事实中提升规划 GDP +10.29% | 面向 L6 实证对齐的强基线协议：**微观分布重合度 + 宏观时序拟合 + 政策冲击反事实传导**三段式验证缺一不可 |
| **5. 防历史泄漏与生态市场博弈评测** | [StockAgent](./%5BACM%20TIST%202026%5D%20StockAgent%20%28%E5%8C%97%E5%A4%A7%29/) / [FinEvo](./%5BArxiv%202602.00948%5D%20FinEvo/) | 金融大模型容易背诵历史行情，且静态单策略回测测不出对手盘拥挤与反击 | 合成/去标识化资产 + 外生冲击注入堵死记忆泄漏；把规则、DL、RL 与 LLM 策略放进共享市场通过选择/创新/扰动生态演化 | 构建“会反击的经济世界”评测基准时，必须采用**去泄漏合成环境 + 混合异质对手盘生态**，暴露静态高分模型在真实对手盘下的失效 |
| **6. 社会级解耦与 JAX 向量化扩展** | [S2-MAS](./%5BArxiv%202610.27746%5D%20S2-MAS%20%E2%AD%90/) / [JaxMARL-BC](./%5BArxiv%202610.28907%5D%20JaxMARL-BC%20%E2%AD%90/) / [OASIS](./%5BArxiv%202411.11581%5D%20OASIS%20%28%E4%B8%8A%E6%B5%B7AI%20Lab%29%20%E2%AD%90/) | 大模型 API 跑百人以上即面临成本与吞吐爆炸，难以测大规模相变 | 用显式账本 + 专训小模型策略跑千万家庭（14 GPU 4 小时 2.88 亿账本状态），或用 JAX 向量化把 20 万 MARL 家庭加速 75×–724× 并校验 DSGE 极限 | 大规模混合 EWM 架构：背景长尾人群用向量化 RL/专训小模型承载，关键决策者或突发体制转折点才调大模型推理 |

## 重点论文收录（21 篇）

### 主线 A · 社会与人群仿真奠基（6 篇）

| 论文 | 发表 / ID | 机构 / 作者 | EWM 层级 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- | --- |
| ⭐ [Generative Agents](./%5BUIST%202023%5D%20Generative-Agents%20%28Stanford-Google%29%20%E2%AD%90/) | UIST 2023 (`2304.03442`) | **Stanford** / **Google** | L3 起点 | Smallville 25 人 AI 小镇：记忆流—检索—反思—规划，自发社交与活动协同 | 仅基础收录 |
| ⭐ [Concordia](./%5BArxiv%202312.03664%5D%20Concordia%20%28DeepMind%29%20%E2%AD%90/) | arXiv 2312.03664 | **Google DeepMind** | L3 架构 | 生成式 ABM 开源库，引入 **Game Master** 将自由语言意图锚定到物理/社会/数字规则 | 仅基础收录 |
| ⭐ [Generative-Agent-1000](./%5BArxiv%202411.10109%5D%20Generative-Agent-1000%20%28Stanford-DeepMind%29%20%E2%AD%90/) | arXiv 2411.10109 | **Stanford** / **Google DeepMind** 等 | L3→校准 | 1,052 真人两小时深访分身（Simile 前身）：GSS 达 72.8%、失真降 53.5%，**但未消经济博弈超理性** | 仅基础收录 |
| ⭐ [OASIS](./%5BArxiv%202411.11581%5D%20OASIS%20%28%E4%B8%8A%E6%B5%B7AI%20Lab%29%20%E2%AD%90/) | arXiv 2411.11581 | Shanghai AI Lab / CAMEL-AI 等 | L3 规模化 | 百万级开源在线社交网络仿真器（X/Reddit），支持推荐算法与规模相变研究 | 仅基础收录 |
| ⭐ [AgentSociety](./%5BArxiv%202502.08691%5D%20AgentSociety%20%28%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | arXiv 2502.08691 | 清华大学 | L3 城市/政策 | 万级主体 × 500 万交互的城市社会平台，支持问卷/访谈/干预与 UBI 等五大社科实验 | 仅基础收录 |
| ⭐ [MatrAIx](./%5BArxiv%202608.04205%5D%20MatrAIx%20%28Harvard-MIT-Stanford%29%20%E2%9C%85%E2%AD%90/) | arXiv 2608.04205 | **Harvard** / **MIT** / **Stanford** / **UC Berkeley** 等 | 人口底座（非 MAS） | 83 亿（开源 100 万）× 1,290 维 Persona 人口库 + 四环境模拟用户评测；揭示跨模型结论剧烈漂移与 $\kappa \approx 0$ | 已通读（含红框图解） |

### 主线 B · 宏观经济与政策多智能体仿真（5 篇）

| 论文 | 发表 / ID | 机构 / 作者 | EWM 层级 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- | --- |
| ⭐ [AI Economist](./%5BScience%20Advances%202022%5D%20AI-Economist%20%28Salesforce-Harvard%29%20%E2%AD%90/) | Science Advances 2022 (`2108.02755`) | Salesforce / **Harvard** | L5 奠基 | 双层深度 MARL 税制设计：工人涌现避税套利，规划者协同演化出更优非线性税制 | 仅基础收录 |
| ⭐ [Homo Silicus](./%5BArxiv%202301.07543%5D%20Homo-Silicus%20%28MIT%29%20%E2%AD%90/) | arXiv 2301.07543 | **MIT Sloan** / NBER | L3 经济学起源 | 将 LLM 视作“硅基经济人”，低成本复刻多组经典行为经济学实验并分析偏差 | 仅基础收录 |
| ⭐ [EconAgent](./%5BACL%202024%5D%20EconAgent%20%28%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | ACL 2024 (`2310.10436`) | 清华大学 | L3 宏观标杆 | LLM 感知与记忆模块驱动劳动与消费决策，自发涌现菲利普斯曲线等宏观规律 | 仅基础收录 |
| ⭐ [EconGym](./%5BArxiv%202506.12110%5D%20EconGym%20%28%E4%B8%AD%E7%A7%91%E9%99%A2-%E5%8C%97%E5%A4%A7-NTU%29%20%E2%AD%90/) | arXiv 2506.12110 | 中科院自动化所 / 北大 / NTU 等 | L5 测试床 | 11 类经济角色 × 25+ 政策任务 × 万级主体测试床，混合经济先验+AI 策略最优 | 仅基础收录 |
| ⭐ [LLM Economist](./%5BArxiv%202507.15815%5D%20LLM-Economist%20%28Princeton%29%20%E2%AD%90/) | arXiv 2507.15815 | **Princeton** 等 | L5 机制设计 | 人口普查采样工人 + 顶层规划者上下文 RL 演化边际税率，逼近 Stackelberg 均衡 | 仅基础收录 |

### 主线 C · 金融市场与微观结构多智能体仿真（5 篇）

| 论文 | 发表 / ID | 机构 / 作者 | EWM 层级 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- | --- |
| ⭐ [ABIDES](./%5BArxiv%201904.12066%5D%20ABIDES%20%28Georgia%20Tech%29%20%E2%AD%90/) | arXiv 1904.12066 | Georgia Tech / J.P. Morgan | L1/L2 底座 | 仿纳斯达克 ITCH/OUCH 的离散事件限价订单簿仿真器，支持万级交易者与网络延迟 | 仅基础收录 |
| [StockAgent](./%5BACM%20TIST%202026%5D%20StockAgent%20%28%E5%8C%97%E5%A4%A7%29/) | ACM TIST 2026 (`2407.18957`) | Rutgers / 北大等 | L3 股票沙盒 | 合成去泄漏多智能体股市，隔离测试利率、财报、新闻等外部事件对 LLM 交易的影响 | 仅基础收录 |
| ⭐ [TwinMarket](./%5BArxiv%202502.01506%5D%20TwinMarket%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1%29%20%E2%AD%90/) | arXiv 2502.01506 | 香港中文大学（深圳）等 | L3 行为金融 | 耦合认知偏差、情绪传染与市场反馈，自下而上涌现金融泡沫与市场踩踏 | 仅基础收录 |
| ⭐ [LLM-Not-Human-Traders](./%5BArxiv%202502.15800%5D%20LLM-Not-Human-Traders%20%28Caltech%29%20%E2%AD%90/) | arXiv 2502.15800 | Caltech（Colin Camerer 等） | L3 祛魅反例 | 实验金融学检验：LLM 在单/混合市场过度“教科书理性”、方差低、难复现真实泡沫 | 仅基础收录 |
| [FinEvo](./%5BArxiv%202602.00948%5D%20FinEvo/) | arXiv 2602.00948 | Mingxi Zou 等 | L3/L4 生态博弈 | 规则/DL/RL/LLM 混合生态市场博弈，通过选择/创新/扰动揭示静态回测不可见的崩溃与结盟 | 仅基础收录 |

### 主线 D · 2025–2026 Economic World Model 直接前沿（5 篇）

| 论文 | 发表 / ID | 机构 / 作者 | EWM 层级 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- | --- |
| ⭐ [Agentic-Economies-Blueprint](./%5BArxiv%202608.06020%5D%20Agentic-Economies-Blueprint%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-NTU-Cornell%29%20%E2%AD%90/) | arXiv 2608.06020 | 港中深 / NTU / Cornell 等 | **总纲 (L1–L6)** | 737 篇实证综述、L1–L6 阶梯、四层运行时架构、五波工程路径与公开文献库 | 仅基础收录 |
| ⭐ [WonderEcon](./%5BEMNLP%202026%5D%20WonderEcon%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1%29%20%E2%AD%90/) | EMNLP 2026 Best Demo | 港中深等 | L6 交互演示 | 五大市场宏观闭环 + 四步决策链 + 浏览器 Human-in-the-Loop 接管反事实对比 | 仅基础收录 |
| ⭐ [S2-MAS](./%5BArxiv%202610.27746%5D%20S2-MAS%20%E2%AD%90/) | arXiv 2610.27746 | Yang Li / Ye Luo 等 | L4 社会级引擎 | 5 亿合成家庭画像 + 显式账本 + 专训小模型策略，14 GPU 4 小时跑 1,200 万家庭 2.88 亿账本态 | 仅基础收录 |
| ⭐ [JaxMARL-BC](./%5BArxiv%202610.28907%5D%20JaxMARL-BC%20%E2%AD%90/) | arXiv 2610.28907 | Daniele Montagnani 等 | L2/L4 加速底座 | JAX GPU 加速宏观商业周期 MARL（提速 75×–724×），扩展至 20 万家庭并校验 DSGE 极限 | 仅基础收录 |
| ⭐ [Economic-World-Model](./%5BArxiv%202611.32663%5D%20Economic-World-Model%20%28%E4%B8%AD%E7%A7%91%E9%99%A2%29%20%E2%AD%90/) | arXiv 2611.32663 | 中科院自动化所等 | L5/L6 同名新作 | 微观数据学家庭策略 + 宏观数据校准结构转移，消费分布重合 94.9%，疫情规划 GDP +10.29% | 仅基础收录 |

## 推荐阅读顺序

1. **先立坐标系（确立 EWM 边界与缺口）**：`Agentic-Economies-Blueprint`（`2608.06020`）→ `Economic-World-Model`（`2611.32663`）→ `WonderEcon`。
2. **再看“AI 小镇”如何演化与在经济问题上踩坑**：`Generative Agents` → `Concordia` → `Generative-Agent-1000` → `LLM-Not-Human-Traders`（重点对比后两篇关于“经济博弈超理性”的一致警示）。
3. **打通宏观政策与金融市场两条硬约束主干**：
   - 宏观/机制设计线：`Homo Silicus` → `AI Economist` → `EconAgent` → `EconGym` → `LLM Economist`。
   - 金融市场微观结构线：`ABIDES` → `StockAgent` → `TwinMarket` → `FinEvo`。
4. **最后解决工程规模化与实证对齐**：`AgentSociety` / `OASIS` → `S2-MAS` → `JaxMARL-BC`。
5. **横向排查更多细分方向与防撞车**：检索 [TIMELINE.md](./TIMELINE.md)（57 篇全量实查时间线，覆盖拍卖定价、算法合谋、信息设计、政策评测基准、城市治理等最新 2026 预印本）。
