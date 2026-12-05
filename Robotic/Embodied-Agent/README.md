# Robotic / Embodied-Agent（具身 Agent：底座、Harness、RSI 与评测）

本目录收录 **具身 Agent** 方向的论文：不再只看「训一个 VLA 输出动作」，而是看**基础模型 + Harness** 怎样在物理世界里规划、调用工具、写代码控制机器人、自我改进，以及这些系统怎样被评测（2026-12-06 新建，收录 34 篇，全部为基础收录卡片）。

**为什么单开一个子方向**：2026-09 GPT-6 Astra 发布后，「前沿模型 + 具身 Harness」（Robot-Use Agent，RUA）在 RoboDojo 等榜单上迅速超过 VLA / WAM；同期字节、腾讯、阿里、小米、理想、Google DeepMind 都发布了面向物理世界 Agent 的「具身大脑」。这些工作既不是 VLA 策略本身（[VLA-WM](../VLA-WM/)），也不是推理加速（[VLA-RTC](../VLA-RTC/)），所以单独归档。

**边界**：VLA 策略、视频 / 隐空间世界模型、过程奖励与 RL 训练系统仍进 [VLA-WM](../VLA-WM/)；通用视频生成底座进 [Agent/Foundation-Models/Video-Generation](../../Agent/Foundation-Models/Video-Generation/)；纯数字环境（网页 / 桌面 / 终端）的 Agent 进 [Agent/](../../Agent/) 各子方向。本目录与 [Agent/Harness](../../Agent/Harness/)、[Agent/RSI](../../Agent/RSI/)、[Agent/Tool-Use](../../Agent/Tool-Use/)、[Agent/Memory](../../Agent/Memory/) 是「数字版 ↔ 具身版」的对照关系。

## RoboDojo 官方榜快照（2026-12-05）

官方站 [robodojo-benchmark.com](http://robodojo-benchmark.com/) 是前端渲染页面，下表数字经 [Benchmark Almanac](https://www.benchmarkalmanac.com/benchmarks/robodojo/) 转录官方榜（共 81 条，按成功率排序）；论文自报数字以各卡片为准，两者口径不同（见 [RSIJudge-Criteria-Exposure](./%5BArxiv%202611.08318%5D%20RSIJudge-Criteria-Exposure%20%28%E5%8C%97%E5%A4%A7%29/)）。

| 排名 | 条目 | 成功率 | 类型 | 本目录卡片 |
|---|---|---|---|---|
| 1 | HexaShell | 89.8% | RUA（编码 Agent + 薄 Harness） | [HexaShell](./%5BArxiv%202610.23479%5D%20HexaShell%20%28HexaFuture%29%20%E2%AD%90/) |
| 2 | Mibot-RUA | 83.9% | RUA | 暂无公开论文 |
| 3 | BennuFork | 80.1% | RUA | 暂无公开论文 |
| 4 | SOLVE | 79.5% | RUA（稀疏关键位姿） | [SOLVE](./%5BArxiv%202611.34750%5D%20SOLVE%20%28%E6%B8%85%E5%8D%8E-NVIDIA%29%20%E2%AD%90/) |
| 5 | ME_Brain_RSI | 77.2% | 具身大脑 + RSI | [ME-Brain-1.0](./%5BArxiv%202609.24271%20TR%5D%20ME-Brain-1.0%20%28%E7%90%86%E6%83%B3%E6%B1%BD%E8%BD%A6%29%20%E2%AD%90/) |
| 6 | Q0-Preview | 73.2% | — | 暂无公开论文 |
| 7 | Agent-as-Policy | 63.5% | RUA | 暂无公开论文 |
| 8 | GO-3 Nano Preview | 62.0% | — | 暂无公开论文 |
| 9 | SenseNova-RoboRSI | 57.1% | RUA + RSI | [Has-GPT-6-Astra-Embodied](./%5BArxiv%202610.22471%20TR%5D%20Has-GPT-6-Astra-Embodied%20%28%E5%95%86%E6%B1%A4%29%20%E2%AD%90/) |
| 10 | PyRUA-Lean | 53.9% | RUA（代码 cell） | [PyRUA-Lean](./%5BArxiv%202610.01939%5D%20PyRUA-Lean%20%28%E5%8C%97%E5%A4%A7-NUS-NVIDIA%29%20%E2%AD%90/) |
| 14 | Era0 | 43.8% | VLA（纯策略最高） | — |
| 32 | GPT-6 Astra（裸跑） | 27.6% | LLM 当策略 | [Astra-on-RoboDojo](./%5BArxiv%202609.24170%5D%20Astra-on-RoboDojo%20%28RoboDojo-%E6%B8%AF%E5%A4%A7-%E6%B8%85%E5%8D%8E%29/) |
| 37 | Xiaomi-Robotics-1 | 20.1% | VLA | — |
| 47 | π0.5 | 11.4% | VLA | [π0.5](../VLA-WM/%5BCoRL%202025%20Oral%5D%20pi0.5%20%28PI%29%20%E2%9C%85%E2%AD%90/) |

另：第三方榜 Scholar Compass 收录了论文自报的 [PyRUA-REAL](./%5BArxiv%202611.06768%5D%20PyRUA-REAL%20%28%E5%8C%97%E5%A4%A7%29/) 80.73、Auriga 57.74、uni-robot-agent 46.67 等条目。

**一句话读榜**：前 10 名里 RUA 占绝大多数，纯 VLA / WAM 最好约 44%；但 RUA 高分多依赖每任务布局上的探索与工具构建，判据暴露会虚高（[RSIJudge-Criteria-Exposure](./%5BArxiv%202611.08318%5D%20RSIJudge-Criteria-Exposure%20%28%E5%8C%97%E5%A4%A7%29/)），比较时要看清协议。

## A. 具身 Agent 底座 / 具身大脑（8 篇）

大厂与头部团队面向物理世界 Agent 的统一模型：负责规划、进度估计、失败恢复与人机交互，向下编排 VLA 或控制器。

| 论文 | 发表 / ID | 机构 | 核心看点 | 状态 |
|---|---|---|---|---|
| ⭐ [Gemini-Robotics-1.5](./%5BArxiv%202510.03342%20TR%5D%20Gemini-Robotics-1.5%20%28Google%20DeepMind%29%20%E2%AD%90/) | arXiv 2510.03342 (2025-10) TR | Google DeepMind | 高层具身推理模型编排 + 低层 VLA 执行的双层分工 | 基础收录 |
| ⭐ [Robix](./%5BArxiv%202509.01106%20TR%5D%20Robix%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) | arXiv 2509.01106 (2025-09) TR | ByteDance Seed | 把对话、打断与规划统一成一条推理-动作序列，再用 RL 拉一致性 | 基础收录 |
| ⭐ [Hy-Embodied-VLM-1.0](./%5BArxiv%202607.12894%20TR%5D%20Hy-Embodied-VLM-1.0%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2607.12894 (2026-07) TR | Tencent Robotics X / Hunyuan | 以动作为中心的能力分类反推数据配比 | 基础收录 |
| ⭐ [RynnBrain-1.1](./%5BArxiv%202607.17977%20TR%5D%20RynnBrain-1.1%20%28%E9%98%BF%E9%87%8C%E8%BE%BE%E6%91%A9%E9%99%A2%29%20%E2%AD%90/) | arXiv 2607.17977 (2026-07) TR | Alibaba DAMO Academy | 具身大脑权重初始化 VLA 优于通用 VLM 初始化 | 基础收录 |
| ⭐ [OmniBrain-0](./%5BArxiv%202610.36013%20TR%5D%20OmniBrain-0%20%28%E5%B0%8F%E7%B1%B3-%E6%BE%B3%E5%A4%A7-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | arXiv 2610.36013 (2026-10) TR | Xiaomi / University of Macau / Tsinghua | Meta-Agent 把执行证据改写成 rubric 与步级提醒的数据飞轮 | 基础收录 |
| ⭐ [ME-VLM](./%5BArxiv%202609.24526%20TR%5D%20ME-VLM%20%28%E7%90%86%E6%83%B3%E6%B1%BD%E8%BD%A6%29%20%E2%AD%90/) | arXiv 2609.24526 (2026-09) TR | Li Auto | 具身专家与数字 Agent 专家分开 RL、再蒸馏合一 | 基础收录 |
| ⭐ [ME-Brain-1.0](./%5BArxiv%202609.24271%20TR%5D%20ME-Brain-1.0%20%28%E7%90%86%E6%83%B3%E6%B1%BD%E8%BD%A6%29%20%E2%AD%90/) | arXiv 2609.24271 (2026-09) TR | Li Auto | 事件驱动关键帧 + 局部世界预测 + 动作条件记忆调制 | 基础收录 |
| ⭐ [Embodied-R1.5](./%5BArxiv%202606.11324%5D%20Embodied-R1.5%20%28%E5%A4%A9%E5%A4%A7-%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) | arXiv 2606.11324 (2026-06) | Tianjin University / Tencent Hunyuan | PGC 规划-落地-纠错单模型闭环 + 开源 EmbodiedEvalKit | 基础收录 |

## B. 具身 Harness 与 Robot-Use Agent（前沿模型直接当策略）（10 篇）

不训练专用策略，而是给前沿模型配 Harness（动作接口、工具、代码执行、安全闸门），在 RoboDojo 等榜上已超过 VLA / WAM。

| 论文 | 发表 / ID | 机构 | 核心看点 | 状态 |
|---|---|---|---|---|
| ⭐ [Embo-Harness](./%5BArxiv%202611.31201%5D%20Embo-Harness%20%28NTU-%E5%95%86%E6%B1%A4%29%20%E2%AD%90/) | arXiv 2611.31201 (2026-11) | NTU S-Lab / SenseTime Research（Chen Change Loy 组） | 六条 Harness 设计经验（少手工先验、多用原生工具调用，瓶颈在空间目标估计） | 基础收录 |
| ⭐ [Show-Harness](./%5BArxiv%202609.10522%5D%20Show-Harness%20%28NUS%29%20%E2%AD%90/) | arXiv 2609.10522 (2026-09) | NUS Show Lab（Mike Zheng Shou 组） | 语义动作单元 + 确定性本体解释器 | 基础收录 |
| ⭐ [HexaShell](./%5BArxiv%202610.23479%5D%20HexaShell%20%28HexaFuture%29%20%E2%AD%90/) | arXiv 2610.23479 (2026-10) | HexaFuture（hexafuture.ai） | 失败 → 读日志 → 写 / 修工具 → 冻结评测的编码 Agent 循环 | 基础收录 |
| ⭐ [PyRUA-Lean](./%5BArxiv%202610.01939%5D%20PyRUA-Lean%20%28%E5%8C%97%E5%A4%A7-NUS-NVIDIA%29%20%E2%AD%90/) | arXiv 2610.01939 (2026-10) | PKU DAGroup（周大权组）/ NUS / NVIDIA | 代码 cell 本地检查重试、只回传所需观测 | 基础收录 |
| ⭐ [SOLVE](./%5BArxiv%202611.34750%5D%20SOLVE%20%28%E6%B8%85%E5%8D%8E-NVIDIA%29%20%E2%AD%90/) | arXiv 2611.34750 (2026-11) | Tsinghua EE / NVIDIA | 稀疏关键位姿 + 运动规划插值 | 基础收录 |
| [Auriga](./%5BArxiv%202611.01112%20TR%5D%20Auriga/) | arXiv 2611.01112 (2026-10) TR | 未在论文首页披露（Author List 仅列贡献者） | 执行前轨迹预览 + 执行中容差闸门 + 单一准入网关 | 基础收录 |
| ⭐ [uni-robot-agent](./%5BArxiv%202611.01560%5D%20uni-robot-agent%20%28%E6%B8%85%E5%8D%8E-Berkeley%29%20%E2%AD%90/) | arXiv 2611.01560 (2026-11) | Tsinghua（刘知远、丁宁）/ UC Berkeley（Pieter Abbeel） | 开放权重 RUA Harness + 四项能力归因 | 基础收录 |
| [Envisioning-Agentic-Robotics](./%5BArxiv%202611.18359%5D%20Envisioning-Agentic-Robotics%20%28Grid%20Robotics%29/) | arXiv 2611.18359 (2026-11) | Grid Robotics | Embodied System 2 定义 + 模型 / 系统双层评测框架 | 基础收录 |
| [CUA-Embodied-Generalists](./%5BArxiv%202611.09847%5D%20CUA-Embodied-Generalists%20%28CMU%29/) | arXiv 2611.09847 (2026-11) | CMU（Sean Welleck 组） | 把具身环境包装成 GUI 交给 CUA 操作 | 基础收录 |
| [PyRUA-Dex](./%5BArxiv%202611.33144%5D%20PyRUA-Dex%20%28%E5%8C%97%E5%A4%A7%29/) | arXiv 2611.33144 (2026-11) | PKU DAGroup（周大权组）等 | 多 Agent 并行探索 + 蒸馏 Agent 收敛成单一程序 | 基础收录 |

## C. 具身 RSI 与自我改进（5 篇）

编码 Agent 在真机或仿真中自主探索、改代码、沉淀技能，以及对这类高分的口径审计。

| 论文 | 发表 / ID | 机构 | 核心看点 | 状态 |
|---|---|---|---|---|
| ⭐ [ENPIRE](./%5BArxiv%202606.19980%5D%20ENPIRE%20%28NVIDIA-CMU-Berkeley%29%20%E2%AD%90/) | arXiv 2606.19980 (2026-06) | NVIDIA（Jim Fan、Yuke Zhu）/ CMU（Guanya Shi）/ UC Berkeley（Sastry、Ken Goldberg） | 「重置-执行-验证-改进」四模块真机闭环 | 基础收录 |
| ⭐ [RAX](./%5BArxiv%202610.22496%5D%20RAX%20%28%E5%93%88%E4%BD%9B-NVIDIA-Berkeley-MIT-Stanford%29%20%E2%AD%90/) | arXiv 2610.22496 (2026-10) | Harvard / NVIDIA / UC Berkeley / MIT / Stanford | 探索规模与泛化的 scaling 曲线 | 基础收录 |
| [PyRUA-REAL](./%5BArxiv%202611.06768%5D%20PyRUA-REAL%20%28%E5%8C%97%E5%A4%A7%29/) | arXiv 2611.06768 (2026-11) | PKU DAGroup / EngineAI（众擎）/ NUS | 经验 → 持久记忆 + 可执行技能，再脱离 Agent 部署 | 基础收录 |
| [RSIJudge-Criteria-Exposure](./%5BArxiv%202611.08318%5D%20RSIJudge-Criteria-Exposure%20%28%E5%8C%97%E5%A4%A7%29/) | arXiv 2611.08318 (2026-11) | PKU DAGroup / NUS | 把判据暴露给 Agent 会让它过拟合验证器 | 基础收录 |
| ⭐ [SHAPER](./%5BArxiv%202608.11350%5D%20SHAPER%20%28Microsoft-%E4%B8%9C%E5%8C%97%E5%A4%A7%E5%AD%A6%29%20%E2%AD%90/) | arXiv 2608.11350 (2026-08) | Microsoft Research / Northeastern University（东北大学） | 冻结模型同时当规划器和优化器，演化 Skill + Harness | 基础收录 |

## D. 具身工具调用与数据生成（3 篇）

VLA 与工具的两种组合方式（VLA 调工具 / VLA 当工具），以及由 Agent 接替遥操作员造数。

| 论文 | 发表 / ID | 机构 | 核心看点 | 状态 |
|---|---|---|---|---|
| [ART-VLA-Tool-Use](./%5BArxiv%202608.14047%5D%20ART-VLA-Tool-Use%20%28Astribot-%E6%B8%85%E5%8D%8E-%E6%B8%AF%E4%B8%AD%E6%96%87%29/) | arXiv 2608.14047 (2026-08) | Astribot（星尘智能）/ Tsinghua / CUHK | 用工具缩小 VLA 的动作解空间 | 基础收录 |
| [VLAs-as-Tools](./%5BArxiv%202605.13119%5D%20VLAs-as-Tools%20%28%E4%B8%8A%E4%BA%A4%29/) | arXiv 2605.13119 (2026-05) | SJTU（陈思衡组）/ 中关村学院 / 北航 | VLA 当可调用工具 + 进度反馈触发重规划 | 基础收录 |
| [PyRUA-DataFarm](./%5BArxiv%202611.05320%5D%20PyRUA-DataFarm%20%28%E5%8C%97%E5%A4%A7%29/) | arXiv 2611.05320 (2026-11) | PKU DAGroup（周大权组）等 | Agent 写仿真 + 视频模型渲染真实感 + 独立裁判把关 | 基础收录 |

## E. 具身 Agent 评测基准（6 篇）

统一的仿真 + 真机榜单、LLM 当策略的评测，以及持续学习、长程记忆与失败模式基准。

| 论文 | 发表 / ID | 机构 | 核心看点 | 状态 |
|---|---|---|---|---|
| ⭐ [RoboDojo](./%5BArxiv%202607.04434%5D%20RoboDojo%20%28%E6%B8%AF%E5%A4%A7-Berkeley-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | arXiv 2607.04434 (2026-07) | HKU MMLab / UC Berkeley / Tsinghua 等（RoboDojo team） | VLA / WAM 与 Agent、仿真与真机同榜比较 | 基础收录 |
| [Astra-on-RoboDojo](./%5BArxiv%202609.24170%5D%20Astra-on-RoboDojo%20%28RoboDojo-%E6%B8%AF%E5%A4%A7-%E6%B8%85%E5%8D%8E%29/) | arXiv 2609.24170 (2026-09) | RoboProbe / RoboDojo / HKU / Tsinghua / UC Berkeley / Princeton | 「语义强、精度弱」的能力画像 | 基础收录 |
| ⭐ [Has-GPT-6-Astra-Embodied](./%5BArxiv%202610.22471%20TR%5D%20Has-GPT-6-Astra-Embodied%20%28%E5%95%86%E6%B1%A4%29%20%E2%AD%90/) | arXiv 2610.22471 (2026-10) TR | SenseTime SenseNova 牵头的联合研究团队 | 五个开放问题（物理状态验证、不可逆失败恢复等） | 基础收录 |
| [Embodied-Agent-Arena](./%5BArxiv%202610.00854%5D%20Embodied-Agent-Arena%20%28%E6%B8%AF%E7%A7%91%E5%B9%BF-%E6%B8%AF%E4%B8%AD%E6%96%87%29/) | arXiv 2610.00854 (2026-10) | HKUST (GZ) / CUHK / Knowin AI | 「代码修复不等于任务完成、自查会推翻正确判断」等失败分类 | 基础收录 |
| [EmbodiedCLBench](./%5BArxiv%202610.13021%5D%20EmbodiedCLBench%20%28%E5%8C%97%E5%A4%A7-%E9%80%9A%E7%A0%94%E9%99%A2%29/) | arXiv 2610.13021 (2026-10) | PKU 智能学院 / BIGAI（北京通用人工智能研究院）/ HKU | 经验收益不随样本数增长 | 基础收录 |
| [EmbodiedMemory-Bench](./%5BArxiv%202609.28236%5D%20EmbodiedMemory-Bench%20%28%E6%B5%99%E5%A4%A7%29/) | arXiv 2609.28236 (2026-09) | Zhejiang University 等 | 空间 / 事件 / 场景三类具身记忆的划分 | 基础收录 |

## F. 综述与范式文（2 篇）

agentic robots 的地图式综述和从 computer-use 到 robot-use 的统一框架。

| 论文 | 发表 / ID | 机构 | 核心看点 | 状态 |
|---|---|---|---|---|
| ⭐ [Survey-Agentic-Robots](./%5BArxiv%202610.20442%5D%20Survey-Agentic-Robots%20%28%E6%B8%AF%E4%B8%AD%E6%96%87-%E5%A4%8D%E6%97%A6-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) | arXiv 2610.20442 (2026-10) | CUHK MMLab（林达华、岳翔宇）/ Fudan（姜育刚）/ Tsinghua / ZJU / SYSU | Model / Data / Environment / Harness 四域 17 类分类法 | 基础收录 |
| [Survey-MMEA-PAPAV](./%5BArxiv%202610.30108%5D%20Survey-MMEA-PAPAV%20%28NUS%29/) | arXiv 2610.30108 (2026-10) | NUS Show Lab（Mike Zheng Shou 组） | PAPAV 五能力 +「Anticipate / Verify 几乎没人评」的缺口 | 基础收录 |

## 推荐阅读顺序

1. **先看范式**：[Envisioning-Agentic-Robotics](./%5BArxiv%202611.18359%5D%20Envisioning-Agentic-Robotics%20%28Grid%20Robotics%29/) → [Survey-Agentic-Robots](./%5BArxiv%202610.20442%5D%20Survey-Agentic-Robots%20%28%E6%B8%AF%E4%B8%AD%E6%96%87-%E5%A4%8D%E6%97%A6-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/)（四域 17 类地图）。
2. **再看榜单与基线**：[RoboDojo](./%5BArxiv%202607.04434%5D%20RoboDojo%20%28%E6%B8%AF%E5%A4%A7-Berkeley-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) → [Astra-on-RoboDojo](./%5BArxiv%202609.24170%5D%20Astra-on-RoboDojo%20%28RoboDojo-%E6%B8%AF%E5%A4%A7-%E6%B8%85%E5%8D%8E%29/) → [Has-GPT-6-Astra-Embodied](./%5BArxiv%202610.22471%20TR%5D%20Has-GPT-6-Astra-Embodied%20%28%E5%95%86%E6%B1%A4%29%20%E2%AD%90/)。
3. **Harness 设计**：[Embo-Harness](./%5BArxiv%202611.31201%5D%20Embo-Harness%20%28NTU-%E5%95%86%E6%B1%A4%29%20%E2%AD%90/)（六条经验）→ [HexaShell](./%5BArxiv%202610.23479%5D%20HexaShell%20%28HexaFuture%29%20%E2%AD%90/) / [PyRUA-Lean](./%5BArxiv%202610.01939%5D%20PyRUA-Lean%20%28%E5%8C%97%E5%A4%A7-NUS-NVIDIA%29%20%E2%AD%90/) / [SOLVE](./%5BArxiv%202611.34750%5D%20SOLVE%20%28%E6%B8%85%E5%8D%8E-NVIDIA%29%20%E2%AD%90/)（三种动作接口）。
4. **具身 RSI**：[ENPIRE](./%5BArxiv%202606.19980%5D%20ENPIRE%20%28NVIDIA-CMU-Berkeley%29%20%E2%AD%90/) → [RAX](./%5BArxiv%202610.22496%5D%20RAX%20%28%E5%93%88%E4%BD%9B-NVIDIA-Berkeley-MIT-Stanford%29%20%E2%AD%90/) → [RSIJudge-Criteria-Exposure](./%5BArxiv%202611.08318%5D%20RSIJudge-Criteria-Exposure%20%28%E5%8C%97%E5%A4%A7%29/)（先看祛魅再信高分）。
5. **大厂底座**：[Gemini-Robotics-1.5](./%5BArxiv%202510.03342%20TR%5D%20Gemini-Robotics-1.5%20%28Google%20DeepMind%29%20%E2%AD%90/) → [Robix](./%5BArxiv%202509.01106%20TR%5D%20Robix%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) → [OmniBrain-0](./%5BArxiv%202610.36013%20TR%5D%20OmniBrain-0%20%28%E5%B0%8F%E7%B1%B3-%E6%BE%B3%E5%A4%A7-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) / [ME-Brain-1.0](./%5BArxiv%202609.24271%20TR%5D%20ME-Brain-1.0%20%28%E7%90%86%E6%83%B3%E6%B1%BD%E8%BD%A6%29%20%E2%AD%90/)。

## 北大 PyRUA 系列（DAGroup，周大权组）

[PyRUA-Lean](./%5BArxiv%202610.01939%5D%20PyRUA-Lean%20%28%E5%8C%97%E5%A4%A7-NUS-NVIDIA%29%20%E2%AD%90/)（框架，2610）→ [PyRUA-DataFarm](./%5BArxiv%202611.05320%5D%20PyRUA-DataFarm%20%28%E5%8C%97%E5%A4%A7%29/)（Agent 造数，2611）→ [PyRUA-REAL](./%5BArxiv%202611.06768%5D%20PyRUA-REAL%20%28%E5%8C%97%E5%A4%A7%29/)（真机 RSI，2611）→ [RSIJudge-Criteria-Exposure](./%5BArxiv%202611.08318%5D%20RSIJudge-Criteria-Exposure%20%28%E5%8C%97%E5%A4%A7%29/)（判据暴露审计，2611）→ [PyRUA-Dex](./%5BArxiv%202611.33144%5D%20PyRUA-Dex%20%28%E5%8C%97%E5%A4%A7%29/)（灵巧双手，2611）。

## 备选（检索到但本轮未收）

RynnBrain 1.0 `2602.14979`、PhysBrain 1.5 `2609.14973`、ACE-Brain-0.5 `2607.04426`、OpenRUA `2610.02459`、EMHO `2610.08432`、Grounded RSI of Robot Agents `2611.39595`、SkillWeaver `2609.36171`、CoachSI `2611.25529`、ReflexMem `2611.38435`、WorldLines `2606.18847`、Video Generation Meets Agent Harness `2610.40191`、EVA `2611.39809`；RUA 相关：JustRUA `2611.16009`、Galbot Astra 评测 `2609.38537`、KnowinAgent-for-RoboDojo `2612.01893`、ManipISA `2612.05002`（NTU）、Fast-RUA `2612.06021`、SEEK `2611.33915`（NTU-MSR）、EmbodiedEvo `2610.18867`、RoboRSI `2610.12424`（上交）、具身进展元分析 `2611.37509`（NUS-MIT）。可补进 [VLA-WM](../VLA-WM/) 的大厂 VLA：Xiaomi-Robotics-1 `2607.15330`、Meituan-Robotics-0 `2611.08577`、Gemini 策略的 Veo 世界模拟器评测 `2512.10675`。

## 来源

2026-12-05 / 12-06 用 `opencli arxiv search` 检索 27 组关键词，`opencli hf paper` 取 HF 热度，arXiv HTML 首页核对机构；RoboDojo 榜单见上文说明。
