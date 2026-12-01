# Skill Evolution & Code/Agent 自进化路线图

本目录收录 **技能库演化、Agent/Harness 递归自改进（RSI）与 LLM 驱动代码/算法演化（AlphaEvolve 谱系）** 的核心论文。所有条目按「从程序空间搜索奠基 → 工业级源码演化 → 有限预算高样本效率框架 → 代码级自我改写与正则化防过拟合」的演进脉络组织。

> Zotero 同步状态（2026-12-02）：本批 6 篇论文已先在仓库建立基础收录卡；待本机打开 Zotero 桌面端后，按 [zotero/README.md](../../zotero/README.md) 使用 `zot.py add-arxiv` / `add-doi` 补建条目与 `to-read` 标签。

## 第一批核心收录（6 篇）

| 论文 | 发表 / ID | 演化对象 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- |
| [FunSearch](./%5BNature%202024%5D%20FunSearch/) | Nature 2024 | 单个函数程序 | LLM 变异 + 沙盒自动评估器 + 岛屿种群，奠基“搜程序而非搜答案” | 仅基础收录 |
| [AlphaEvolve](./%5BArxiv%202506.13131%5D%20AlphaEvolve/) | arXiv 2506.13131 | 完整工程源码文件 | 大小模型混编 + diff 变异 + MAP-Elites 演化库 + 级联评估 | 已通读（含红框图解） |
| [ShinkaEvolve](./%5BICLR%202026%5D%20ShinkaEvolve/) | ICLR 2026 (`2509.19349`) | 完整程序与算法 | 拒绝采样 + 归档池选择 + 岛屿交叉，专攻低 Token 预算下的高样本效率 | 仅基础收录 |
| [DGM](./%5BArxiv%202505.22954%5D%20DGM/) | arXiv 2505.22954 | Agent 自身源码 | 开放式踏脚石归档 + 自指代码改写，打通编码 Agent 的代码级 RSI | 仅基础收录 |
| [GEPA](./%5BICLR%202026%5D%20GEPA/) | ICLR 2026 Oral (`2507.19457`) | 模块化 Prompt / Skill | 读完整执行轨迹做自然语言反思变异 + 逐题帕累托采样 + 基因重组 | 仅基础收录 |
| [RRSI](./%5BArxiv%202609.24972%5D%20RRSI/) | arXiv 2609.24972 | Agent Harness 源码与指令 | 六项正则化（退火稀疏预算、负证据账本、泄漏预审、噪声地板、Token 自证、剪枝） | 仅基础收录 |

## 推荐阅读顺序

1. **先立直觉**：`FunSearch` → `AlphaEvolve`（理解为什么“演化代码 + 确定性级联评估器”能绕开幻觉并落地真实工程）。
2. **再看个人低预算怎么落地**：`ShinkaEvolve` + `GEPA`（一个解决代码演化的样本效率，一个解决 Prompt/Skill 演化的轨迹反思与帕累托采样）。
3. **最后补全 RSI 与防过拟合纪律**：`DGM` → `RRSI`（理解开放式踏脚石归档的价值，以及为什么无正则自进化必然导致过拟合和 Token 膨胀）。

## 待扩展候选（第二批）

- **代码/领域演化延伸**：`EoH`（ICML 2024）、`ReEvo`（NeurIPS 2024）、`DeepEvolve`（`arXiv:2510.06056`，接入外部文献检索）、`CodeEvolve`（`arXiv:2605.04677`，运行时 Profiler 选热点 + MCTS）、`CogAlpha`（`arXiv:2511.18850`，量化因子代码进化）。
- **Agent / Harness RSI 延伸**：`Hyperagents / DGM-H`（`arXiv:2603.19461`）、`AIDE²`（`arXiv:2609.26457`，公私双层信号防 reward hacking）、`Skill∞`（`arXiv:2610.35434`）、`MESH-Harness`（`arXiv:2610.05300`）、`MASS`（`arXiv:2610.12176`）。
