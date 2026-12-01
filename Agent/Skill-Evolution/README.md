# Skill Evolution & Agent/Code 自进化路线图

本目录收录 **技能库演化、Agent/Harness 递归自改进（RSI）与 LLM 驱动代码/算法演化（AlphaEvolve 谱系）** 的核心论文与完整文献时间线。

- **全景文献时间线（186 篇，2023–2026-11，按首次发表时间排序）**：[TIMELINE.md](./TIMELINE.md)

> Zotero 同步状态（2026-12-02）：本目录首批 12 篇重点论文已先在仓库建立卡片（其中 AlphaEvolve 已完成通读与红框图解）；待本机打开 Zotero 桌面端后，按 [zotero/README.md](../../zotero/README.md) 使用 `zot.py add-arxiv` / `add-doi` 补建条目与对应标签。

## 重点论文收录（12 篇）

### 主线 A · 代码 / 算法演化（AlphaEvolve 谱系，3 篇）

| 论文 | 发表 / ID | 演化对象 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- |
| [FunSearch](./%5BNature%202024%5D%20FunSearch/) | Nature 2024 | 单个函数程序 | LLM 变异 + 沙盒自动评估器 + 岛屿种群，奠基“搜程序而非搜答案” | 仅基础收录 |
| [AlphaEvolve](./%5BArxiv%202506.13131%5D%20AlphaEvolve/) | arXiv 2506.13131 | 完整工程源码文件 | 大小模型混编 + diff 变异 + MAP-Elites 演化库 + 级联评估 | 已通读（含红框图解） |
| [ShinkaEvolve](./%5BICLR%202026%5D%20ShinkaEvolve/) | ICLR 2026 (`2509.19349`) | 完整程序与算法 | 新颖度拒绝采样 + 归档池选择 + 岛屿交叉 + Bandit 选模型 | 仅基础收录 |

### 主线 B · Agent / Skill / Harness 自进化与有效性检验（9 篇）

| 论文 | 发表 / ID | 演化对象 | 核心机制 | 状态 |
| --- | --- | --- | --- | --- |
| [DGM](./%5BArxiv%202505.22954%5D%20DGM/) | arXiv 2505.22954 | Agent 自身源码 | 开放式踏脚石归档 + 自指代码改写，代码级 RSI 代表作 | 仅基础收录 |
| [GEPA](./%5BICLR%202026%5D%20GEPA/) | ICLR 2026 Oral (`2507.19457`) | 模块化 Prompt / Skill | 读完整执行轨迹做自然语言反思变异 + 逐题帕累托采样 + 重组 | 仅基础收录 |
| [ReasoningBank](./%5BICLR%202026%5D%20ReasoningBank/) | ICLR 2026 (`2509.25140`) | 策略经验记忆库 | 测试题流自评成败并提炼通用策略记忆，对照四种经验形式 | 仅基础收录 |
| [Meta-Harness](./%5BArxiv%202603.28052%5D%20Meta-Harness/) | arXiv 2603.28052 | 完整 Harness 源码 | 保留全量历史源码与原始轨迹，由编码 Agent 自主翻日志改代码 | 仅基础收录 |
| [Self-Harness](./%5BArxiv%202606.09498%5D%20Self-Harness/) | arXiv 2606.09498 | 显式声明可编辑面 | 同模型聚类失败证据包、逐处局部改写 + 零退步回归门禁 | 仅基础收录 |
| [Rethinking Harness Evolution](./%5BArxiv%202607.12227%5D%20Rethinking-Harness-Evolution/) | arXiv 2607.12227 | 评测方法论审计 | 等预算简单搜索基线 + 严格三切分测试，检验新题真实净收益 | 仅基础收录 |
| [RRSI](./%5BArxiv%202609.24972%5D%20RRSI/) | arXiv 2609.24972 | Agent Harness 源码与指令 | 六项正则化（退火稀疏、负账本、防泄漏、噪声地板、Token 自证、剪枝） | 仅基础收录 |
| [Harness²](./%5BArxiv%202610.14224%5D%20Harness2/) | arXiv 2610.14224 | 在线无判分器 Harness | 开放世界逐题双轨提议（通用流程 + 领域知识）+ 行为对比合成 + 经验库 | 仅基础收录 |
| [SIM](./%5BArxiv%202611.18856%5D%20SIM/) | arXiv 2611.18856 | 跨模型/跨基准延续演化 | 按根因结构化记录改进理由、预测、实测与出处，缓解换模型负迁移 | 仅基础收录 |

## 推荐阅读顺序

1. **代码演化奠基与省预算架构**：`FunSearch` → `AlphaEvolve` → `ShinkaEvolve`。
2. **Agent 经验记忆与离线 Harness 演化**：`DGM` → `GEPA` → `ReasoningBank` → `Meta-Harness` → `Self-Harness`。
3. **评测祛魅、防过拟合与跨设置迁移**：`Rethinking Harness Evolution` → `RRSI` → `Harness²` → `SIM`。
4. **按主题横查更多文献**：直接检索 [TIMELINE.md](./TIMELINE.md)（186 篇全量时间线，含 `CodeEvolve`、`CogAlpha`、`DeepEvolve`、`Hyperagents`、`AIDE²`、`Skill∞`、`MESH-Harness`、`MASS` 等）。
