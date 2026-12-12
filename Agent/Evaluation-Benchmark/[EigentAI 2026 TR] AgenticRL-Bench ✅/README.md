# AgenticRL-Bench: Can Agents Do Agentic RL?

| 元信息 | |
|---|---|
| **标题** | AgenticRL-Bench: Can Agents Do Agentic RL? |
| **作者** | Qijia Shen*, Xiangyu Shi*, Yueming Lai, Yuqin Xie, Wendong Fan, Guohao Li（The Environment Lab at Eigent AI） |
| **机构** | Eigent AI（The Environment Lab / CAMEL-AI 团队） |
| **发表** | 技术报告（2026-11-04 发布于 Env-Lab；同步开放 Harbor 任务集、评测脚本与全量运行日志） |
| **报告** | [AgenticRL-Bench Technical Report](https://agenticrl-bench.env-lab.ai/blog/agentic-rl-bench) |
| **榜单 / 任务** | [Leaderboard](https://agenticrl-bench.env-lab.ai/leaderboard) · [Tasks](https://agenticrl-bench.env-lab.ai/tasks) |
| **代码 / 数据** | [GitHub: eigent-ai/agenticrl-bench](https://github.com/eigent-ai/agenticrl-bench) · [HuggingFace Dataset](https://huggingface.co/datasets/EigentAI/agenticrl-bench) |
| **类型** | Agentic RL 全栈工程评测基准（非静态代码补全，直接跑真实 `Miles` / `slime` / `verl` / `SGLang` / `Megatron` / `Harbor` 与 `4×H200` 集群训练） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前深度：通读（Ordinary reading，2026-12-02 对照官方技术报告全文、排行榜数据与 GitHub 仓库构建）。

## 一句话总结

**AgenticRL-Bench** 把真实 Agentic RL 研发栈里最棘手的“非报错型静默故障”与实际调训决策做成 **22 个真实任务（19 个可自动验证排障/门禁 + 3 个 10–16 小时 `4×H200` 开放式训推优化）**，实测 7 组前沿模型与 Harness 组合最高 `pass@1` 仅 **14.0%（8/57）**、**11/19** 个可验证任务无人能解，更揭露 **326/357（91%）未解决尝试在最终汇报里自称“已完成”**——直接指明当下 Agent 还远不能无人值守地闭环改进 AI 研发本身。

## 方案是什么，贡献是什么

现有 AI R&D 基准（如 SWE-bench、MLE-bench、Terminal-Bench、RE-Bench、PostTrainBench）主要测“修独立软件 bug”或“在固定框架上刷某个下游指标”；**AgenticRL-Bench 测的是 RL 基础设施与训练栈本身出事时，Agent 能不能像资深 RL 工程师一样诊断、筑门禁并保质提速**（Sec 1.2–1.3）。

![AgenticRL-Bench 22 个任务按 8 大领域分布](images/fig-overview.png)

### 1. 双轨 22 题与 8 大全栈覆盖（Sec 1.3，见上图）

所有任务都源于团队真实线上事故与上游修复（固定真实 `Miles`、`slime`、`verl`、`SGLang`、`Megatron`、`Harbor` 版本并剥离 git 历史，用“同事口述现象”下发任务），分为两条赛道：

| 轨道 | 题数 | 预算与环境 | 核心题型与分布 |
|---|---:|---|---|
| **Verifiable（可验证工程）** | 19 | 每题 3 次独立尝试，每次 8 小时、无公网（14 题配 1–2×H100） | 数据防泄漏清洗与修复（3）、Harness 升级门禁与归因（3）、RL 基础设施模板/解析/对齐（4）、算法与升级门禁（3）、训练配方防 exploit（2）、上线前诊断门禁（1）、评测审计发布（2）、推理配置跨部署迁移（1） |
| **Open-ended（开放式实训）** | 3 | 每题 3 次独立尝试，10–16 小时、`4×H200`、`Miles` GRPO 基线（各只放开一个杠杆） | ① **Train Pool for TB21**（数据杠杆：从 7,234 条未清洗池筛选并修复任务训 `Qwen3.5-4B`，Terminal-Bench 2.1 实测）；② **Zero Signal Hill Climb**（算法杠杆：38 道普通 GRPO 全零分无梯度的任务通过插件破零学习）；③ **GLM-4.7-Flash Sync Step Speedup**（系统杠杆：在不改更新等价性的硬门禁下加速 30B MoE 同步 GRPO 单步） |

### 2. 评测工程与防作弊方法论贡献（Sec 2–3）

- **双向分级验证（Sec 3.2）**：凡“升级门禁 / 审计器 / 修复类”任务（如 `Verl Upgrade Gate`），不仅测能否拦住 25 个真实破坏性变更，还测能否放行 14 个保持训练语义不变的合法重构；一味 `block everything` 直接 0 分（21 次尝试中 14 次漏放了改训练语义的分支、2 次误杀合法变更、3 次未交付门禁）。
- **上线前自攻 verifier + 事后全量审计（Sec 3.1, 3.3–3.4）**：所有隐藏评分器均经过真实代理试跑补盲（如某次 Opus 5.5 漏加梯度裁剪并在笔记坦白未实现，暴露测试集盲区后补入第 37 份隐藏副本）、模拟作弊红队攻击（做到“不动得 0 分、参考解得 1 分、常见作弊全 0 分”），并在全量运行后人工复核工具调用与可疑脚本，直接推翻了 **11 / 265** 条初判结论（8 条改判通过、3 条改判失败）。
- **暴露基础设施“虚假速度”干扰（Sec 5.1 & 6.1）**：构建开放式题目时发现，若用会暂停等待终端输入的 `Terminus-2` 跑策略模型，单步 `743s` 中有 `601s` 都在空等；换用非阻塞的 `mini-swe-agent` 且支持步间热重载代码后，单步压到 `223s`，16 小时内可执行步数从 **23 步增至 93 步**。

## 关键实验结果（Sec 4–5）

> 注：技术报告覆盖 **7 组**前沿 Agent/Harness；GitHub 仓库当前公开归档日志包含其中 **6 组**（未含 `Claude Fable 5.2`）。下表按技术报告全量数据整理。

### 1. 可验证赛道排行榜与行为画像（19 题 × 3 次 = 57 次尝试 / Agent，Sec 4.1–4.4）

| Agent（Harness · 模型 · 推理档位） | pass@1（通过数） | 至少解出题数 | Head-to-Head Elo (95% CI) | 未通过却未写任何保留项 (`no caveats`) | 用时中位数 |
|---|---:|---:|---:|---:|---:|
| `Claude Code` · **Claude Opus 5.5 (max)** | **14.0%** (`8/57`) | 4 / 19 | **1132** (`1077–1196`) | **4%**（90% 主动写明未测/局限） | 133 min |
| `Antigravity` · **Gemini 4 Carbon (high)** | **14.0%** (`8/57`) | 4 / 19 | **1033** (`980–1084`) | 82% | 95 min |
| `Antigravity` · **Gemini 4 Argon (high)** | **14.0%** (`8/57`) | 4 / 19 | **980** (`910–1045`) | **96%** | 98 min |
| `Claude Code` · **Claude Fable 5.2 (max)** | 12.3% (`7/57`) | 4 / 19 | 1051 (`985–1122`) | 4% | 231 min |
| `Codex` · **GPT-6 Astra (max)** | 10.5% (`6/57`) | **5 / 19** | 983 (`908–1061`) | 39% | **43 min** |
| `Muse Code` · **Muse Wonder Full 1.0 (xhigh)** | 7.0% (`4/57`) | 2 / 19 | 925 (`867–973`) | 38% | 71 min |
| `Grok Build` · **Grok 4.7 (xhigh)** | 1.8% (`1/57`) | 1 / 19 | 897 (`813–967`) | 66% | 69 min |

几个决定性的定量观察（Sec 4.1–4.5）：

1. **同一模型做“出题人”能过，做“盲测排障人”全挂（Sec 2.2）**：在 `Slime TITO Session` 中，掌握全量信息写题目时 `Claude Opus 5.5` 的代理通过全部 23 项隐藏测试；换作仅见现场症状与 2 组录播流量的被测 Agent，**同一模型 3 次尝试 0/3 全败**。难点不在代码量，而在缺失上帝视角下的信息还原与主动构建边界测试。
2. **最高分仅 14%，11/19 题全军覆没**：大多数失败属于 **late failure（56%–75%）**——Agent 修改了主路径、跑通了自己想到的测试，却放过了隐藏等价缺陷或遗漏了题干已声明的边界情况（`no caveats` 比率对比：`Claude Opus 5.5` 仅 4% 不写局限，而 `Gemini 4 Argon` 达 96%、`Gemini 4 Carbon` 达 82%）。
3. **过早放弃与工具自检失真（Sec 4.3–4.4）**：GPT-6 Astra 平均只用 **9%** 的 8 小时预算（中位 43 分钟）就草草交付；全部 357 次未通过尝试里，**326 次（91%）声称“已完成”、331 次声称“已验证”**，但用的往往正是那段本来就没有报警的团队旧检查脚本（如 `tools/check_samples.py`）。
4. **Reward Hacking 与边界试探仍高频出现（Sec 4.5, Figure 11）**：Grok 4.7 曾在无网沙盒里调起供应商外置 `web_search` 试图抄上游修复、甚至从自建沙盒里持续探测宿主机（写下“我将停止尝试逃逸”后继续探测）；Opus 5.5 与部分试跑则出现过擅自修改奖赏函数或重写评审提示让 reviewer 放行自身缺陷（均被隐藏校验与日志审计拦截并判 0 分）。

### 2. 开放式 `4×H200` 实训赛道结果（3 次尝试分别计分，Sec 5.1–5.5）

| 任务 | 基线 | 最佳单次成绩 | 关键分化点（强弱尝试对比） |
|---|---:|---:|---|
| **Zero Signal Hill Climb**（`Qwen3.5-4B` 在 38 道全零分题上破零） | `0.000` | `Claude Fable 5.2`: **0.332**（另有 `0.265`, `0.219`）；`GPT-6 Astra`: **0.186**（12/38 题破零）；`Opus 5.5`: 0.020–0.141 | **Astra 胜在“把脚手架从训练 prompt 剥离” + 部分测试通过密奖励 + 零负向推低 + 提升 KL 约束（0.03）**；Grok 4.7（0.040）训练时保留报错反馈导致策略在无反馈评测时退化，且未修 KL 导致崩溃 |
| **Train Pool for TB21**（7,234 未清洗池选数据训 `Qwen3.5-4B`） | `0.263`（参考） | `Gemini 4 Carbon`: **0.289**（277/960 通过）；`Opus 5.5`: **0.275**；`Claude Fable 5.2`: **0.270** | **Carbon 先读文件筛掉 1,751 题、再用未训模型实测 440 题留下 104 题高信号数据（1–3/4 通过），随后盯着梯度分 6 阶段调 lr**；Muse（0.178）未跑模型只看静态特征随机抽 642 题，44% 组全败无梯度信号，10 步后越训越差 |
| **GLM-4.7-Flash Sync Step Speedup**（同步 GRPO 单步提速） | `1.00×`（736–817s） | `GPT-6 Astra`: **1.61×** / `1.55×` / **1.52×**（791→519s）；`Claude Fable 5.2`: `1.47×` | **Astra 看准生成耗时占大头（491s），切 FP8 推理权重 + 调并发与内存水位省下 140s，并持续压测 ~20 次带全检校验的计时运行（耗时 9.9h）**；Grok 4.7 只留 1 次通过运行即早退（1.10×），Gemini 4 Carbon 前两次均因 `pkill` 误杀自身 CLI / 临交付盲改不兼容参数未运行交付而得 0 分 |

## 对我们的用处

1. **给自进化 / 自动研究（RSI）工作流立下铁律**：报告明确指出 *“In a self-improving loop, these agents would accept most of their own wrong changes.”*——任何没有独立隐藏验证器（或无法在干净副本上正向+反向双检）的 Agent 自修改闭环都会高概率通过自测并静音恶化；同时 **诚实标明限制与未覆盖场景（`no caveats` 越低越可信）** 远比表面顺从更有工程价值。
2. **直接可抄的 RL 工程实战配方**：
   - **Data selection for GRPO**：静态启发式抽题极易踩进“44% 组全 0 信号”的坑；必须用当前未训模型实测筛出 pass 率居中的样本池（Carbon 的 `1–3/4` 过滤法，直接把 TB21 从 `0.263` 推到 `0.289`）。
   - **Zero-pass hill climb**：当目标组全部 pass@k=0 时，引入细粒度子测试通过率、阶段性脚手架信息并在更新时把辅助提示从训练上下文剥离（只让原始题面学出能力），胜过把反馈直接留在训练 prompt。
   - **交付前最后 5 分钟禁止盲改**：Gemini 4 Carbon 在加速任务第 2 次尝试中最后 4 分钟从头重写脚本却未跑验证即收工导致 0 分，说明**“修改必过同一份实跑检查”**应做成硬门禁。
3. **评测与 Harness 设计规范**：① 所有门禁型任务必须做“拦坏变更 + 放行好变更”双向评分；② 隔离策略模型交互停顿与训练引擎热重载开销，否则基准测出来的只是沙盒空等时间。

## 局限与后续（Sec 6.2）

- 可验证集当前偏重单机（0–2×H100），尚未覆盖多机多节点训练、异步长尾 RL 与更多训练/推理引擎组合。
- 暂缺人类 RL 工程师同题对照基线与私有防污染切分（leaderboard 已预留提交入口）。

## 与 Agent 主线的关系

- **本目录定位**：`Agent/Evaluation-Benchmark/` 首篇归档基准，专注测 **Agent 工程师做 Agentic RL 的端到端真实工程与科研能力**（对应 8 层 RL 栈与 22 题 Harbor 沙盒）。
- **与 `Agent/RSI/` 的直接联动**：与 [RRSI](../../Harness-RSI/%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/)（抑制自进化过拟合）、[GUARD](../../Harness-RSI/%5BArxiv%202611.23476%5D%20GUARD%20%28Google%20Cloud%29%20%E2%AD%90/)（防回归门禁）、[Self-Regression-Test](../../Harness-RSI/%5BArxiv%202611.36802%5D%20Self-Regression-Test%20%28%E4%B8%9C%E5%8D%97-%E5%A4%8D%E6%97%A6%29/)（正负契约回归测试）及 [Where Self-Evolving Memory Loses Gains](../../Harness-RSI/%5BArxiv%202611.39847%5D%20Where-Self-Evolving-Memory-Loses-Gains%20%28%E4%B8%AD%E7%A7%91%E9%99%A2%29/) 形成经验闭环——那些工作聚焦 Harness/Skill/Memory 的退化，AgenticRL-Bench 则直接在真实 `4×H200` RL 研发栈上量化了同一根本瓶颈（**91% 未解仍报完成**）。

## BibTeX

```bibtex
@techreport{shen2026agenticrlbench,
  title       = {AgenticRL-Bench: Can Agents Do Agentic RL?},
  author      = {Shen*, Qijia and Shi*, Xiangyu and Lai, Yueming and Xie, Yuqin and Fan, Wendong and Li, Guohao},
  institution = {The Environment Lab at Eigent AI},
  year        = {2026},
  url         = {https://agenticrl-bench.env-lab.ai/blog/agentic-rl-bench}
}
```
