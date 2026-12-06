# Terminal-Bench 3.0: Continuous Frontier Evaluation with Separated Agent/Verifier Containers

| 元信息 | |
|---|---|
| **标题** | Terminal-Bench 3.0: Terminal-Bench 3.0 measures agent abilities at the frontier |
| **家族定位** | **【官方正代 · TB 3.0】**（接续 [TB 2.0](../%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/) 与 [TB 2.1](../%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/)，后续演进至 [TB 4.0 / 4.1](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/)） |
| **作者** | Ryan Marten, Alexander G. Shaw, Andy Konwinski 等（100+ 社区任务贡献者与审稿人；资深审校 Ivan Bercovich, Benedikt Droste, Tommaso Cerruti, Steven Dillmann 等；顾问 Gian Segato, Mike Merrill, Nicholas Carlini） |
| **机构** | Stanford University × Laude Institute × Harbor Framework（支持方：Modal、Anthropic、OpenAI、Google、Scale AI、Snorkel、Turing 等） |
| **发表** | 官方技术博客与 GitHub Release（GitHub `v3.0.0` `2026-07-23`；官网发布与 *Continuous Benchmarks* 宣言 `2026-07-30`） |
| **官网 / 公告** | [Terminal-Bench 3.0](https://www.tbench.ai/news/terminal-bench-3-0) · [Continuous Benchmarks](https://www.tbench.ai/news/continuous-benchmarks) |
| **代码 / 数据** | [GitHub: harbor-framework/terminal-bench (`v3.0.0`)](https://github.com/harbor-framework/terminal-bench/releases/tag/v3.0.0) · `harbor run -d terminal-bench/terminal-bench@3.0.0` |
| **类型** | 持续演进前沿终端基准（74 题 / 7 大领域，Agent 与 Verifier 容器物理隔离 + 语义化版本） |
| **Zotero** | 待补录（网页技术报告条目，见 [zotero/README.md](../../../zotero/README.md)） |

## 核心定位与架构升级

由于前沿模型在 Terminal-Bench 2.1 上迅速逼近饱和（`Fable 5` 达 `83.8%`、`Opus 4.8` 达 `78.9%`，榜单区分度被压缩在 `~5 pp` 窄带内），Stanford 与 Laude Institute 团队推出 **Terminal-Bench 3.0**（首发 **74 题**，中位数任务约含 **20 个文件、4,000 行代码**），并将项目统一收口到 [`harbor-framework/terminal-bench`](https://github.com/harbor-framework/terminal-bench) 实施 **Continuous Benchmark（持续基准）** 维护范式：

1. **7 大领域 × 多容器 × GPU × 非编码专业产物**：突破 TB 1.0/2.x 以单容器纯代码/运维为主的设定，任务拓展至 **Software、Science、Operations、ML、Security、Hardware、Media** 七大领域，引入多容器网络、GPU 环境与长时运行任务，输出产物涵盖数据库快照（`.sql` / `pg.dump` / `redis.rdb` / Kafka `.tgz`）、模型权重（`.pt` / `.safetensors`）、硬件 RTL（`.v`）、形式化证明（Lean `.lean` / Coq `.v`）、虚拟机镜像（`.qcow2` / `.fd`）、乐谱（`.mxl` / `.musicxml`）、CAD 模型（`.step` / `.FCStd`）及科研/定量计算结果（`.csv` / `.xlsx` / `.json`）等。
2. **Agent 容器与 Verifier 容器分离（防作弊 + 零重跑重判）**：TB 3.0 允许 Agent 在联网沙盒中调用全套工具（仅通过指令约束禁止在网上搜索具体题解或提示，并告知任务超时上限）；运行结束后，Harbor 将 Agent 容器中的交付产物下载、记录并**上传至独立的 Verifier 容器**执行评分。这一设计一方面从隔离边界上堵住了读取/篡改测试环境的路径，另一方面支持后续修改单测后直接对既有产物“零推理重判”。
3. **语义化持续演进工作流**：同步在 *Continuous Benchmarks* 中发布 Harbor 版本化与榜单迁移规范（`Reuse → Regrade → Rerun` 最小差量更新），单题上线须经过「Proposal → LLM Judge / Reviewer / Senior Reviewer → PR Static Checks → Agent Judge & Frontier/Oracle/Cheating Trials → Merge」严格审查。

## 官方基线成绩与对比（TB 2.1 vs TB 3.0）

| 模型（Agent 脚手架） | TB 3.0 通过率 | TB 2.1 通过率（同配置对照） | 行为与性价比特征 |
|---|---:|---:|---|
| **GPT-5.6 Sol** (`Codex`) | **34.4%** | — | 与 `Fable 5` 几乎打平，但**费用低 ~40%、token 少 ~50%**（居成本–性能 Pareto 前沿） |
| **Fable 5** (`Claude Code`) | **33.8%** | 83.8% | 与 `Opus 4.8` 拉开 **`12.7 pp`** 差距（TB 2.1 上仅差 `4.9 pp`） |
| **Opus 4.8** (`Claude Code`) | **21.1%** | 78.9% | 相比 `GPT-5.6` 系列消耗更多 token、执行更少步数 |
| **GPT-5.6 Terra** (`Codex`) | **20.8%** | 78.4% | 处于成本–性能 Pareto 前沿，倾向更多动作、更少单步输出 token |
| **Grok 4.5** (`Cursor CLI`) | **17.8%** | 79.3% | 注：官方成本图因 Cursor CLI 费用统计问题未列入 |
| **Sonnet 5** (`Claude Code`) | **14.6%** | 74.6% | — |
| **GPT-5.6 Luna** (`Codex`) | **14.3%** | 75.7% | 处于低成本端 Pareto 前沿 |
| **GLM 5.2** (`Claude Code`) | **5.1%** | — | — |

## 对我们的用处

- **Agent 与 Verifier 物理双容器拆分的工程蓝本**：把「模型干活的沙盒」和「跑单测打分的沙盒」拆成两套容器，通过导出–上传 Artifact 交接，是后续持续迭代评分器时无需重付高昂推理费（TB 4.1 据此 `$0` 重判原 `$116k` 榜单）的关键基础设施设计。
- **扩展“终端任务”的产物检验边界**：TB 3.0 系统证明了 CLI 容器同样适用于多容器联动、GPU 训练推理、CAD/乐谱/形式化证明/商业流程等非传统代码交付物的自动化验收，可直接参考其文件类型与隔离策略。

## Terminal-Bench 官方家族导航

- **【官方正代】**：[TB 2.0（含 TB 1.0 归并）](../%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/) → [TB 2.1（Benchmarks as Software）](../%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/) → **TB 3.0（本篇）** → [TB 4.0 / 4.1（含 v5.0 筹备）](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/)
- **【官方衍生】**：[TB Challenges](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-Challenges%20%28Stanford-Laude%29%20%E2%AD%90/) · [TB-Science 0.1](../../Domain-Agent/Bio-Science/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Science-0.1%20%28Stanford-Laude%29%20%E2%AD%90/) · [Harbor-Index](../%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)

> 当前仅完成官方技术报告与发布记录归档，尚未进行分章节批读。
