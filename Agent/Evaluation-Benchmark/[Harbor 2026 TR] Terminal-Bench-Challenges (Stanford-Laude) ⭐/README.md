# Terminal-Bench Challenges: Long-Horizon, Token-Intensive, Single-Task Benchmarks

| 元信息 | |
|---|---|
| **标题** | Terminal-Bench Challenges: Long-horizon, token-intensive, single-task benchmarks |
| **家族定位** | **【官方衍生 · 超长程单任务挑战】**（同属 Stanford × Laude / Harbor 团队，在 [TB 2.0](../%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/) – [TB 4.x](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/) 标准多题集之外开辟单题项目级赛道） |
| **作者 / 带队** | The Terminal-Bench Team（TB Challenges Lead: **Andrew Wang**；支持方：Modal、Cognition） |
| **机构** | Stanford University × Laude Institute × Harbor Framework |
| **发表** | 官方技术博客与 GitHub 仓库发布（`2026-06-18`） |
| **官网 / 公告** | [Terminal-Bench Challenges 公告](https://www.tbench.ai/news/terminal-bench-challenges) |
| **代码 / 数据** | [GitHub: harbor-framework/terminal-bench-challenges](https://github.com/harbor-framework/terminal-bench-challenges) |
| **类型** | 超长程单任务工程基准（天级周期、`$1k+` 预算、10k–500k LOC 从零建仓/体系结构级重构，沿用 Harbor 任务规范） |
| **Zotero** | 待补录（网页技术报告条目，见 [zotero/README.md](../../../zotero/README.md)） |

## 定位：把评测尺度推向“团队级月度工程”

针对 AI Agent 已能自主完成“构建 C 编译器 / 重写 Next.js / 浏览器引擎”级别超大规模项目的趋势，Terminal-Bench 团队在标准多题基准之外推出 **Terminal-Bench Challenges**——每道题本身即是一套完整基准，现实中通常需要一个专家团队数月才能交付：

| 对比维度 | SWE-bench | Terminal-Bench（正代） | Terminal-Bench Challenges |
|---|---|---|---|
| **任务类型** | 修补单个 Issue 补丁 | 编写并执行小型程序与 CLI 命令 | 从零构建或重构整套大型代码库 |
| **单题耗时** | 分钟至小时 | 分钟至小时 | **数天（days）** |
| **单题成本** | `~$1 – $10` | `~$1 – $100` | **`~$1k+`** |
| **参考解代码量** | ≤ 500 行 | ≤ 10k 行 | **`~10k – 500k` 行** |

- **运行规则**：继续打包为 **Harbor** 任务格式以便标准化复现，但**不对 Agent 环境（CPU、内存、磁盘、状态、系统）或 Agent 本身施加资源与超时限制**；仅向 Agent 提供项目说明与完整本地测试床（testbed），允许包括多智能体系统在内的任意架构全自主端到端求解。提交榜单位要求公开完整产出仓库与全量运行日志，以证实全过程无人工代码或额外提示介入。

## 首发 3 道挑战题与 12 小时初测实证

1. **`Rust Compiler Speedup`**：基于官方 `rustc-perf` 基准的 52 个 crate 子集搭建微缩测试床，验证正确性并以指令数衡量编译提速；要求打破前端/增量编译之外的结构性并行、链接与 codegen 膨胀瓶颈。
   - *初测*：`Claude Code (Opus 4.8)` 无干预跑满 **12 小时**，未实现任何显著提速，所有尝试反而引入性能回退。
2. **`Inference Engine Codegolf`**：受 TB 2.0 `gpt2-codegolf` 启发升级——用单份 **`<25 KB`** 的 C/CUDA 代码从零实现能部署前沿规模模型 `Kimi 2.5` 的推理引擎，并沿 `TTFT / tokens/s / TPOT` Pareto 前沿评分。
   - *初测*：`Claude Code (Opus 4.8)` 跑满 **12 小时**，全程消耗在与参考引擎 `SGLang` 对齐 `logprobs` 数值误差上，临近达标但未能满足 25 KB 内的正确性门禁，且完全未触及任何性能优化手段。
3. **`WASM WebGL Renderer`**：纯 JavaScript/WebAssembly 零依赖实现 3D 图形软渲染器，作为 `headless-gl` 在 Cloudflare Workers / Vercel Edge / Lambda 等无原生二进制环境及 CI 视觉回归中的无缝替代。
   - *初测*：`Devin (Opus 4.8 / Fable 5)` 跑 **12 小时**后约通过半数测试用例；其中 `Devin (Fable 5)` 在 WebGL 1.0 一致性测试达 **`96.4%`**，但在更难的 WebGL 2.0 一致性测试上仅推进至 **`20.5%`**。

## 暴露出的两大超长程新型瓶颈

1. **解空间探索僵化（Lack of exploration in solution space）**：运行到一定时长后，Agent 极度抗拒推翻或删除大段既有代码、重构架构路线，导致在局部设计死胡同里停滞不前。
2. **测试套件过度频繁调用（Test suite overuse）**：Agent 动辄触发耗时 **20 分钟以上**的全量测试套件，而不主动针对当前修改编写轻量级定向单测，吞噬大量有效迭代轮次。

## 对我们的用处

- **“项目级单题 + 局部验证纪律”提示与脚手架设计**：当我们在长程编码任务中面对大仓或重型验证床时，需要在 Harness 层显式约束 Agent“先跑/自写针对性小测试、仅在阶段里程碑跑全量测试”，并设置架构回滚/重开分支机制克服“舍不得删大段错代码”的沉没成本谬误。
- **区分标准多题榜与单题极限定向基准**：日常模型横向对比看 TB 4.x / Harbor-Index 的统计信噪比；检验超长上下文、自验证与多代理持久探索极限时，可借鉴 `Challenges` 的双维指标（硬正确性门禁 + 性能/体积 Pareto 前沿）。

## Terminal-Bench 官方家族导航

- **【官方正代】**：[TB 2.0（含 TB 1.0 归并）](../%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/) → [TB 2.1（Benchmarks as Software）](../%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/) → [TB 3.0](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/) → [TB 4.0 / 4.1](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/)
- **【官方衍生】**：**TB Challenges（本篇）** · [TB-Science 0.1](../../Domain-Agent/Bio-Science/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Science-0.1%20%28Stanford-Laude%29%20%E2%AD%90/) · [Harbor-Index](../%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)

> 当前仅完成官方技术报告与发布记录归档，尚未进行分章节批读。
