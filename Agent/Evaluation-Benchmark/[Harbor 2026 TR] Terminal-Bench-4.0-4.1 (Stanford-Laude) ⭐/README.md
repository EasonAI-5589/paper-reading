# Terminal-Bench 4.0 / 4.1: Resource Calibration, Tamper-Resistant Verifiers & Zero-Cost Regrading

| 元信息 | |
|---|---|
| **标题** | Terminal-Bench 4.0（*Calibrating task resources, fixing tasks, and removing saturated tasks*）& Terminal-Bench 4.1（*Updating task verifiers for reward hack resistance and correctness*） |
| **家族定位** | **【官方正代 · TB 4.0 / 4.1】**（接续 [TB 3.0](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/) 的同一 66 题持续演进序列；`v5.0` Milestone 筹备中） |
| **作者 / 负责人** | Ryan Marten（TB 4.0 主笔，资源校准方案 Gian Segato）、Walker Hughes（TB 4.1 发布牵头）、Stephen Benjamin（Harbor / RewardKit 防作弊设计）及 Terminal-Bench 社区 |
| **机构** | Stanford University × Laude Institute × Harbor Framework（支持方：OpenAI、Anthropic、Z.ai、SpaceX AI、Modal 等） |
| **发表** | 官方技术博客与 GitHub Release：`v4.0.0`（GitHub `2026-08-26` / 官网 `2026-08-28`）；`v4.1.0`（GitHub `2026-11-03` / 官网 `2026-11-09`） |
| **官网 / 公告** | [TB 4.0 公告](https://www.tbench.ai/news/terminal-bench-4-0) · [TB 4.1 公告](https://www.tbench.ai/news/terminal-bench-4-1) |
| **代码 / 数据** | [Release v4.0.0](https://github.com/harbor-framework/terminal-bench/releases/tag/v4.0.0) · [Release v4.1.0](https://github.com/harbor-framework/terminal-bench/releases/tag/v4.1.0) · `harbor run -d terminal-bench/terminal-bench@4.1.0`（纯 CPU 63 题子集：`terminal-bench/terminal-bench-cpu@4.1.0`） |
| **类型** | 持续演进终端基准 4.x 序列（66 题主集 + 63 题 CPU-only 子集 + 8 小时校准 + RewardKit `Worker` 防作弊） |
| **Zotero** | 待补录（网页技术报告条目，见 [zotero/README.md](../../../zotero/README.md)） |

## 演进脉络：为什么从 3.0 直接跳 4.0，又从 4.0 升 4.1

按照 Terminal-Bench 团队确立的 **Continuous Benchmarks 语义化版本规则**：只要变更影响了 Agent 运行环境（资源、超时）或删减了任务，导致旧运行轨迹不再等价、必须重跑榜单，就触发 **Major 大版本升级（`3.0 → 4.0`）**；而如果不改 Agent 侧环境与题面、只修复并加固服务端 Verifier，则作为 **Minor 小版本（`4.0 → 4.1`）**，可直接复用既有产物完成 `$0` 推理成本重判。

---

## 1. Terminal-Bench 4.0（2026-08，74 → 66 题）

1. **资源与超时校准（消除基建测量噪声）**：依据 *Quantifying infrastructure noise in agentic coding evals* 的裕度校准方法，将全集全部任务的 Agent 超时统一拉齐至 **8 小时**，使前沿模型几乎不再触发超时报错（残余错误主要为模型拒答与输出 token 超限；其中报告特别指出 `Sonnet 5` 在未开启 `128k` max-output-tokens 时耗时波动大，跑完一轮榜单共消耗 `21.6B` tokens，对比 `Opus 5` 为 `6.5B`）。
2. **裁剪 8 题 + 修补 19 题（`v4.0` Milestone 共关闭 60 项 issue/PR）**：
   - **删除 8 题**（饱和 `2` 题［定义为最新一代所有模型族内全部模型均 5/5 全通，含 `gpt2-codegolf`］、模型拒答 `2` 题、已有公开题解 `2` 题、未解决的质量或平台兼容问题 `2` 题；完整列表：`cli-2ph-simplex`、`erp-procurement-planning`、`exam-pdf-eval`、`fix-uautomizer-soundness`、`gpt2-codegolf`、`ico-path-patch`、`lean-midpoint-proof`、`memcached-backdoor`）。
   - **修补 19 题**：修正用户反馈或跑榜期间暴露的指令、环境与测试不稳定性。

---

## 2. Terminal-Bench 4.1（2026-11，66 题全量加固 + 63 题 CPU-only 子集）

1. **RewardKit `Worker` 防作弊架构**：回应 Epoch、Tokenless、Preference Model 等外部安全审计指出的潜在漏洞——TB 4.0 中有 **44 道任务**会在验证阶段直接运行 Agent 编写的代码，若与评分器同进程运行，存在直接读取测试/日志、monkeypatch `pytest` 跳过测试、或留下后台守护进程篡改 `reward` 文件的理论风险。TB 4.1 标准化了双层防护：
   - **Artifact Sanitize**：产物进入 Verifier 容器前，Harbor 主机自动清除危险 symlink 与越权文件权限；
   - **RewardKit `Worker` 进程隔离**：以**非特权用户**在独立子进程中执行提交代码，运行完毕立即强杀其残留子进程，再由受信任 Grader 读取结果打分。
2. **全量 66 题维护 + 新增纯 CPU 子集**：题目总数保持 **66 题**（无增删，全部 66 题均附 CHANGELOG 更新与稳定性修复），并面向无 GPU 评测环境首次提供 **63 题 CPU-only 数据集**（`terminal-bench/terminal-bench-cpu@4.1.0`）。
3. **复用缓存产物的 `$0` 推理成本重判**：原 TB 4.0 榜单总计消耗 **`$116k`** 推理费用；TB 4.1 直接用新验证器离线重判保存的产物（**`$0` 额外推理费**）。在 **`11,550` 条轨迹**中共 `162` 条出现得分翻转——人工复核确认其中 `134` 条属预期改动（**`89` 条修复过窄假阴性转通过**［如 `music-harmony` 允许巴赫式延迟解决、`freecad-platform-drawing` 接受原生 3D 基元建模替代 2D 草图拉伸］+ **`45` 条收紧假阳性转失败**），变动率仅 **`~1.16%`**（其余 `28` 条属验证器自身波动，按原 TB 4.0 得分保留）。**全部 35 个上榜 Agent 的新分数均落在原 TB 4.0 的 95% 置信区间内**，证实理论级防作弊加固并未颠覆原有排名格局。

### TB 4.0 → TB 4.1 代表榜首成绩（effort `max`，官网公布前 10）

| 模型（Agent 脚手架） | TB 4.0（95% CI） | TB 4.1 | 变化 |
|---|---:|---:|---:|
| **Opus 5.5** (`Claude Code`) | 64.85% (`61.74–67.96%`) | **65.76%** | `+0.9 pp` |
| **Sonnet 5.5** (`Claude Code`) | 61.82% (`58.88–64.76%`) | **63.94%** | `+2.1 pp` |
| **GPT-6.1 Sol** (`Codex`) | 58.18% (`55.07–61.29%`) | **60.91%** | `+2.7 pp` |
| **GPT-6 Astra** (`Codex`) | 58.18% (`55.39–60.97%`) | **60.30%** | `+2.1 pp` |
| **Fable 5.1** (`Claude Code`) | 57.88% (`54.12–61.64%`) | **57.27%** | `-0.6 pp` |
| **Opus 5** (`Claude Code`) | 51.82% (`48.43–55.21%`) | **52.12%** | `+0.3 pp` |
| **GPT-6 Sol** (`Codex`) | 49.39% (`46.16–52.62%`) | **50.30%** | `+0.9 pp` |
| **Fable 5** (`Claude Code`) | 44.55% (`40.70–48.40%`) | **44.85%** | `+0.3 pp` |
| **GLM-5.3** (`Claude Code`) | 41.82% (`38.59–45.05%`) | **41.21%** | `-0.6 pp` |
| **GPT-5.6 Sol** (`Codex`) | 37.27% (`33.49–41.05%`) | **38.48%** | `+1.2 pp` |

### 后续路线图（`v5.0` 筹备中）

截至 2026-12-06，[`harbor-framework/terminal-bench`](https://github.com/harbor-framework/terminal-bench/milestones) 的 **`v5.0` Milestone** 处于开放状态（`222 open / 127 closed`），目标继续纳入更复杂、高难度的前沿新任务。

## 对我们的用处

- **跑代理产出代码的验证器必须加进程沙盒**：只要 Verifier 会 `import` 或运行被测 Agent 产出的脚本/程序，就必须像 RewardKit `Worker` 那样在清理 symlink/权限后以非特权独立进程执行并强杀残留进程，阻断读测试与后台改分。
- **善用语义化版本划分重跑与重判边界**：在我们的 Harbor 基准迭代中，改题目指令/超时/容器配置必须升级 Major 版本重跑轨迹；仅放宽合理合法路径、修补测试假阳性/假阴性时，直接基于归档 Artifact 升级 Minor 版本 `$0` 重判即可。

## Terminal-Bench 官方家族导航

- **【官方正代】**：[TB 2.0（含 TB 1.0 归并）](../%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/) → [TB 2.1（Benchmarks as Software）](../%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/) → [TB 3.0](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/) → **TB 4.0 / 4.1（本篇）**
- **【官方衍生】**：[TB Challenges](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-Challenges%20%28Stanford-Laude%29%20%E2%AD%90/) · [TB-Science 0.1](../../Domain-Agent/Bio-Science/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Science-0.1%20%28Stanford-Laude%29%20%E2%AD%90/) · [Harbor-Index](../%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)

> 当前仅完成官方技术报告与发布记录归档，尚未进行分章节批读。
