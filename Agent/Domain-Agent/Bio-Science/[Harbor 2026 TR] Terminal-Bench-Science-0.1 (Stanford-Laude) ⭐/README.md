# Terminal-Bench-Science 0.1: Evaluating AI Agents on Scientific Research Workflows

| 元信息 | |
|---|---|
| **标题** | Terminal-Bench-Science: Evaluating AI agents on research workflows across scientific domains (`v0.1.0`) |
| **家族定位** | **【官方衍生 · 自然科学科研工作流分支】**（Stanford × Laude / Harbor 团队在自然科学领域的持续基准；Terminal-Bench 官方全家族谱系见 [Evaluation-Benchmark](../../../Evaluation-Benchmark/README.md) 与 [TB 2.0 笔记](../../../Evaluation-Benchmark/%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/)） |
| **作者 / 顾问** | **Terminal-Bench-Science Team**（公告执笔：Steven Dillmann；项目总顾问：**Ludwig Schmidt**、**Sanmi Koyejo**；AI 顾问 Ryan Marten, Alex Shaw, Lin Shi, Mike A. Merrill, Andy Konwinski 等；科学顾问 Sara Beery, Jo Dunkley, Aviv Regev 等；来自 22 国 **376 位贡献者**） |
| **机构** | **Stanford University**（SAIL / HAI / AIMS）× **Laude Institute** × NSF IFML × **Allen Institute** × **Ai2**（支持方：Snorkel AI、Modal、2077AI、Bespoke Labs、Anthropic、Google、Moonshot AI、Z.ai 等） |
| **发表** | GitHub `v0.1.0`（`2026-08-26`）/ 官方公告（`2026-08-27`） |
| **DOI** | Zenodo [`10.5281/zenodo.22110254`](https://doi.org/10.5281/zenodo.22110254)（总项目 DOI [`10.5281/zenodo.22110253`](https://doi.org/10.5281/zenodo.22110253)） |
| **官网 / 代码** | [terminal-bench-science.ai](https://terminal-bench-science.ai/) · [TB-Science 0.1 公告](https://www.tbench.ai/news/terminal-bench-science-0-1) · [GitHub: harbor-framework/terminal-bench-science](https://github.com/harbor-framework/terminal-bench-science) |
| **类型** | 自然科学垂直持续终端基准（70 道一线科研计算工作流，容器化可执行产物与确定性单测验收） |
| **Zotero** | 待补录（Zenodo DOI / 网页技术报告条目，见 [zotero/README.md](../../../../zotero/README.md)） |

## 定位与题库筛选漏斗（7.6% 严选率）

区别于静态选择题或课本式科学问答，**Terminal-Bench-Science** 将一线科研人员在实验室真实运行的计算工作流封装为可复现的 Harbor 容器任务，以分析报告、仿真输出、形式化证明、代码与科学数据制品的**确定性程序化单测**评分，并沿用 Terminal-Bench 的 **Continuous Benchmark（持续基准）** 机制随模型前沿迭代更新。

- **5 大科学领域 × 12 类技术任务**：覆盖 **Life Sciences、Physical Sciences、Earth Sciences、Mathematical Sciences、Engineering Sciences** 五大领域，涵盖科学数据分析、统计推断、物理仿真、优化、定理证明、图像重建、信号处理、逆问题、传感器校准、模型拟合、分类与科学机器学习（SciML）。
- **三重审查与极高淘汰率**：从全球 **920 份提案 → 464 份立项批准 → 386 个实现 PR → 仅 70 题正式进入 `v0.1.0`**（提案入选率约 **7.6%**）；每题须经领域审稿人（核查科学真实性与有效性）、技术审稿人（核查环境与验证代码严谨性）及最终 Bar Raiser 联合把关，刻意按当时最强基座（`Claude Opus 5` / `GPT-5.6 Sol`）校准难度。

## 官方实测榜单（70 题 × 每题 3 次独立试跑）

| 模型（Agent 脚手架） | 总通过率 | 成本 / Token 与领域特征 |
|---|---:|---|
| **Claude Opus 5** (`Claude Code`) | **30.0%** | 总费 **`$7.0k`**；除数学外几乎所有科学领域均居首位（据成本与 token 双 Pareto 前沿） |
| **GPT-5.6 Sol** (`Codex`) | **22.4%** | 总费 **`$4.2k`**（`<1/3` Fable 5 费用）、耗 `8.4B` tokens；数学域 `31.4%` 居次席 |
| **Claude Fable 5** (`Claude Code`) | **21.4%** | 总费 `$14.2k`，但总 token 比 GPT-5.6 Sol 少约 `1/4`（`6.4B` vs `8.4B`）；**数学域 `33.3%` 居首** |
| **Claude Opus 4.8** (`Claude Code`) | **10.5%** | 居梯队中游 |
| **GPT-5.6 Terra** (`Codex`) | **8.6%** | 居低成本端 Pareto 前沿 |
| **GLM 5.3** (`Claude Code`) | **8.1%** | **当前榜单最强开源权重模型** |
| **Kimi K3** (`Claude Code`) | **7.1%** | 同时进入低成本与低 token 双 Pareto 前沿 |
| **Grok 4.6** (`Grok Build`) | **7.1%** | 在工程科学领域以 **`14.8%`** 并列第二，且成本/token 更低 |
| **GPT-5.6 Luna** (`Codex`) | **3.3%** | 居低成本端 |

- **难度校准效果**：凡同时在 [Terminal-Bench 3.0](../../../Evaluation-Benchmark/%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/) 与 TB-Science 0.1 上评测的模型，在科研分支上的通过率普遍再下降 **超过 10 个百分点**；`v0.2` PR 征集已于 `2026-10-05` 截稿（截至 `2026-12-06` 尚无 `v0.2.0` Release）。

## 对我们的用处

- **与 `NatureBench` / `Biomni` 形成垂直科研评测双对照**：不同于 [NatureBench](../%5BArxiv%202606.24530%5D%20NatureBench%20%28%E6%B8%85%E5%8D%8E-Harvard%29%20%E2%9C%85%E2%AD%90/) 以 *Nature* 子刊 80% 生医/分子发现「超越 SOTA」为主，TB-Science 0.1 把真实科研计算工作流扩展到地球科学、物理、工程与数学逆问题，直接提供基于 Harbor 的跨学科可验证容器沙盒参考。
- **社区众包 + 三重审查控制“真科学 × 可验证”**：920 提案仅收 70 题的筛题标准（「提案准入 → 领域/技术双审 → Bar Raiser 防过拟合校准」）可用于指导垂直学科可执行评测题的质量门禁设计。

## Terminal-Bench 官方家族导航

- **【官方正代】**：[TB 2.0（含 TB 1.0 归并）](../../../Evaluation-Benchmark/%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/) → [TB 2.1（Benchmarks as Software）](../../../Evaluation-Benchmark/%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/) → [TB 3.0](../../../Evaluation-Benchmark/%5BHarbor%202026%20TR%5D%20Terminal-Bench-3.0%20%28Stanford-Laude%29%20%E2%AD%90/) → [TB 4.0 / 4.1](../../../Evaluation-Benchmark/%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/)
- **【官方衍生】**：[TB Challenges](../../../Evaluation-Benchmark/%5BHarbor%202026%20TR%5D%20Terminal-Bench-Challenges%20%28Stanford-Laude%29%20%E2%AD%90/) · **TB-Science 0.1（本篇）** · [Harbor-Index](../../../Evaluation-Benchmark/%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)

## BibTeX

```bibtex
@software{terminalbench_science_2026,
  author  = {{Terminal-Bench-Science Team}},
  title   = {{Terminal-Bench-Science: Evaluating AI agents on research workflows across scientific domains}},
  month   = aug,
  year    = {2026},
  version = {v0.1.0},
  doi     = {10.5281/zenodo.22110254},
  license = {Apache-2.0},
  url     = {https://github.com/harbor-framework/terminal-bench-science}
}
```

> 当前仅完成官方技术报告与发布记录归档，尚未进行分章节批读。
