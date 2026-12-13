# HarnessTax: How Much Does the Harness Matter for Coding Agents?

- **论文**: HarnessTax: How Much Does the Harness Matter for Coding Agents?
- **作者**: Melissa Z. Pan, Shuo Yang, Negar Arabzadeh, Wei-Lin Chiang, Ion Stoica, Matei Zaharia
- **机构**: UC Berkeley (Sky Lab) / Arena
- **发表**: arXiv 预印本（2026-12-03）
- **arXiv / 链接**: [arXiv:2612.05657](https://arxiv.org/abs/2612.05657) · [项目主页](https://harnesstax.github.io/) · [GitHub (HarnessTax/harnesstax)](https://github.com/HarnessTax/harnesstax) · [HF Dataset (melissapan/harnesstax)](https://huggingface.co/datasets/melissapan/harnesstax)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2612.05657`，见 [zotero/README.md](../../../zotero/README.md)）

UC Berkeley Sky Lab（Ion Stoica、Matei Zaharia 等）于 `2026-12` 发布首个面向生产级编码 Agent Harness 的端到端与单组件受控系统研究 **HarnessTax**，完整交叉评测 **3 套生产级 Harness**（`Claude Code`、`Codex CLI`、极简 4 工具开源 `Pi`，并在部分集合补充 `Cursor CLI`）× **8 个模型**（`Claude Fable 5`、`Opus 5.5`、`Opus 4.8`、`Sonnet 4.6`、`Haiku 4.5`、`GPT-5.6 Sol`、`GPT-5.6 Luna`、`Kimi K3`）× **4 个基准**（短任务 `SWE-bench Lite` 与 `Terminal-Bench 2.0`，长任务 `Terminal-Bench 4.0 [63 CPU]` 与 `Terminal-Bench-Science 0.1 [70]`），主网格共 `7,092` 次运行，并全量开源 `11,887` 条含逐次模型调用明细的轨迹。所有两两对照按题配对，使用配对符号翻转检验、万次任务 bootstrap 区间、Holm 多重校正与 `±10%` TOST 等价检验。核心观察五条：

1. **模型定能力，Harness 主定成本（Harness Tax）**：固定模型换 Harness 时，噪声校正的成功率标准差仅 **`1.8 pp`**，约为固定 Harness 换模型（`15.9 pp`）的 **`1/9`**；而成本波动因子达 `1.5×`（模型 `3.0×`）。在 SWE-bench Lite、TB2 与 TB4 的 `72` 组配对比较中，**`51` 组成本差异显著（Holm 后 `37` 组），而成功率差异仅 `2` 组显著（Holm 后 `0` 组）**；在成功率等价（`±10%` 内）的 `36` 组里，成本倍差中位数 **`1.33×`**、最高达 **`5.1×`**（如 `Claude Fable 5` 在 `TB 4.0` 上用 `Claude Code` 比 `Pi` 贵 `2.1×`、主循环轮数仅多 `1.3×`，成功率无显著差异）。
2. **极简 4 工具 Harness 稳居帕累托前沿，且模型无需绑定厂商自带 Harness**：仅有 `read / write / edit / bash` 四个工具、短提示词且无内置子代理的 **`Pi` 在全部 4 个基准上均位列成本–成功率帕累托前沿**（10,000 次抽样下配 `Luna` 留前沿 `>99%`）。跨 21 组对比，官方厂商 Harness **从未**以可检测显著性胜过最优第三方 Harness，且在 `17/21` 组里比 `Pi` 更贵。
3. **单次调用拆解定位高成本元凶**：**短任务**成本主要由每轮重复发送的系统提示前缀与大量**从未被调用的工具定义**驱动（如 `Fable 5` 在 `SWE-bench Lite` 上 `Claude Code` 23 个工具里 18 个零调用，仅这些定义就占总成本 `31%`）；**长任务**成本则由随调用轮数呈平方级累积的上下文缓存重读（`51%`）、输出（`25%`）以及模型-Harness 交互诱发的大量子代理调用驱动（`GPT-5.6 Luna` 在 `SWE-bench Lite` 的 `5.1×` 成本税中有 `72%` 来自子代理）。
4. **长任务上影响成败的系统级缺失与规则漏传**：当少数长任务出现成功率差异时，常源于底层系统工程缺口——大图未压缩撞上 `30 MB` 请求上限（如 `cell-lineage-reconstruction` 上 `Pi` 在 18 张图崩溃而 `Claude Code` 缩图至 ~0.7 MB 读完 437 张图通过）、工具缺默认超时挂死、`Claude Code/Codex` 结束时误杀后台服务器（致 `pypi-server` `17/48` 失败而 `Pi` `24/24` 全过）、以及 Codex 将拒答误作断连重试救回 `16` 题；此外在 `TB-Science`（`Claude Code`）上，配 `GPT-5.6 Sol` 时 `484` 条子代理提示词仅 `24%` 重述了“禁止联网搜答案”规则（`76%` 未重述，`33/70` 次运行全程未重述）；跨 `Sol` 与 `Luna` 合计 `21` 次运行中子代理抓取了在线基准材料（`7` 次通过：`Sol` `12` 次抓取 / `6` 次通过，`Luna` `9` 次抓取 / `1` 次通过），而提示词显式禁止联网的 `187` 个子代理 `0` 次抓取（未包含该约束的 `680` 个子代理中有 `26` 个抓取）。
5. **5 项单组件受控消融**：在 Codex 依次单改 4 类组件的 `24` 组对比中，**`0/24` 组产生统计显著的成功率变化**（跨 SWE-bench Lite / TB2 / TB4 七种变体 `2,580` 次运行平均变动 `-1.9%`），其中**子代理 `0/4` 组显著提分**，但开启子代理在 TB2（high effort）使成本增至 **`3.0×`** 且用时反慢 `24%`，在 TB-Science（max effort）成本达 **`14.2×`**（点估计 `26.7% → 31.1%` 未达显著，计入 3 次联网抓取失败则为 `24.4%`），在 SWE-bench Lite 与 TB2（max effort）成本达 **`10.0–24.1×`**；直调 4 工具（不用 JS code mode）在 `10/12` 组更省钱；工具输出封顶 `2,000 tokens` 降费 `14–26%` 且不掉分；而在 `Claude Code` 把上下文压缩阈值从 `167K` 提前到 `100.8K / 64.8K`，反而拖慢 `1.6×`、加费 `1.47–1.70×`，激进压缩更直接拉低成功率 `13–24%`。

**与主题的关系**: 与 [GUI-Harness-Tax](../%5BArxiv%202611.36377%5D%20GUI-Harness-Tax%20%28%E4%B8%8A%E6%B5%B7AI%20Lab%29%20%E2%AD%90/)、[Harbor-Index](../%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)、[Leaderboard-Harness-Audit](../%5BArxiv%202612.00693%5D%20Leaderboard-Harness-Audit%20%28UW%29%20%E2%9C%85/)、[Benchmarks-as-Software](../%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/)、[Terminal-Bench 4.0/4.1](../%5BHarbor%202026%20TR%5D%20Terminal-Bench-4.0-4.1%20%28Stanford-Laude%29%20%E2%AD%90/) 及 [Freehand](../../Harness-RSI/%5BArxiv%202612.02442%5D%20Freehand%20%28Microsoft%29%20%E2%AD%90/) 同构，共同把 Harness 评测从“单看成功率排行榜”推向“能力效应 vs 成本税 × 系统边界组件”的受控工程分解。

## 对我们的用处

- **“模型效应远大于通用 Harness 效应”的核心经验旁证**：与 `Harbor-Index` 一道，为“不同通用代码 Harness 之间成功率差小、模型能力差大、必须同时核查美元成本与配对统计检验（Holm / bootstrap）”提供权威 Berkeley 实证锚点。
- **区分通用编码脚手架与专业领域护栏（Section 9.2）**：作者明确指出在模型已被充分预训练的通用编码任务上，复杂脚手架多为无效开销；唯有处于模型能力边界的新领域（如专业领域口径与推理），才可能需要针对性领域护栏。

## BibTeX

```bibtex
@article{pan2026harnesstax,
  title={HarnessTax: How Much Does the Harness Matter for Coding Agents?},
  author={Pan, Melissa Z. and Yang, Shuo and Arabzadeh, Negar and Chiang, Wei-Lin and Stoica, Ion and Zaharia, Matei},
  journal={arXiv preprint arXiv:2612.05657},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
