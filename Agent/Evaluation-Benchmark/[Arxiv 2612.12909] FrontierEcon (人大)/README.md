# FrontierEcon: Can AI Agents Meet the Standards of Economics' Top Five Journals?

- **论文**: FrontierEcon: Can AI Agents Meet the Standards of Economics' Top Five Journals?
- **作者**: Yi Duan\*, Haoran Zhang\*, Jingwen Wang, Fulin Guo, Bing Su†
- **机构**: 中国人民大学（Renmin University of China）
- **发表**: arXiv 预印本（2026-12-08）
- **arXiv / 链接**: [arXiv:2612.12909](https://arxiv.org/abs/2612.12909) · [项目主页](https://frontierecon.github.io) · [GitHub (frontierecon/frontierecon)](https://github.com/frontierecon/frontierecon)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2612.12909`，见 [zotero/README.md](../../../zotero/README.md)）

中国人民大学团队于 `2026-12` 推出面向实证经济学全流程研究的容器化 Agent 基准 **FrontierEcon**，直接基于 **2026 年发表或在线发布的 30 篇经济学五大顶刊（*AER, QJE, Econometrica, JPE, RES*）实证论文**构建任务（14 篇实验研究、8 篇观测研究、4 篇理论+实证、4 篇结构估计与反事实政策分析；共 509 个原始微数据文件、`21.0 GB` 未压缩）。评测刻意隐去原论文、附录、作者代码与中间结果表，仅向断网 Linux 容器（4-vCPU、8–16 GB 内存，按数据量与计算复杂度配 2/4/6 小时预算）中的 Agent 提供中立研究简报 $\mathcal{Q}_p$、脱敏原始微数据与字段文档 $\mathcal{D}_p$，以及只标明节点类型与依赖骨架的空白 **Epistemic Research Tree (ERT)** $\mathcal{T}_p^\circ$，要求提交填完的 ERT、可执行脚本与结果表。

全库由经济学家与 AI 研究者联合构建，共 `1,671` 个节点（`1,603` 个主评分检查点 + `68` 个受限数据边界审计节点，涵盖 Question/Hypothesis/Estimand/Data/Design/Analysis/Diagnostic/Claim/Synthesis 九类认识论节点）、`4,741` 条主细则（含边界节点共 `5,013` 条，每条 0–4 五档）及 **`232` 条领域致命计量错误门控（`fatal-error gates`）**。评分器先按内容检索提交物证据并做确定性工件完整性核对，再由外置裁判 `Qwen4 Max`（与自评 `GPT-6.1 Sol` 的论文级秩相关 Spearman $\rho=0.866$，后者在 Level-4 上宽容 `+10.65 pp`）以**局部致命封顶 + 最弱环节合取阈值**算出两档通过率：`Substantive Rigor`（每条准则 $\ge 3$ 且未触发致命门控）与 `Top-5 Mastery`（每条准则 $=4$ 且未触发致命门控）。横评 8 套系统——4 个跑第一方原生 Harness 的闭源系统（`GPT-6.2 Astra / Codex`、`GPT-6.1 Sol / Codex`、`Claude Opus 5.5 / Claude Code`、`Gemini 4 Neon / Antigravity`）+ 4 个共享开源 `Terminus-2` 的模型（`MiniMax M4`、`Kimi K3.1 Pro`、`GLM 5.4`、`DeepSeek V4.1 Flash`）——揭示三个关键结果：

1. **基准 rigor 与顶刊诊断水准的巨大断层**：30 篇等权宏平均上，最强 `GPT-6.2 Astra (Codex)` 达到 `80.67%`（`[76.7, 84.7]`）`Substantive Rigor`，但 **`Top-5 Mastery` 仅 `18.70%`（`[14.7, 23.3]`）**（`GPT-6.1 Sol` `71.98% / 15.52%`、`Opus 5.5` `62.38% / 7.89%`、`Gemini 4 Neon` `58.68% / 4.82%`）；4 套 `Terminus-2` 系统的 Top-5 Mastery 全低于 `3%`（`Kimi K3.1 Pro` `31.50% / 2.12%`、`GLM 5.4` `12.15% / 0.48%`、`MiniMax M4` `8.29% / 0.75%`、`DeepSeek V4.1 Flash` `5.53% / 0.03%`）。在 **`223` 个诊断检查点**上，Astra 仅 `7.2% (16/223)` 达到 Top-5 Mastery；在 **`35` 条残缺数据条件边界准则**上，Astra 仅过 `9` 条（`25.7%`），其余 7 套系统全为 `0.0%`。
2. **结构估计题两极分化与工程收尾失败**：在结构估计/定量反事实（190 检查点）上原生系统保持 `61.6%–79.9%` 条件 rigor，而 `Terminus-2` 系统因 Bellman 迭代或嵌套似然不收敛跌破 `9%`；`MiniMax M4` 有 `22/30` 次因单一 21–78 KB heredoc 组装失败/超时未能交卷（条件 rigor `31.08%` vs 端到端 `8.29%`）。
3. **四类高频致命计量错误（`775` 次门控触发 / `600` 系统-检查点）**：① **叙述与计算表自相矛盾**（`364` 次，连 Astra 唯一致命违规也是正文反转了回归表符号）；② **未检验子组差异 / Gelman–Stern 谬误**（`Gemini 4 Neon` 占其自身触发的 `45.8%`，直接用一组 $p<0.05$ 另一组不显著宣称异质性）；③ **估计目标与风险集分母错配**（`114` 次，如农村净水补贴实验内连接交易日志把零消费样本丢掉，把 ITT 悄悄变成选择样本）；④ **设计-推断聚类标准误错配**（`GLM 5.4` 占 `41` 次）。文章明确指出局限：原生 Harness 与模型绑定难以独立解耦、仅覆盖经济学领域、未做 Harness/权重进化干预实验，且未报告裁判与人工专家的直接一致率。

**与主题的关系**: 与 [Terminal-Bench](../%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/)、[Harbor-Index](../%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)、[Econometric-Decisions](../%5BArxiv%202612.16805%5D%20Econometric-Decisions%20%28Baylor-Amazon%29/)、[ATLAS-Finance](../../Domain-Agent/Finance/%5BArxiv%202611.22085%5D%20ATLAS-Finance%20%E2%9C%85/) 及 [RADAR](../../Harness-RSI/%5BArxiv%202609.32528%5D%20RADAR%20%E2%9C%85/) 同属“代码跑通≠研究正确”的高难实证分析评测与诊断审计谱系。

## 对我们的用处

- **经济与计量实证基准与评分机制设计**：可借鉴其「致命计量错误局部封顶（避免无关描述工分掩盖识别错误）+ 最弱环节合取阈值」及四类高频计量静默错（叙表矛盾、Gelman–Stern 谬误、风险集分母错配、聚类标准误错配）作为专业实证分析任务的审计条目。
- **差异化定位参考**：该基准把模型与第一方 Harness 绑定、仅覆盖经济学单域、依赖非确定性模型裁判且未开展进化或权重干预验证；跨经济-金融-社科三域评测仍需固定同协议的多模型×多 Harness+无工具基线交叉矩阵、确定性可复核指标及干预检验。

## BibTeX

```bibtex
@article{duan2026frontierecon,
  title={FrontierEcon: Can AI Agents Meet the Standards of Economics' Top Five Journals?},
  author={Duan, Yi and Zhang, Haoran and Wang, Jingwen and Guo, Fulin and Su, Bing},
  journal={arXiv preprint arXiv:2612.12909},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
