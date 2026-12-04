# Who&When Pro: Can LLMs Really Attribute Failures in AI Agents?

- **论文**: Who&When Pro: Can LLMs Really Attribute Failures in AI Agents?
- **作者**: Jiale Liu, Huajun Xi, Shaokun Zhang\*, Yifan Zeng, Tianwei Yue, Chi Wang, Jian Kang, Qingyun Wu, Huazheng Wang（PSU, MBZUAI, OSU, Mathos AI, AG2ai）
- **发表**: arXiv 预印本（v1 2026-07-10，v2 2026-10-09）；NeurIPS 2026 Evaluations and Datasets Track Poster（[OpenReview ot6saieu5V](https://openreview.net/forum?id=ot6saieu5V)）
- **arXiv / DOI**: [arXiv:2607.09996](https://arxiv.org/abs/2607.09996)
- **项目 / 数据**: [whowhenpro.github.io](https://whowhenpro.github.io)
- **Zotero**: 待补录（见 [zotero/README.md](../../../zotero/README.md)，Zotero 启动后 `zot.py add-arxiv 2607.09996`）

针对初版 [Who&When](../%5BICML%202025%20Spotlight%5D%20Who-and-When%20%28UW-NTU%29/) 仅限纯文本与 184 条小规模样本、且 [Aegis](../%5BICLR%202026%5D%20Aegis%20%28%E5%8C%97%E5%A4%A7-%E6%B8%85%E5%8D%8E-NUS%29/) / [AgenTracer](../%5BICLR%202026%5D%20AgenTracer%20%28NUS-%E6%B8%AF%E4%B8%AD%E6%96%87-NTU%29/) 等「从头重跑注入」存在注入前随机漂移（pre-injection drift）导致步骤真值近似的缺陷，原团队提出**热启动受控注入流水线（Warm-Start Error Injection）**与多模态大规模归因基准 **WHO&WHEN PRO**。团队先在 **15 套单/多智能体框架**（单智能体占 76%，如 `smolagents`、`PixelCraft`、`EVA`、`DVD`；多智能体占 24%，如 `MetaGPT`、`DyLAN`、`MacNet`、`Debate`、`Magentic-One`、`CoAct-1`）与 **26 个跨模态基准**（9 大任务类别）上采集成功种子轨迹（`GPT-4.1` 与 `Gemini 3 Flash`），精确重放前缀 $(a_1, \dots, a_{t-1})$（静态搜索/网页工具走 SHA-256 SQLite 字节级缓存；动态浏览器/代码环境走动作级保真校验并在 DOM 偏离时抛出 `ReplayFidelityError` 终止），在由真实失败校准的框架画像约束下，由前沿模型生成上下文条件化错因指令并由基础智能体自身按原风格产出单步故障动作 $\tilde{a}_t$，再放手真实续跑并滤除提示泄漏与答案已提前显式出现样本，从而严格保证回退该步即可复原成功、$t$ 成为无漂移的真值决定性错误步。最终建成 **12,326 条**失败轨迹（**51% 文本 / 42% 图像 / 7% 视频**；均长 7.5 步 / 最长 50 步、均 1,139 词、64% 注入落在相对位置 40%–80%），配 **6 大类 18 种统一错因分类体系**（`Perception P.1–P.2`、`Reasoning R.1–R.4`、`Planning PL.1–PL.2`、`Action A.1–A.5`、`Verification V.1–V.2`、`Coordination C.1–C.3`）；100 条分层抽样 3 位专家复核通过率达 **94.0% Step / 90.0% Agent / 90.0% Error**（仅 2.0% 无明确错因，Fleiss' $\kappa=0.73$）。在默认 `w/o G`、All-at-Once 下横评 10 个闭源/开源前沿模型（Table 4 & 5）：① **文本 vs 多模态难易分化**：文本最优为 `Qwen3.5-122B`（Step **73.9%** / Agent **57.5%** / Joint `21.6%`）与 `GLM-5`（Error MF1 **22.2%** / Joint **25.3%**），图像上 `GPT-5.4`（Step **65.2%** / Joint **30.2%**）与 `Claude Sonnet 4.6`（Error **29.5%** / Joint `29.6%`）领先，视频上 `GPT-5.4` Agent 达 **85.1%**、`Gemini 3 Flash` Error **40.0%**、`Llama-4 Maverick` Joint **30.4%**；跨模态呈现反向剖面——Step 准确率随 Text (`69%`) → Image (`62%`) → Video (`60%`) 下降（且 `Step@0 → Step@1` 分别跳涨 `+13.9 / +16.9 / +28.1 pp`），而错因分类因视觉与行为线索更显性反而由 `17% → 24% → 37%` 上升；② **症状吸收偏差**：多模态中超过半数的 Planning、Verification 与 Coordination 上游错因被模型误判吸收为下游的 `Reasoning` 错误；③ **长度衰减**：Step 准确率从 `<3K` tokens 的 **94%** 跌至 `>12K` tokens 的 **50%**（`3–6K → 6–12K` 跌势最陡）；④ **协议结论反转（1,444 条消融）**：在原生全长上下文下 **All-at-Once 在 Step 上反超 Step-by-Step +7.6 pp**（8/10 模型 Joint 最优，且主宰三模态成本-精度 Pareto 前沿，`Qwen3.5` 文本精度以 1/7 成本媲美 `GPT-5.4`），因为 `Step-by-Step` 会因无法看到后续演化而发生「过早锁定（early commitment，平均预测偏移 `-0.91` vs `-0.41`）」；⑤ **真值 $G$ 的双刃效应（Sec 4.5）**：给出标准答案 $G$ 能显著改善依赖外部事实核对的 **Perception** 错因（`MM-DeepSearch` / `smolagents` `+9.7 pp`、`Video` `+9.1 pp`、`eva` `+11.9 pp`），却会令 **Reasoning** 错因恶化或停滞（`MM-DeepSearch` `-4.0 pp`、`Image QA` `-1.6 pp`），因为 $G$ 诱使裁判走「结果比对捷径」而跳过上游幻觉与题意误解根因。

**与主题的关系**: 当前规模最大（12,326 轨）、模态最全（文本/图像/视频）且采用「确定性缓存 + 动作保真校验热启动」消除前缀漂移的代理失败归因基准，系统改写了早期 [Who&When](../%5BICML%202025%20Spotlight%5D%20Who-and-When%20%28UW-NTU%29/) 上若干方法学结论。

## 对我们的用处

- **热启动与缓存隔离模板**：Appendix G.3 的「静态工具 SHA-256 缓存 + 网页正文/摘要分离 + 动态浏览器 `ReplayFidelityError` 中止」为复现与受控消融实验提供了极高工程可信度的隔离范式。
- **错因分解与基线设计依据**：① 6 类 18 细类错因体系可直接对照检验失败归因粒度；② 其「表面症状吸收为 Reasoning」与「$G$ 提升感知但诱发推理捷径掉分」两大实证机制（呼应 [AgenTracer](../%5BICLR%202026%5D%20AgenTracer%20%28NUS-%E6%B8%AF%E4%B8%AD%E6%96%87-NTU%29/) 的相似发现），要求我们在实验评估中严格区分过程根因与结果比对，避免暴露真值污染归因诊断。

## BibTeX

```bibtex
@inproceedings{liu2026whowhenpro,
  title={Who\&When Pro: Can {LLM}s Really Attribute Failures in {AI} Agents?},
  author={Liu, Jiale and Xi, Huajun and Zhang, Shaokun and Zeng, Yifan and Yue, Tianwei and Wang, Chi and Kang, Jian and Wu, Qingyun and Wang, Huazheng},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems (NeurIPS) Evaluations and Datasets Track},
  year={2026},
  url={https://openreview.net/forum?id=ot6saieu5V}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
