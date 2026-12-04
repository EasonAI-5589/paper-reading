# AGENTIF: Benchmarking Instruction Following of Large Language Models in Agentic Scenarios

- **论文**: AGENTIF: Benchmarking Instruction Following of Large Language Models in Agentic Scenarios
- **作者**: Yunjia Qi\*, Hao Peng\*, Xiaozhi Wang, Amy Xin, Youfeng Liu, Bin Xu, Lei Hou, Juanzi Li（清华大学；智谱 AI）
- **发表**: NeurIPS 2025 Datasets and Benchmarks Track Spotlight（[OpenReview FLiMxTkIeu](https://openreview.net/forum?id=FLiMxTkIeu)）
- **arXiv / DOI**: [arXiv:2505.16944](https://arxiv.org/abs/2505.16944)（v1 2025-05-22）
- **代码 / 数据**: [THU-KEG/AgentIF](https://github.com/THU-KEG/AgentIF) · [HF Dataset](https://huggingface.co/datasets/THU-KEG/AgentIF)
- **后续关联**: [AgentIF-OneDay（arXiv:2601.20613）](https://arxiv.org/abs/2601.20613)（xbench 团队 2026-01 发布的任务级日常 Agent 指令遵循基准）
- **Zotero**: 待补录（见 [zotero/README.md](../../../zotero/README.md)）

针对 IFEval（仅 36 词、平均 1.5 条合成约束）等传统指令遵循基准难以反映真实智能体「超长系统提示、条件触发与复杂工具规范」的问题，清华大学团队提出首个面向真实 Agent 场景的指令遵循基准 **AGENTIF**。团队收集 **50 个真实智能体应用**（40 个来自 GitHub 的开源应用含 Cursor、Manus 等 + 10 个日均约 200 活跃用户、日均 ~300 请求、累计 12 万次服务的工业级 Agent 工作流），仅取其系统提示并结合 GPT-4o 生成、相似度去重与 8 名标注员人工重写，构建 **707 条中英双语指令**（平均 **1,723 词**、最长 **15,630 词**），经语义分块抽取、跨块整合校验与三轮人工复核标出 **8,415 条原子约束**（均值 **11.9 条/指令**）。约束按二维分类体系组织（Fig. 7）：① 约束类型含 **Semantic（46.5%）**、**Formatting（38.5%）** 与新增的 **Tool（15.0%）**；② 呈现方式含 **Vanilla（69.8%）**、**Condition（19.6%，在约 42.6% 的真实应用任务中出现）** 与 **Example（10.6%）**。评测阶段对每条未跳过的激活约束采用三类判别器之一（纯 Python 代码校验、`gpt-4o-2024-11-20` LLM 裁判，或“LLM 抽片段 + 代码校验”混合验证），在温度 0 下报告单约束遵循率 **CSR** 与全约束零失误指令通过率 **ISR**。15 个模型的系统评测（Table 2）暴露出四大关键现象：① **全线表现不佳**：所有模型完美遵循率（ISR）均不足 `30%`——榜首 `[T]o1-mini` CSR 仅 **59.8%** / ISR **26.9%**，`[N]GPT-4o` CSR **58.5%** / ISR **26.4%**（相对 IFEval `87.0%` 暴跌），`[N]Qwen3-32B` **58.4% / 24.9%**，`[T]QwQ-32B` 获最高 ISR **27.2%**（CSR `58.1%`），`[T]DeepSeek-R1` **57.9% / 22.2%**，`[T]GLM-Z1-32B` **57.8% / 23.8%**，`[N]DeepSeek-V3` **56.7% / 21.9%**，`[N]Claude-3-5-Sonnet` **56.6% / 24.9%**，`[N]Llama-3.1-70B-Instruct` **56.3% / 20.9%**，而学术界 SFT 专训模型 `Crab-DPO-7B`（`47.2% / 10.1%`）与 `Conifer-DPO-7B`（`44.3% / 10.7%`）差距显著；② **条件与工具约束成最大短板**：各模型对 `Example` 约束表现较好（主流模型 `69.2%–87.0%`），却在 `Condition`（主流模型 `35.0%–41.5%`，全模型 `24.3%–41.5%`）与 `Tool`（`39.8%–45.7%`）上集体失分；把失败条件约束剥去触发条件改为 Vanilla 约束的对照实验证明，**超过 30%** 的错误出自“是否触发条件”判断失败；各抽样 50 例工具错因分析显示，主要错误为**调用禁用工具（Disallowed Tool Usage）**与**遗漏必调工具（Omission of Required Tools）**，且思考模型比非思考模型更频繁漏调必选工具（倾向过度依赖内部知识）；③ **超长指令坍塌与元约束冲突**：随指令长度与约束数量增加，性能单调下滑，当长度超过 **6,000 词**时所有模型 ISR 跌至近乎 **0**；约 **25%** 指令内含统治其他约束的 **元约束（Meta Constraints）**（约束选择 `91.4%`、约束细化 `7.5%`、约束优先级 `1.0%`），其中“仅满足指定一条而忽略其余”的约束选择得分最低。

### 同期关联工作：AgentIF-OneDay（arXiv:2601.20613）

作为视角从“单轮长提示文本”向“日常端到端多文件 Agent 产品”延伸的伴随工作，xbench 团队于 2026-01-30 发布 **AgentIF-OneDay**（[arXiv:2601.20613](https://arxiv.org/abs/2601.20613)，核心贡献者 Kaiyuan Chen、Qimin Wu、Taiyu Hou、Tianhao Tang、Xueyu Hu、Yuchen Hou；代码 `github.com/xbench-ai` / 数据 `huggingface.co/xbench-ai`）。基准包含 **104 道日常高频任务与 767 个实例级二元 Rubric 评分点**（正向奖励 `72.8%` / 负向关键违约罚分 `27.2%`；Content `385`、Form `244`、Execution `138` 分；覆盖 Work `59.6%` / Study `23.1%` / Life `17.3%`，支持最多 10 个附件，含 `.pdf` `31`、`.png` `19` 及 `.html/.xlsx/.pptx` 等），按交互模式划分为 **Open Workflow Execution（53.8%）**、需从附件反推隐含排版/定价规则的 **Latent Instruction Inference（25.0%）** 与多轮迭代修订的 **Iterative Refinement（21.2%）**，并通过从人类种子题抽取工作流 + `Gemini-2.5-Pro` 与搜索配图合成扩增至多领域。评测端结合 HTML 渲染、VLM 视觉解析与 Google Search 实时事实核查，选用与人类在 28 题 171 项上一致率达 **80.1%** 的 `Gemini-3-Pro-preview` 担任裁判（高于 `Gemini-2.5-Pro` `73.9%` 与 `GPT-5.1` `63.8%`）。在 2025 年 12 月测试的 4 款通用商业 Agent 上，纯 API 编排产品与 Agent RL 原生系统展现能力持平：`Manus` 均分 **0.645**（平均耗时 `500.0s`）、`Genspark` **0.635**（`484.1s`）、`ChatGPT-Agent` **0.626**（`665.1s`）、`Minimax-Agent` **0.562**（`1416.2s`）；其中**从附件挖掘隐式约束（Latent Instruction）是四者共同的瓶颈**（`Genspark 0.719`、`ChatGPT-Agent 0.613`、`Manus 0.610`、`Minimax-Agent 0.510`），且不同产品在 Work（`ChatGPT-Agent` 第一 `72.18`）、Life（`Manus` 第一 `73.40`）与 Study（`Genspark` 第一 `71.19`）各擅胜场。

**与主题的关系**: 分别从「真实系统提示的原子化条件/工具/元约束遵循（AgentIF）」与「多附件工作流+隐式规则推理+正负 Rubric 交付（AgentIF-OneDay）」两层确立了 Agent 指令遵循评测的标尺。

## 对我们的用处

- **指令膨胀阈值与元约束冲突预警**：`AGENTIF` 实证 `>6,000` 词时全约束通过率几近归零，且“二选一”元约束极易诱发冲突失误；在编写 Agent 系统提示或外挂指导文档时应避免堆砌互相覆盖的长规则，优先采用示例（`Example` 遵循率 `69.2%–87.0%`）与分步拆解。
- **定位思考模型与端到端 Agent 的两类盲区**：强推理模型易在单轮长指令中跳过必调工具（依赖内部知识），而端到端商用 Agent 在 `AgentIF-OneDay` 上普遍卡在“从附件反向提炼隐式格式/业务规则”（`Latent Instruction`），二者可作为指令遵循类失败归因的预设标签。
- **混合校验与正负分 Rubric 设计借鉴**：`AGENTIF` 的“LLM 定位片段 + Python 确定性核验”与 `AgentIF-OneDay` 的“Bonus 能力点 + Penalty 关键违约扣分 + HTML 渲染视觉裁判”共同提供了可落地的复杂交付物自动评测模板。

## BibTeX

```bibtex
@inproceedings{qi2025agentif,
  title     = {AGENTIF: Benchmarking Instruction Following of Large Language Models in Agentic Scenarios},
  author    = {Qi, Yunjia and Peng, Hao and Wang, Xiaozhi and Xin, Amy and Liu, Youfeng and Xu, Bin and Hou, Lei and Li, Juanzi},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track},
  year      = {2025},
  note      = {Spotlight; arXiv:2505.16944; OpenReview: FLiMxTkIeu},
  url       = {https://openreview.net/forum?id=FLiMxTkIeu}
}

@article{chen2026agentifoneday,
  title   = {AgentIF-OneDay: A Task-level Instruction-Following Benchmark for General AI Agents in Daily Scenarios},
  author  = {Chen, Kaiyuan and Wu, Qimin and Hou, Taiyu and Tang, Tianhao and Hu, Xueyu and Hou, Yuchen},
  journal = {arXiv preprint arXiv:2601.20613},
  year    = {2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
