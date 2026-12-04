# Letting Models Manage Their Own Context: Where We Stand

| 元信息 | |
|---|---|
| **标题** | Letting Models Manage Their Own Context: Where We Stand |
| **作者** | Alessio Devoto, Avinash Vem, Tara Safavi, Sanjay Kariyappa, Yu-Hsuan Tseng, Paul Furgale, Ricardo Silveira Cabral |
| **机构** | NVIDIA |
| **发表** | NVIDIA Technical Report，arXiv 预印本（v1，2026-11-25，cs.AI，15 页；未见会议发表信息） |
| **arXiv** | [arXiv:2611.34147](https://arxiv.org/abs/2611.34147) |
| **代码** | NOOA 框架：[NVIDIA-NeMo/labs-OO-Agents](https://github.com/NVIDIA-NeMo/labs-OO-Agents)（论文正文没给本文实验的代码链接，这是 NOOA 框架本身的仓库） |
| **类型** | 实证研究（不提新方法、不训练模型，全文没有表格，结论都在 11 张图里） |
| **Zotero** | 待补录（2026-12-02 两次读的时候本机 Zotero 都没开） |

> 当前深度：基础收录 + 通读（Ordinary reading，2026-12-02 对照 PDF 全文和全部图重读过一遍）。还没做逐节批读。

## 一句话总结

同一个 Agent 框架（NOOA）里，把「什么时候压缩上下文、压哪一段」从框架的固定规则换成模型自己调 API 决定，在 8K–512K 的上下文预算下对比四个前沿模型：**会用这个 API 的模型在紧预算下明显更好（GPT-6.1 Sol 在 32K 预算、OfficeQA Pro v2 上 21% → 56%），但收益高度依赖模型——Claude Opus 5.5 基本不用这个 API，在 16K–64K 预算下反而比框架管的低；另外推理引擎复用编辑点之后没变的那段 KV cache，每次请求能再省 4–15% 的 prefill 计算。**

## 方案是什么，贡献是什么

**方案是「模型 + 框架」，不是纯模型。** 没有训练，没有新模型，也没有新算法。框架（NOOA）照常负责跑循环、保存事件历史、执行压缩、归档原文、守住窗口上限；改动只有一处：把「什么时候压、压哪一段、摘要怎么写」这个决定从框架的固定规则交给正在做任务的模型。

模型怎么下这个决定：NOOA 里模型是靠写 Python 代码来行动的（代码在一个类似 Jupyter 的环境里执行，能访问 Agent 对象 `self`，见 NOOA 仓库 README）。压缩就是模型写一行 `self.events.collapse("3", "17", summary_text="...")`，框架执行它。

| 事情 | 框架管 | 模型管 |
|---|---|---|
| 决定何时压 | 框架，用量到 80% | 模型，看着用量指示自己定 |
| 决定压哪段 | 框架，除最近 10 条外的旧历史 | 模型，任选一段连续事件 |
| 写摘要 | 框架另请一个模型写 | 做任务的模型自己写 |
| 执行替换、归档原文 | 框架 | 框架 |
| 取回原文 | 论文没提 | 模型按原标签取 |
| 超出窗口上限时兜底 | 框架丢最旧事件重试 | 同左 |

**贡献**。论文没有列贡献清单，引言里只有四条「takeaway」。按内容归纳是三件事：

1. **一次横评**：同一套 API、同一个框架下，4 个前沿模型 × 7 档窗口 × 2 类任务，对比框架管和模型管（第 4 节）。
2. **行为分析**：模型用不用这个 API、压多狠、压完取不取回、多早开始压，以及拿掉「85% 再压」指令之后的变化（第 5–6 节）。全文唯一的消融是拿掉这句指令。
3. **推理侧原型**：在 SGLang 里实现后缀 KV 复用，接上这套 API，用 Qwen3.6-27B 量出每次请求 prefill 少 4–15%（第 7 节）。

这三件事里没有一件是首创：上下文 API 是 NOOA 2026-07 发布时就有的，让模型管上下文的想法见 SideQuest、Context Language Models、MEMENTO 等，后缀 KV 复用由 Context Language Models 等提出。这篇的价值在于把它们放到同一套设置下量了一遍。

实验用了两套互不相干的环境：横评和行为分析跑的是四个闭源或 API 模型；KV 复用要改推理引擎里的缓存，只能在自己部署的开源模型（Qwen3.6-27B）上做。所以「提分」和「省 prefill」不是在同一个模型上同时测到的。

## 对我们的用处

- **Agent 评测方向**：比较「框架 × 模型」时不只报总分。这篇的分析框架可以直接搬：预算扫频当压力旋钮，再看四个行为指标（API 调用率、单次压缩倍数、压完又取回的比例、第一次压缩时用了多少预算）。
- **Harness 和 Skill 设计方向**：给模型上下文管理接口时，要同时给实时用量和「到多少再压」的明确指令，否则部分模型会过早压缩并掉分（第 6 节）；对不主动用接口的模型要留框架兜底。
- **推理侧**：自己部署开源模型跑长程 Agent 评测时，后缀 KV 复用能省 prefill，先了解，暂不动手。

## 两种策略（Figure 1、Listing 2）

![Figure 1 编号红框标注](images/annotated/fig1-harness-vs-model-driven-boxes.png)

- **[1] 框架按阈值触发**：用量过 80% 预算时，框架让一个模型写摘要。模型只负责写，不决定时机和范围。
- **[2] 只压最旧的**：初始指令和最近 10 条事件原样保留，更早的全部并成一段摘要。图里 12 条事件只压了 e1–e2。
- **[3] 模型自己挑一段**：模型看到用量指示（图中 85%），自己选 e3–e9 写摘要，e1–e2 和 e10–e12 不动。
- **[4] 原文归档可取回**：被压的事件不删，按原标签归档，之后能用 `self.events["9"]` 取回。

接口只有两个操作（Listing 2，原文 p.3）：

![Listing 2](images/listing2-context-api.png)

## 实验设置（第 3 节）

| 项 | 内容 |
|---|---|
| 任务 | OfficeQA Pro v2：90 道美国联邦收支问答，要在大量预解析文档里检索和阅读，上下文涨得快。MLE-bench Lite：22 个 Kaggle 赛题，写代码、调试、提交 |
| 模型 | GPT-6.1 Sol、Kimi K3、DeepSeek V4 Pro、Claude Opus 5.5 |
| 框架管（harness-driven）| 用量到 80% 时摘要较早历史，保留初始指令和最近 10 条事件 |
| 模型管（model-driven）| 给四样东西：上下文 API、实时用量指示、「用量到 85% 再考虑压缩」的指令、快到上限时的压力警告 |
| 预算 | 8K–512K，是单次请求大小的硬上限。超了就丢最旧事件重试，连续 3 次失败记为答错 |
| 指标 | OfficeQA：通过题数 / 90（出错也算进分母）。MLE-bench Lite：22 题的平均排行榜百分位（没分数记 0）|

缩小预算是为了提高「任务需要的量 / 窗口能装的量」这个比值，用来模拟更长的任务。

## 关键结果

下表中带 ≈ 的数字是从图上读的，其余是正文原数。

| 发现 | 设定 | 结果 | 出处 |
|---|---|---|---|
| 紧预算下提分 | OfficeQA Pro v2，32K，GPT-6.1 Sol | 21% → 56%（近 3 倍）；16K 时 ≈5% → ≈13% | 第 4 节，[Figure 3](images/fig3-officeqa-budget.png) |
| 预算够大就没差别 | OfficeQA Pro v2，≥128K | 四个模型两条线基本重合 | [Figure 3](images/fig3-officeqa-budget.png) |
| 不是每个模型都受益 | OfficeQA Pro v2，Opus 5.5 | 16K：≈20% 对 ≈45%；32K：≈45% 对 ≈61%（模型管更低）。DeepSeek 提升很小 | [Figure 3](images/fig3-officeqa-budget.png) |
| 上下文压力小的任务几乎没差 | MLE-bench Lite | 只有最紧的预算有一点差别 | [Figure 4](images/fig4-mlebench-budget.png) |
| 用不用 API 差很多 | 模型管，所有预算，至少调过一次压缩的任务占比 | DeepSeek 53%、Kimi 45%、GPT 42%、Opus 4% | 第 5 节，[Figure 5](images/fig5-api-usage-rate.png) |
| 压多狠、压完取不取回 | 每次压缩后请求缩小的倍数（中位数）／事后又取回归档的比例 | GPT 3.7× ／ 18.6%；Kimi 2.1× ／ 6.9%；DeepSeek 1.8× ／ 3.5%；Opus 1.5× ／ 14.1%（Opus 样本少）| [Figure 6](images/fig6-compression-reopen.png) |
| 收到压力警告后做什么 | 64K，第一次警告之后 | Opus 88% 直接交答案；GPT 69% 先读 API 文档再压；DeepSeek 46% 先看历史再压；Kimi 49% 直接压 | [Figure 7](images/fig7-pressure-response.png) |
| 去掉「85% 再压」的指令会过早压缩 | 第一次压缩时已用预算的中位数 | Kimi（128K）84% → 29%；DeepSeek（256K）83% → 40%；Opus（128K）带指令几乎不压，去掉后在 16% 就压；GPT 变化小 | 第 6 节，[Figure 8](images/fig8-first-compaction-timing.png) |
| 过早压缩要掉分 | 去掉指令，≥128K | Kimi、DeepSeek 比框架管低约 8 分；GPT、Opus 没有类似变化（这组分数正文只给了这句话，没有图）| 第 6 节 |
| 省 token | OfficeQA Pro v2，Kimi K3 | 32K：累计输入 36M 对 62M（少 41%），43% 对 41%。64K：少约 11%，57% 对 52%。GPT 没有类似节省 | [Figure 9](images/fig9-kimi-score-vs-tokens.png)、[Figure 10](images/fig10-officeqa-score-vs-tokens.png)、[Figure 11](images/fig11-mlebench-score-vs-tokens.png) |
| 后缀 KV 复用 | Qwen3.6-27B，32K，SGLang 原型，对比标准前缀缓存 | 每次请求 prefill token 减少，模型管 ／ 框架管：OfficeQA Pro 15.1% ／ 12.6%，MLE-bench Lite 5.6% ／ 5.3%，DeepSWE 4.3% ／ 1.0% | 第 7 节，[Figure 13](images/fig13-suffix-kv-reuse.png) |
| 复用后分数变化 | 同上，复用减不复用 | 模型管：+0.000 ± 0.02、−0.011 ± 0.03、+0.013 ± 0.02。框架管：+0.000 ± 0.02、+0.081 ± 0.05、−0.043 ± 0.04 | [Figure 13](images/fig13-suffix-kv-reuse.png) |

为什么编辑上下文会让缓存失效见 [Figure 12](images/fig12-kv-invalidation.png)：标准前缀缓存只认「从头到第一个改动处」，中间换成摘要后，后面没变的内容也要重算。OfficeQA Pro 省得最多，是因为编辑点之后留下来的内容平均约 10K token，占整个提示约 60%。

## 作者写明的局限（第 8 节）

- 评测集小（90 题、22 赛题），小差距可能不显著。
- 用缩小预算来模拟长任务只是近似；超限时丢最旧事件的兜底本身会影响分数。
- 只测了四个模型，不知道它们怎么训练的；「GPT 可能专门练过上下文管理」是猜测，没验证。
- 后缀 KV 复用只在一个开源模型、一个推理引擎上测过，它是对完整重算的近似，而且只量了 prefill 计算量，没量端到端延迟和成本。

## 读的时候要留意的地方（阅读分析，不是原文说法）

- **对比的不只是「谁来决定」**。模型管这一组多拿了用量指示、85% 指令和压力警告，归档还能取回；框架管那组压掉的内容没说能不能取回。所以两组的差距是一整包东西的差距。
- **Opus 掉分更像是没了兜底**。它 88% 的情况收到警告就直接交答案，又几乎不调 API，模型管这组里就没人替它压了。论文没测「模型管 + 框架兜底」的混合方案。
- **标题数字是几十个设定里最好的一个**（4 个模型 × 最多 7 档预算 × 2 个任务）。Kimi 的 43% 对 41% 只差 2 道题。
- **「过早压缩」可能是绝对量习惯**。按 Figure 8 的读图估计，预算在 128K 以上时，去掉指令后 Opus 大约在已用 2–3 万 token 时开始压，Kimi 在 4–5 万，DeepSeek 在 8–10 万，预算翻倍这个量变化不大。论文没有这样换算。
- **「分数没有可测的变化」对模型管成立，对框架管要打折**。Figure 13 里框架管的两项（+0.081 ± 0.05、−0.043 ± 0.04）超出了各自的误差范围，方向一正一负，论文没解释，也没说 ± 是什么口径。
- **后缀 KV 复用不是模型管专属**。框架管也省了 12.6%、5.3%、1.0%，这项技术和「谁来决定」是两件独立的事。
- 行为统计（Figure 5–7）没给分母，Figure 3 的重复次数也没写。

## 与 Agent 主线的关系

- **定位**：属于「模型主动管理自己的上下文」这条线的横评报告。同一条线上，论文第 9 节点到的有 MemGPT、Recursive Language Models、MEMENTO、AgentFold、Context-Folding、SelfCompact、Context Language Models、SideQuest。本仓库里相关的是 Memory 子方向的 [AgeMem](../../Memory/%5BArxiv%202601.01885%5D%20AgeMem%20%28%E9%98%BF%E9%87%8C-%E6%AD%A6%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/)（把记忆操作做成工具并用 RL 训练）。
- **差异**：这篇不训练模型，只在同一套 API 下横评现成模型，并把推理引擎的缓存复用一起量了。结论指向两个后续方向：训练模型学会何时压、压什么；让推理引擎支持便宜的上下文编辑。

## BibTeX

来自 arXiv 官方导出（2026-12-02 核对）：

```bibtex
@misc{devoto2026lettingmodelsmanagecontext,
  title={Letting Models Manage Their Own Context: Where We Stand},
  author={Alessio Devoto and Avinash Vem and Tara Safavi and Sanjay Kariyappa and Yu-Hsuan Tseng and Paul Furgale and Ricardo Silveira Cabral},
  year={2026},
  eprint={2611.34147},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2611.34147}
}
```
