# JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution

| 元信息 | |
|---|---|
| **标题** | JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution |
| **作者** | Guibin Zhang, Leo Lu, Fangzhou Xie（三人为 Core Contributors），Kang Zhu, Junhao Wang, Zhifei Xie, Zhaochen Yu, Zihang Liu, Zhongxiang Sun, Qiankun Li, Yue Liao, Heng Chang, Xiaobin Hu, Qibing Ren；通讯 Wangchunshu Zhou, Chuanrui Hu, Yafeng Deng, Shuicheng Yan |
| **机构** | NUS、EverMind AI、NTU |
| **发表** | arXiv 预印本（v1 2026-08-26，32 页；v2 2026-09-03，24 页；cs.CL；未见会议发表信息） |
| **arXiv** | [arXiv:2608.25593](https://arxiv.org/abs/2608.25593) |
| **代码 / 权重 / 数据** | [bingreeky/JIT](https://github.com/bingreeky/JIT)（MIT，只有推理和评测，没有训练代码）、[JIT-Agent/jit-27b](https://huggingface.co/JIT-Agent/jit-27b)（Apache-2.0）、[jit-meta-harness](https://huggingface.co/datasets/JIT-Agent/jit-meta-harness)（训练数据的一个子集，2,852 条） |
| **类型** | 方法论文（训练一个专门写 Harness 的模型） |
| **Zotero** | 待补录（2026-12-02 阅读时本机 Zotero 没开，`Connection refused`） |

> 当前深度：收录 + 通读（2026-12-02 读完 v2 正文和附录；附录 C 的 9 张案例图里 C.1–C.3 看了图，C.4–C.9 只读了图注和文字）。
> 图表都截自官方 v2 PDF。另外读了 v1、官方代码（commit `ababa06`）、模型卡和公开训练数据，用来核对论文没写清的地方；没有运行代码。

## 一句话总结

训练一个 27B 模型，让它看到任务后当场写出一套 Harness（记忆、规划、动作、工具四个模块的代码），再交给别的模型去执行：9 个基准上 GLM-5.2 平均 74.1 → 81.8，DeepSeek-V4-Flash 66.7 → 75.5（Table 2，p.8）。读的时候要记住两点：**全文没有消融，看不出这些提升里有多少来自训练**；涨得最多的两个规划基准，公开训练数据里有和测试题一一对应的改写题。

## 核心贡献

1. **Model-as-a-Harness（Sec 1）**：Harness 不再是提前搜好、到处复用的一份，而是由模型按每道题现写。
2. **四模块协议 + HarnessFactory（Sec 3）**：把 Harness 固定成记忆、规划、动作、能力编排四个接口，并把 13 套已有框架重写成同一接口，作参考库和训练素材。
3. **三阶段训练（Sec 4）**：先学会写，再学会修，最后用强化学习学会「写得比库里现有的更好、更快、更便宜」（Evo-GDPO）。

## 对我们的用处

- **按题生成 Harness 的最小接口**：`memory / planning / action / tool_policy` 四个 Python 文件加一个 `prompt.yaml`，由固定内核加载执行。想让 Agent 自己改 Harness 时，这个接口比「随便改整个仓库」好控制，也好比较。
- **留存规则可以直接抄**：新 Harness 分数不低于库里最好的，并且至少在分数、延迟、成本里有一项严格变好，才进库；效率奖励只有在分数不掉时才给（Eq. 6，p.6）。
- **做对照实验时的反面提醒**：要证明「训练出来的 Harness 生成器」有用，至少要跑三个对照：没训练的底座来写、直接用参考库里最好的一套、随机选一个候选。这篇一个都没跑。

## 1. 它要解决什么？

现在的做法大多是提前搜出一套 Harness，以后所有任务都用它，作者叫 AOT（ahead-of-time）。但不同任务要的框架不一样：广度搜索要并行，终端任务用简单的串行循环就好，深度研究要管理证据。作者改成 JIT（just-in-time）：题来了再写。

![Figure 1](images/fig1-overview.png)

*Figure 1（原文 p.2）：左边三类任务进来，中间 JIT-Agent 按协议 $\Pi$ 生成四个模块，右边得到三套结构不同的 Harness：深度研究用「候选 × 线索 × 文档」证据表，产物生成用 DAG 加产物库，自动研究用进度板加确定性校验。执行的是别的现成模型（图中 Off-the-shelf agentic LLM）。*

![Table 4](images/table4-paradigms.png)

*Table 4（原文 p.17）：作者对同类工作的划分。和它最近的是 Harness-R1，同样训练生成器、学修复、在线演化，差别只在「是不是按题现写」。这张表只比结构，没有比分数。*

## 2. Harness 被拆成哪四块？

每一步按固定顺序走（Eq. 3，p.4）：

1. **记忆 M**：把完整历史压成这一步要看的内容。
2. **规划 P**：根据任务和当前视图给出这一步的局部指令，可以为空。
3. **能力编排 F**：从工具和技能里挑这一步能用的子集。
4. **动作 A**：更新控制状态，发出工具调用或最终答案。

![Table 1](images/table1-seed-bank.png)

*Table 1（原文 p.5）：种子库里的 13 套手写 Harness。最后一列几乎全是 Full registry，说明「按步骤收放工具」在种子库里基本没有，生成的 Harness 里才多起来（例如下面的 Turnstile）。代码里只放了 11 套，少了 ReAct 和 AOrchestra。*

## 3. 怎么训练出来的？

底座是 Qwen3.6-27B。

![Figure 2 编号红框标注](images/annotated/fig2-training-pipeline-boxes.png)

*Figure 2（原文 p.5，红框标注版；[原图](images/fig2-training-pipeline.png)）*

- **`[1]` 学会写（Stage I）**。更强的冻结教师给每道题写 Harness，每次看 3 套同类型的种子作参考，只留下通过协议检查并跑得通的做 SFT。再做 DPO：只有分数更高、延迟和成本都不变差、且至少一项变好的才算更优（Eq. 4）。
- **`[2]` 学会修（Stage II）**。跑挂的 Harness 配上结构化报错，让教师改，只保留两轮内修好的轨迹来模仿（Eq. 5）。
- **`[3]` 学会超过现有的（Stage III，Evo-GDPO）**。同一道题采样一组候选，和库里检索到的最好一套用同样的执行模型、预算、种子来比。
- **`[4]` 三路奖励分开归一化（Eq. 6–7）**。分数一路，延迟一路，成本一路，各自在候选组内归一化再加权，分数权重大于后两者之和；后两路只有在分数不低于现有最好时才生效。最后按留存规则更新库。

推理有两种模式（Sec 4.2）：**静态**是并行写 N 套、选 1 套、只执行这 1 套；**流式**是做完一题把结果用来更新库，下一题检索新库，模型参数不动。

怎么选那 1 套，论文没写。代码里是用生成模型自己给每个候选算对数概率之和，取最大的；用闭源接口时改成让模型当裁判（`jit/selector.py`）。N 默认 3。

## 4. 效果怎么样？

![Table 2](images/table2-main-results.png)

*Table 2（原文 p.8）：9 个基准，JIT 两行和同名裸模型配对。18 对全涨；GLM-5.2 那行在 7 列第一，V4-Flash 那行在 Shopping 第一，只有 Travel 输给 GPT-5.6（83.0 对 84.9）。*

- 涨幅很不均匀：最大的是 V4-Flash 的 Shopping +24.8 和 GLM-5.2 的 Travel +20.2；工作区类最小，V4-Flash 的 Office +2.4、Odyssey +2.0。
- 摘要说 V4-Flash 在 DeepSearchQA 超过 GPT-5.6（+9.1），但同一列裸的 GLM-5.2（89.2）、Gemini 3.5 Flash（88.0）、Kimi（87.8）都高于它的 85.1。

![Table 3](images/table3-harness-comparison.png)

*Table 3（原文 p.8）：固定执行模型，和 5 个现成 Harness 比。6 个格子里 4 个分数第一；V4-Flash 的 AgentIF 输给 Claude Code（63.8 对 66.9），Qwen3.6-Flash 的 DeepSearchQA 输给 NanoBot（70.3 对 74.2）。token 和成本 6 格全部最低。*

![Figure 3](images/fig3-cost-performance.png)

*Figure 3（原文 p.9）：横轴单题成本，纵轴分数，实心是 V4-Flash，空心是 Qwen3.6-Flash。DeepSearchQA 的前沿上只有 JIT + V4-Flash（85.1，$0.066）；AgentIF 前沿是两个 JIT 点加 Claude Code。*

![Figure 4 编号红框标注](images/annotated/fig4-model-pairs-boxes.png)

*Figure 4（原文 p.9，红框标注版；[原图](images/fig4-model-pairs.png)）：6 个执行模型 × 4 个基准，24 对都高于 ReAct，平均 +7.6（DeepSeek V4 +10.2、Qwen3.6 +4.0、Mimo-V2.5 +8.6）。注意纵轴不从 0 开始。*

- **`[1]` 基线和 Table 2 对不上**：JIT + V4-Flash 在 DeepSearchQA 都是 85.1，但 Table 2 的裸模型是 76.2（+8.9），这里的 ReAct 是 66.1（+19.0）。
- **`[2]` 另一处**：V4-Pro 的 Shopping，Table 2 是 71.1，这里是 81.6。按这里的 ReAct 算，V4-Pro（81.6）离 JIT + V4-Flash（83.9）只差 2.3 分，而按 Table 2 差 12.8 分。
- **`[3]` 样本口径**：图注说 OfficeBench 用 50 题子集，指标是成功率。单次 50 题的成功率只能是 2 的倍数，而图里有 61.0、63.4、73.0、75.0；其中 61.0 和 63.4 与 Table 2 完全相同。

![Figure 6](images/fig6-streaming.png)

*Figure 6（原文 p.18）：静态（虚线）对流式（实线），上排累计准确率、中排单题成本、下排工具调用数。从 PDF 矢量曲线读末端，静态 / 流式：Shopping 78.9 / 84.3，Travel 58.0 / 61.9，OfficeBench 60.5 / 64.8。原文没写这些数值，也没写用的哪个执行模型。*

## 5. 它写出来的 Harness 长什么样？

![Figure 5](images/fig5-palimpsest.png)

*Figure 5（原文 p.10）Palimpsest：把「找联系人 → 去掉 Tom → 排序 → 建表 → 发邮件」编成 DAG，最多 2 个线程、深度 3，记忆里存每步的产物。*

![Figure C.3](images/figC3-turnstile.png)

*Figure C.3（原文 p.19）Turnstile：先把旅行要求变成清单，每类证据一个桶，桶没填满就不给 `final_answer` 这个工具。这里的记忆不是为了压缩，而是当作「没收集齐不许交卷」的门。这道题（重庆 → 郑州，11 月 12–18 日，3 人 2 间）就是测试集的第 117 题。*

其余 8 个案例（附录 C，p.18–23）：

| 名字 | 任务 | 做法 |
|---|---|---|
| Trapdoor | 多跳找人 | 造一个 `delegate` 工具，调用时开一个最多 5 步的子 Agent |
| Origami | 凑一套衣服 | 分层子任务，分支太长时只折叠当前上下文 |
| Gearbox | 找餐厅并做网页 | 一个阶段变量同时切换工具和记忆格式 |
| Pegboard | 六条线索认人 | 候选 × 线索矩阵，空格和矛盾决定下一步搜什么 |
| Appraiser | 本草识别 | 给每步证据打分，只展示首、尾和分最高的 K 条 |
| Abacus | 统计计算 | 数值由解释器算好，以结构化状态写进后续步骤 |
| Player Piano | 批量改配置 | Python 派发器逐文件改，不用模型就能校验 |
| Mulligan | 改名一个文件 | 只给相关工具，失败就原地重来，最多 2 次，成功才写入历史 |

这些案例是作者挑的，论文没有统计生成结果里有多少真的换了结构、修复用了几轮、多少次最后跑不通。

## 6. 代码和数据里核对到的事

| 核对项 | 论文怎么写 | 实际看到的 |
|---|---|---|
| 公开权重是不是论文里的模型 | 三阶段训练的 JIT-Agent-27B | 模型卡写「在 Stage-I 模型上，用最终研究版 checkpoint 蒸馏得到」，不是最终版本身 |
| 参考材料 | 检索少量高质量 Harness 作参考 | 默认把 11 套种子的文字说明全放进提示（约 13k token），没有检索；另一种模式是随机抽 3 套源码 |
| 流式演化 | 有（Fig 6） | 代码里没有库的更新和检索 |
| 基准 | 9 个 | 7 个，没有 BrowseComp-Plus 和 PinchBench |
| 训练任务来源 | 「已有基准和环境」+ 合成任务（p.5 引的是 WebWalker、TaskCraft、ClawGym 和 Song et al. 2026） | 公开子集 1,427 道题里，除了 ClawGym 等，还有 DeepPlanning-Travel 117 道、Shopping 117 道、AgentIF 94 道格式的题 |

**训练题和测试题一一对应（本条是我们自己核对的，论文没有提）**：

- **Travel**：117 道训练题的编号是 `travel_zh_0…119`，测试集 120 道，只缺 33、61、91。把同编号的两道放在一起比，出发地和目的地 117/117 相同，连出发日期也相同的 116/117；换成不同编号来配，三项都对上的只有 1.5%。约束、人数、预算是重写的。
- **Shopping**：117 道的编号是 `levelX_caseY`，120 个测试编号里占 117 个。测试集每个 case 有自己独立的商品库；训练题里 41 处带引号的商品名，41 处都能在同编号的测试商品库里找到，换别的 case 只有 22%。
- **没有的**：没有查到原文相同的题（Travel 中英文、Shopping、AgentIF、DeepSearchQA、OfficeBench，去标点后按 60 字符片段比对都是 0），Travel 训练题里也没有出现测试题的标准酒店名或火车车次。AgentIF 的 94 道和测试题不相似。xBench 题目加密、OdysseyBench 目录结构不同，没有查。

这不是答案泄漏：模型学的是写 Harness，执行的是别的模型。但训练时见过同一条路线、同一个商品库、同一套工具的题，「换任务也能适应」在这两个基准上就说不清了，而它们正好是 Table 2 涨幅最大的两列。

## 局限与读者批判

- **作者写明的局限**：v2 没有局限一节。v1 的 Future Work（p.18）说不必像本文这样把整个框架都现写，生产环境可以保留稳定核心，只让模型改其中一部分；v2 删掉了这段。
- **阅读分析（非原文主张）**：
  1. **没有任何消融。** 没有「不训练的 Qwen3.6-27B 来写」「更强的闭源模型来写」「直接用 13 套种子里最好的一套」「去掉 Stage II / III」「N 取 1」这些对照。官方代码自带「用任意模型当生成器」和「固定种子跑分」两个入口，这些对照都能跑。没有它们，Table 2 只能说明「换成按题写的 Harness 比默认框架好」，说明不了「Harness intelligence 可以训练出来」。
  2. **「默认框架」没说清，而且两处不一致。** Table 2 的 vanilla 没写用的什么框架，和 Figure 4 的 ReAct 在同一模型上差 10 分（DeepSearchQA 76.2 对 66.1）。在 Table 3 里，V4-Flash 光换成 Claude Code 就有 79.6，换成 NanoBot 有 80.4。
  3. **Table 2 用的是静态还是流式没写。** 如果 Figure 6 的执行模型就是 V4-Flash（末端数值接近 Table 2 的 V4-Flash 行，不接近 GLM-5.2 行），Table 2 的 83.9 / 61.3 / 63.4 更接近流式（84.3 / 61.9 / 64.8）；静态的 OfficeBench 60.5 还略低于裸模型的 61.0。这一条是推断。
  4. **生成 Harness 的开销很可能没算。** 一套 Harness 约 3.1 万字符（公开数据中位数，按 4 字符 1 token 约 7.7k token），每题写 3 套，每套的提示光参考材料就有约 13k token。代码里报告的 token 数只取执行那一步；论文没说 Table 3 包不包含生成。另外，Table 3 固定 Harness 的单价几乎恒定（V4-Flash 约 $0.141 / 百万 token），看不出缓存折扣；JIT 那几行是 $0.165–0.204，口径看起来不同。
  5. **没有重复实验和误差。** 主表全是单个数字，很多差距在 2–5 分，OfficeBench 和 Odyssey 的提升不一定超过波动。
  6. **和最近的对手没比。** Table 4 列的 Meta-Harness、AHE、RHI、Harness-R1 都没进实验；特别是 Harness-R1 也训练生成器。
  7. **选择规则偏好短输出。** 对数概率之和会随长度变小，更长、更复杂的 Harness 天然吃亏；论文没有分析。
  8. **「跨模型迁移」是换执行模型**，生成器训练时的执行模型集合 $\mathcal{M}$ 没写有哪些，不能排除测试的执行模型训练时就见过。

## 与相关工作及 Agent 主线的关系

| 论文 | 关系 |
|---|---|
| [HyperHarness](../%5BArxiv%202611.29062%5D%20HyperHarness/) | 最像：也是训练一个共享生成器、部署时单遍写出 Harness，但按用户历史定制，不按题 |
| [Meta-Harness](../%5BArxiv%202603.28052%5D%20Meta-Harness/)、[AutoHarness](../%5BArxiv%202603.03329%5D%20AutoHarness/)、[RHI](../%5BArxiv%202607.15524%5D%20RHI/) | 本文归为 AOT，只在 Table 4 里比结构 |
| [Rethinking Harness Evolution](../%5BArxiv%202607.12227%5D%20Rethinking-Harness-Evolution/) | 这篇缺的等预算基线和留出集检验，可以照那篇的做法补 |
| [BaseRSI](../%5BArxiv%202611.24578%5D%20BaseRSI/)、[MASS](../%5BArxiv%202610.12176%5D%20MASS/) | 都把 Harness 的作用放进权重；那两篇改执行模型，这篇改写 Harness 的模型，执行模型不动 |
| [MemEvolve](../../Memory/%5BArxiv%202512.18746%5D%20MemEvolve/)、[G-Memory](../../Memory/%5BNeurIPS%202025%5D%20G-Memory/)、[MemGen](../../Memory/%5BICLR%202026%5D%20MemGen/) | 同一一作的前作；MemEvolve 只演化记忆模块，这里扩到四个模块 |

## BibTeX

来自 arXiv 官方导出（2026-12-02 核对）：

```bibtex
@misc{zhang2026jitagentscalingharnessintelligence,
      title={JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution},
      author={Guibin Zhang and Leo Lu and Fangzhou Xie and Kang Zhu and Junhao Wang and Zhifei Xie and Zhaochen Yu and Zihang Liu and Zhongxiang Sun and Qiankun Li and Yue Liao and Heng Chang and Xiaobin Hu and Qibing Ren and Wangchunshu Zhou and Chuanrui Hu and Yafeng Deng and Shuicheng Yan},
      year={2026},
      eprint={2608.25593},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2608.25593},
}
```
