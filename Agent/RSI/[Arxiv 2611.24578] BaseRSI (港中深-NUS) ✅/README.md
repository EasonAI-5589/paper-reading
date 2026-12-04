# BaseRSI: Recursive Self-Improvement of a Base Vision-Language Model via Training-Free Harness Internalization

| 元信息 | |
|---|---|
| **标题** | BaseRSI: Recursive Self-Improvement of a Base Vision-Language Model via Training-Free Harness Internalization |
| **作者** | Mingda Zhang*, Yuanhao Dong*, Qiang Huang, Rui Qian, Yanjin Li, Zhenyu Liu, Xiao Huang, Zihao Yang, Jian Wang, Pinjia He, Xiaoying Tang（* 共同一作） |
| **机构** | 香港中文大学（深圳）、新加坡国立大学、复旦大学、UIUC、墨尔本大学、上海交通大学 |
| **发表** | arXiv 预印本（v1 2026-11-18，v2 2026-12-01，cs.CV / cs.AI，35 页；未见会议发表信息） |
| **arXiv** | [arXiv:2611.24578](https://arxiv.org/abs/2611.24578) |
| **代码 / 权重 / 数据** | [beita6969/BaseRSI](https://github.com/beita6969/BaseRSI)（只放改进流水线，不含测试集评测；2026-12-02 查仓库没有许可证文件）、[BaseRSI-27B](https://huggingface.co/beita6969/BaseRSI-27B)、[BaseRSI-Dataset](https://huggingface.co/datasets/beita6969/BaseRSI-Dataset) |
| **类型** | 方法论文（免反向传播的权重编辑 + Harness 自进化） |
| **Zotero** | 待补录（2026-12-02 阅读时本机 Zotero 本地接口不可达，`Connection reset by peer`） |

> 当前深度：收录 + 通读（2026-12-02 对照 v2 PDF 正文、附录和全部正文图表读过一遍；案例图 10–16 只读了图注和文字）。
> 图和表都截自官方 v2 PDF。v1 和 v2 逐行比过：只有 Table 1 里 Self-consistency 和 LBS-27B 两行的标准差改了，均值和正文没变。

## 一句话总结

模型先给自己加外挂规则（Harness），通过留出验证的规则再用前向计算直接写进模型权重，部署时不带任何外挂：Qwen3.8-27B 在 5 个同分布（ID）和 5 个留出（OOD）视觉推理基准上的均值从 60.4 / 64.5 涨到 **72.1 / 70.7**（+11.7 / +6.1，Table 1，p.6）。读的时候要记住：约三分之二的增益来自「把图看得更细」这一处改动，真正写进神经元的「逐个数」流程贡献较小。

## 核心贡献

1. **Recursive Harness Internalization（Sec 4.1）**：把「外层进化 Harness」和「内层把 Harness 写进权重」接成一个循环，提规则、当教师、当路由都是同一个基座模型，全程只做前向计算。
2. **ReGap（Sec 4.2）**：不拿教师的输出当监督，改拿「这条规则在每一层单独加了什么」当监督。
3. **ReKey（Sec 4.3）**：写到哪、写什么、写多强都靠实测，把上面的信号用岭回归压成每层 65 个神经元。

## 对我们的用处

- **Harness / Skill 自进化的验收门**：一条规则要在「去掉任意一个基准」后仍显著，且不能让任何一个基准显著变差，再做 Holm 校正；验收题和写规则的题不共用图片（Eq. 3，Appendix B）。可以直接用在技能和 Harness 改动的留存判断上。
- **归因对照的写法**：每个部件单独、合起来、「规则留在请求里」和「同容量的空改动」都报（Table 2）。空改动这一组能回答「是不是随便改点什么都会涨」。
- **写权重这一步暂不适用**：用闭源 API 模型的 Agent 改不了权重，而且论文只测了单轮视觉问答，没测 Agent 任务。

## 1. 它要解决什么？

给视觉模型加一条提示（「一个一个数，别按常识猜」）或者把图放大，分数常常就上去了。但这些好处住在请求里：每次提问都要重新带上，拿掉就没了，模型本身一点没变强。

![Figure 1](images/fig1-teaser.png)

*Figure 1（原文 p.1）：一只画了五条腿的狗，基座模型按常识答 4。①答错 → ②自己提候选规则并验收 → ③规则进 Harness，答对 5 → ④把规则写回权重，之后不带规则也答 5。右下角「Paid Again On Every Request」就是它要去掉的成本。*

![Figure 2](images/fig2-three-lines.png)

*Figure 2（原文 p.2）：已有三条路各卡在一处。(a) 只改 Harness，权重冻结，增益留在外面；(b) Harness 和模型一起训，只能从输出端监督，要反传，慢而且会把噪声学进去；(c) 直接改权重，改哪一层、改多强是预设的，常常改不准。(d) 是 BaseRSI。*

## 2. 怎么把一条规则写进权重？

**先说清「谁教谁」**：教师是「原模型 + 规则」，学生是「原模型」，两者是同一个模型。所以确实是用带 Harness 的版本去教不带 Harness 的版本，但没有训练：不算梯度，学的也不是教师的答案，而是规则在每一层留下的痕迹。

![Figure 3 编号红框标注](images/annotated/fig3-framework-boxes.png)

*Figure 3（原文 p.4，红框标注版；[原图](images/fig3-framework.png)）：上半是内外两层循环，下半是 ReGap 和 ReKey 的细节。*

- **`[3]` 外层：规则怎么筛出来（Eq. 3）**。模型看自己的错题提规则，每条都要在验证题上考。图里的 `Always 5`（一律答 5）在有的基准上涨、有的跌，被拒；`Count Each`（逐个数）各基准都涨，留下。标准是「去掉任意一个基准后，增益仍然显著」，这样只靠一个基准撑起来的规则过不了关。
- **`[1]` ReGap：规则在每一层到底加了什么（Eq. 6）**。把同一段回答放回模型重放。到第 $l$ 层时，回答部分的输入都用教师的，只把提示部分换成「有规则」和「没规则」各跑一次，两次输出相减就是 $g_l$。因为前面各层的影响已经抹平，这个差只属于这一层，不会重复计算。Proposition 2 说：把所有层的 $g_l$ 加回学生，学生的输出和教师完全一样。
- **`[2]` ReKey：怎么存进神经元（Eq. 7–11）**。用岭回归学一个映射：看到这一层 MLP 的输入，预测该加多少 $g_l$。再压到 64 个方向，加 1 个均值方向，正好占每层 65 个最不活跃的神经元。每个神经元存三样东西：什么时候触发（key）、看什么（readout）、写什么（value）。
- **`[4]` 为什么要做三轮（Eq. 5）**。改完之后学生的回答会变，原来拟合用的回答就不是它现在会说的话了。所以让学生自己重新作答、教师重新打标签、再拟合一次。

![Algorithm 1–3](images/algorithms-1-3.png)

*Algorithm 1–3（原文 Appendix C，p.16）：一代的完整流程、内层多轮、单层的 ReKey。Algorithm 1 第 1 行写明提规则的始终是原权重 $\theta_0$。*

**两条规则写到了两个不同的地方**。ReKey 先量一下：把学生线性注意力层的输出换成教师的，能消掉多少差距（Eq. 8）。「逐个数」这类流程消得多，写进 MLP 神经元；「看得更细」消得少，因为它改的是模型看到的东西，于是去改 patch embedding 的卷积核，让模型看原图时就像看放大后的图。

![Table 4](images/table4-config.png)

*Table 4（原文 p.17）：发布代码的配置。注意最后两行：patch 从 16 改成 8，每张图 2,048–4,096 个图像 token。正文说这是写进「随权重保存的预处理配置」的像素范围（524,288–1,048,576），所以「看得更细」不只是改权重，也提高了图像分辨率。*

8 代一共提了 269 条候选，写进权重的只有两条：第 1 代的「看得更细」，第 2 代的「逐个数」（p.16）。后者占全部权重的 0.23%，其余权重逐位不变（p.20）。

## 3. 效果怎么样？

![Table 1](images/table1-main-results.png)

*Table 1（原文 p.6）：除两个闭源参考模型外都用 Qwen3.8-27B，推理强度、token 预算、判分器相同；每个基准 128 题，跑 3 次。*

- 十个基准都是最高，但领先幅度差很多：对同底座最好的基线，BabyVision +11.7、VLMs Are Biased +7.5，而 HallusionBench 只有 +0.8，SpatialViz 只有 +0.2（SkillOpt 65.9±3.9）。BLINK 上和 GPT-6 Luna 同为 76.6。
- 最好的基线，ID 是 RRSI 65.1，OOD 是 Self-Refine 和 Two-stage zoom-in 68.4。
- 拿同一批开发题做 SFT、GRPO 基本没涨（60.9 / 65.1、61.2 / 63.9）。作者据此说增益来自 Harness 学到的东西，而不是把这批题背下来了。

![Table 18](images/table18-other-models.png)

*Table 18（原文 p.22）：换三个底座各自重跑一遍循环，30 个分数全涨；9B 的增益最小（+6.0 / +2.4）。*

## 4. 增益到底从哪来？

![Table 2](images/table2-ablations.png)

*Table 2（原文 p.7）：每组只换一个选择，最后一组是同容量的空改动。*

把表里几行连起来看：

- **大头是「看得更细」**。只加它就到 68.0 / 68.8，占总增益的 65% / 70%。只加「逐个数」是 62.8 / 65.3（Table 19，p.23）。
- **写进权重比留在请求里好**（72.1 / 70.7 对 69.6 / 68.4）。作者的解释是：规则留在请求里时，要靠路由判断哪些题该加，路由会漏；写进权重后由神经元自己判断。
- **监督每一层比监督输出好**。同一个教师，只蒸馏输出是 68.9 / 67.9。因为只有几百条回答，信号要从输出端反传过 64 层，比直接告诉每一层该加什么难得多。
- **写错地方就白写**。把「看得更细」塞进 MLP，退回 62.6 / 65.2，和只加「逐个数」差不多。

![Figure 4 编号红框标注](images/annotated/fig4-results-process-boxes.png)

*Figure 4（原文 p.7，红框标注版；[原图](images/fig4-results-process.png)）*

- **`[1]` 两处改动能叠加**：合起来比相加多 1.7 / 1.1 分，但 VisuLogic 少 3.4。
- **`[2]` 轮次**：第 1 轮就拿到大部分，第 3 轮起 ID 基本平。
- **`[3]` 为什么要实测强度**：写入强度用默认的 1.0，「逐个数」在验证题上等于没加（停在「只看得更细」的 85.6）。岭回归会把信号压小，乘到 1.8 才补回来。
- **`[4]` 省不省 token 看跟谁比**：「−34%」比的是规则留在请求里。和原模型比，每题从约 3.6k 升到约 5.5k（读图），约 1.5 倍，因为图像 token 多了。

![Table 21](images/table21-rounds.png)

*Table 21（原文 p.24）：每一轮都建成完整模型。restoration（消掉了多少和教师的差距）从第 3 轮起几乎不动，OOD 却在 88.2–90.5（满分 128）之间来回跳，部署用的第 3 轮正好是最高点。*

![Figure 5 编号红框标注](images/annotated/fig5-ablation-cost-mechanism-boxes.png)

*Figure 5（原文 p.8，红框标注版；[原图](images/fig5-ablation-cost-mechanism.png)）*

- **`[1]` 内部指标和 OOD 对不上**：`mean gap only` 的 restoration 只有 0.075，OOD 69.1；`regression-matrix directions` 有 0.576，OOD 反而 68.0。
- **`[2]` 逐个基准比**：ReGap 在 10 个基准里 9 个高于蒸馏，例外是 BabyVision。
- **`[3]` 强度**：留出差距在 1.8 处最低，验证题准确率也在 1.8 处最高。
- 其余面板：(b) 改进成本 45.5 GPU 小时；(d) 沿 $g_l$ 走一整步，差距从 0.0977 降到 0.0003，取反、打乱、换层都不行；(e) 差距主要由后半段的全注意力层消掉。

## 5. 规则真的进了权重吗？

![Figure 8](images/fig8-case-rings.png)

*Figure 8（原文 p.27）：车标被改成 5 个环。原模型 0/10，只看得更细 0/5（看清了还是按常识答 4），两处都加 6/7。BaseRSI 的思考里写着「指令说要相信直接观察」，而请求里根本没有这条指令。*

![Figure 9](images/fig9-case-rings-inside.png)

*Figure 9（原文 p.28）：同一题每档强度各跑 16 次，答对从 0/16（关）到 16/16（1.8），再到 13/16（2.0）。下半图是神经元门控：读题时基本关着，思考和作答时打开。*

![Figure 6](images/fig6-rank-steps.png)

*Figure 6（原文 p.21）：(a) rank 到 64 后不再涨；(b) 误差达到低秩理论下界；(c) 强度 1.8 时 32% 的范围内回答会引用那条不存在的指令，范围外 0.5%。*

8 个案例里有 6 个靠的是看得更细（Appendix G，p.25），车标这种纯靠「逐个数」翻盘的是少数。

![Figure 7](images/fig7-cost-vs-accuracy.png)

*Figure 7（原文 p.22）：改进成本对准确率。BaseRSI 45.5 GPU 小时、0 API token；次低的 Meta-Harness 51.4 小时、34.0M 输入 token；SFT 230.9 小时。*

## 局限与读者批判

- **作者写明的局限**：原文无，正文和附录都没有局限或未来工作一节。
- **阅读分析（非原文主张）**：
  1. **大头是分辨率，基线有没有同样的分辨率没写。** 只把图放大放进请求、权重不动，ID 就有约 67.5（读 Figure 4h），已高于所有基线；OOD 67.2（p.18）。小图的图像 token 涨得很多（Figure 13 那张从 72 到 2,115，p.32）。原文只说推理强度、token 预算、判分器相同。
  2. **「递归」打折扣。** 提规则、当路由、当教师的始终是原权重（Algorithm 1，Appendix B），改进后的模型没有参与提下一条规则；8 代里写进去的只有第 1、2 代各一条。
  3. **写进神经元的部分偏小，且集中。** 验证题 in-scope 的 +19.0 里，+14.7 来自看得更细；测试 ID 的 +4.1 约六成来自 VLMs Are Biased（78.4 → 91.1）。OOD 的 +1.9 和相邻设定的波动一个量级：强度 1.5 是 68.3、2.0 是 69.1，空改动（随机写入值）也有 69.1。
  4. **restoration 不预测 OOD。** 用 Table 20、22、24 里 27 个设定算 Spearman：和 ID 0.70，和 OOD 0.26；27 个里只有 8 个的 OOD 高于「只看得更细」。
  5. **显著性只覆盖采样噪声。** Table 5 的配对 t 检验只有 3 对随机种子，题目相同；每种方法的改进过程只跑了一次。验收检验的水平是 α = 0.10。
  6. **「超过自己的 Harness」有路由的因素**，没有「规则对所有题都加」这个对照；Proposition 2 的「完全一样」说的是把 $g_l$ 加到激活上，真正写进权重后只消掉 59.3% 的差距。

## 与相关工作及 Agent 主线的关系

| 论文 | 关系 |
|---|---|
| [RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/)、[Meta-Harness](../%5BArxiv%202603.28052%5D%20Meta-Harness%20%28Stanford%29%20%E2%AD%90/)、[GEPA](../%5BICLR%202026%20Oral%5D%20GEPA%20%28Berkeley-Stanford-MIT%29%20%E2%AD%90/) | 本文的基线，都只改 Harness 或提示，不动权重 |
| [RHI](../%5BArxiv%202607.15524%5D%20RHI%20%28Sakana%20AI-Berkeley%29%20%E2%AD%90/) | 本文引用的「只改 Harness」代表 |
| [MASS](../%5BArxiv%202610.12176%5D%20MASS%20%28Berkeley-Sakana%20AI%29%20%E2%AD%90/) | 同样把 Harness 的作用收进权重，但用 LoRA SFT；本文不反传 |
| [In-Place TTT](../../Memory/%5BICLR%202026%5D%20In-Place%20TTT%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) | 都改 MLP 权重；它在推理时更新，本文离线写好后固定 |
| [Latent Harness](https://arxiv.org/abs/2611.01415)、[Evolve to Learn](https://arxiv.org/abs/2611.32390) | 时间线里最接近的两篇（只看了 [TIMELINE.md](../TIMELINE.md) 的一句话，未读原文） |

## BibTeX

来自 arXiv 官方导出（2026-12-02 核对）：

```bibtex
@misc{zhang2026basersirecursiveselfimprovementbase,
      title={BaseRSI: Recursive Self-Improvement of a Base Vision-Language Model via Training-Free Harness Internalization},
      author={Mingda Zhang and Yuanhao Dong and Qiang Huang and Rui Qian and Yanjin Li and Zhenyu Liu and Xiao Huang and Zihao Yang and Jian Wang and Pinjia He and Xiaoying Tang},
      year={2026},
      eprint={2611.24578},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.24578},
}
```
