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

> 当前深度：基础收录 + 通读（Ordinary reading，2026-12-02 对照 v2 PDF 全文、附录和全部正文图表读过一遍）。还没做逐节批读。
> 图和表都截自官方 v2 PDF，不是 MinerU 解析。v1 和 v2 逐行比过：只有 Table 1 里 Self-consistency 和 LBS-27B 两行的标准差改了，均值和正文没变。

## 一句话总结

模型先给自己加外挂规则（Harness），通过留出验证的规则再用前向计算直接写进模型权重，部署时不带任何外挂：Qwen3.8-27B 在 5 个同分布（ID）和 5 个留出（OOD）视觉推理基准上的均值从 60.4 / 64.5 涨到 **72.1 / 70.7**（+11.7 / +6.1，Table 1，p.6）。但其中约三分之二来自「把图看得更细」这一处改动，真正写进神经元的「逐个数」流程贡献较小。

## 方案是什么，贡献是什么

**方案是「外层进化 Harness + 内层把 Harness 写进权重」，全程不做反向传播。** 教师是「原模型 + 外挂规则」，学生是「原模型不带规则」，两者是同一个模型；学的不是教师的输出，而是规则在每一层造成的激活差。

1. **Recursive Harness Internalization（Sec 4.1）**：原模型从自己的错题里提候选规则；验收要求去掉任意一个基准后增益仍显著（Eq. 3）；通过的规则移进权重，再找下一条。
2. **ReGap（Sec 4.2）**：对每一层，用教师的状态跑两次（有规则、没规则），两次输出之差 $g_l$ 就是这条规则在这一层单独加的东西（Eq. 6）。把所有层的 $g_l$ 加回学生的激活，学生输出和教师完全一致（Proposition 2）。
3. **ReKey（Sec 4.3）**：先量该写哪（MLP 神经元还是 patch embedding），再用岭回归把 $g_l$ 压成每层 65 个神经元（rank 64 加 1 个均值），最后在留出回答上线搜索写入强度（选中 1.8）。

## 对我们的用处

- **Harness / Skill 自进化的验收门**：一条规则要在「去掉任意一个基准」后仍显著，且不能让任何一个基准显著变差，再做 Holm 校正；验收题和写规则的题不重图（Eq. 3，Appendix B）。可以直接用在技能和 Harness 改动的留存判断上。
- **归因对照的写法**：每个部件单独、合起来、「规则留在请求里」和「同容量的空改动」四种都报（Table 2）。空改动这一组能回答「是不是随便改点什么都会涨」。
- **内化这一步暂不适用**：它要改权重，用闭源 API 模型的 Agent 做不了；也没有在 Agent 任务上验证过，只测了单轮视觉问答。

## 动机（Figure 1、Figure 2）

![Figure 1](images/fig1-teaser.png)

Figure 1（原文 p.1）：①错题 → ②外层提候选并验收 → ③规则进 Harness → ④内层把规则写回权重。关键信息：Harness 的好处每次请求都要重新付费（右下「Paid Again On Every Request」），这篇要把它变成模型自带的能力。

![Figure 2](images/fig2-three-lines.png)

Figure 2（原文 p.2）：三条已有路线各对应一个缺点。(a) Harness 进化：权重冻结，增益留在外面；(b) 模型和 Harness 共同进化：只监督输出，要反传；(c) 权重编辑：改哪、改多强靠预设。(d) BaseRSI 把三者接成一个循环。

## 方法（Figure 3）

![Figure 3 编号红框标注](images/annotated/fig3-framework-boxes.png)

原图：[fig3-framework.png](images/fig3-framework.png)（原文 p.4）。

- **[1] ReGap（Sec 4.2，Eq. 6–7）**：左边两行是「带规则的提示状态」和「不带规则的提示状态」，右边的回答状态相同，过同一层后相减得到 $g_l$。高维信号再压成 $r+1$ 个神经元的低维更新。
- **[2] ReKey（Sec 4.3，Eq. 8–11）**：四步 Site → Reading → Writing → Strength。Site 量的是「把线性注意力层的输出换成教师的，能消掉多少差距」：高的（Count Each）写进 MLP 神经元，低的（Finer View）改 patch embedding 的卷积核 $K' = B^\top K$。
- **[3] 验收（Eq. 3）**：`Always 5` 这种投机规则在部分基准上掉分，被拒；`Count Each` 各基准都涨，留下。
- **[4] 内层多轮（Eq. 5）**：学生自己作答 → 教师给这份回答打标签 → 用所有轮次的数据重新拟合。前两轮用教师和原模型的回答，第三轮起用学生自己的回答（Appendix C）。

两条最终写入的规则（Sec 5，Appendix B、D）：

| 规则 | 哪一代通过 | 写到哪 | 实际改了什么 |
|---|---|---|---|
| 看得更细（view edit） | 第 1 代 | patch embedding | patch 从 16 改成 8，**并改了随权重保存的预处理配置**：每张图 524,288–1,048,576 像素，即 2,048–4,096 个图像 token（Table 4，p.17） |
| 逐个数（procedure edit） | 第 2 代 | 全部 64 层的 MLP | 每层 65 个最不活跃的神经元，共 4,160 个，占权重 0.23%，其余权重逐位不变（p.20） |

## 主要结果（Table 1，p.6）

![Table 1](images/table1-main-results.png)

- 除两个闭源参考模型外，所有方法都用 Qwen3.8-27B，推理强度、token 预算和判分器相同；每个基准 128 题，3 次采样取均值。
- 最好的基线：ID 是 RRSI 65.1，OOD 是 Self-Refine 和 Two-stage zoom-in 68.4。SFT 60.9 / 65.1、GRPO 61.2 / 63.9，基本没涨。
- 「十个基准全部最高」成立，但差距很不均匀：对同底座最好的基线，BabyVision +11.7、VLMs Are Biased +7.5，而 SpatialViz 只有 +0.2（SkillOpt 65.9±3.9）、HallusionBench +0.8、BLINK +1.1。BLINK 上和 GPT-6 Luna 同为 76.6。

换底座（Table 18，p.22）：三个模型各自重跑一遍循环，30 个分数全涨；9B 的增益最小（+6.0 / +2.4）。

![Table 18](images/table18-other-models.png)

## 拆开看增益从哪来（Table 2、Figure 4，p.7）

![Table 2](images/table2-ablations.png)

| 设定 | ID | OOD | 说明 |
|---|---|---|---|
| 原模型 | 60.4 | 64.5 | |
| 只看得更细 | 68.0 | 68.8 | 占总增益的 65% / 70%（按表计算） |
| 只逐个数 | 62.8 | 65.3 | Table 19，p.23 |
| 两条规则留在请求里 | 69.6 | 68.4 | 不改权重 |
| 输出蒸馏 | 68.9 | 67.9 | 同一个教师，只监督输出；只训那 4,160 个神经元时 69.8 / 69.1（p.18） |
| 看得更细写进 MLP | 62.6 | 65.2 | 位置写错，增益几乎全丢 |
| 空改动：随机读出 / 随机写入值 | 68.1 / 67.9 | 68.1 / 69.1 | 叠加在「看得更细」上 |
| **BaseRSI** | **72.1** | **70.7** | |

![Figure 4 编号红框标注](images/annotated/fig4-results-process-boxes.png)

原图：[fig4-results-process.png](images/fig4-results-process.png)（原文 p.7）。

- **[1] 两处改动能叠加**：蓝是看得更细，粉是逐个数，竖线是合起来。合起来比两者相加多 1.7 / 1.1 分，但 VisuLogic 反而少 3.4。
- **[2] 轮次**：第 1 轮就拿到大部分，第 3 轮起 ID 基本平。OOD 在第 1–7 轮是 68.9、69.1、**70.7**、69.7、69.1、70.4、69.7（由 Table 21 换算），部署用的第 3 轮正好是最高点。
- **[3] 预设 vs 实测**：位置、层、神经元、强度任一项改成预设，in-scope 准确率都掉到「只看得更细」的线（85.6）或更低。也就是说，写入强度用 1.0 时，逐个数这条规则在验证题上等于没加。
- **[4] 推理成本**：「−34% tokens」比的是「规则留在请求里」。和原模型比，每题 token 从约 3.6k 升到约 5.5k（读图，对数轴），约 1.5 倍。

其余面板：(a) 写进权重比留在请求里 10 项全高（+0.3 到 +4.4）；(d) 第 1 轮的编辑在它拟合过的回答上消掉 0.652 的差距，在自己生成的回答上只有 0.504，所以要多轮；(g) 按步骤作答的比例 0.66，教师 0.70，原模型 0.55。

## 机制与细粒度消融（Figure 5，p.8；Figure 6，p.21）

![Figure 5 编号红框标注](images/annotated/fig5-ablation-cost-mechanism-boxes.png)

原图：[fig5-ablation-cost-mechanism.png](images/fig5-ablation-cost-mechanism.png)（原文 p.8）。

- **[1] 内部指标和最终分数脱节**：`mean gap only` 的 restoration 只有 0.075，OOD 69.1；`regression-matrix directions` 有 0.576，OOD 反而 68.0。
- **[2] 监督每一层 vs 只监督输出**：相对「只看得更细」，ReGap ID +4.1、OOD +1.9，蒸馏 +0.9、−0.9；10 个基准里 9 个 ReGap 更高，例外是 BabyVision。
- **[3] 强度**：留出差距在 1.8 处最低（0.0271），in-scope 准确率在 1.8 处最高（89.9），到 2.6 才再次追平。

其余面板：(b) 改进成本 45.5 GPU 小时，最少；(d) 沿 gap 走一整步，差距从 0.0977 降到 0.0003，取反、打乱、换层都不行；(e) 差距主要由后半段的全注意力层消掉。

![Figure 6](images/fig6-rank-steps.png)

Figure 6（原文 p.21）：(a) rank 到 64 后 restoration 不再涨（0.593，96 和 128 时 0.576、0.566）；(b) 误差达到低秩理论下界；(c) 写入强度 1.8 时，32% 的 in-scope 回答在思考里引用「指令说要相信直接观察」，而请求里没有这句话，范围外只有 0.5%。

## 成本与案例（Figure 7，p.22；Figure 8–9，p.27–28）

![Figure 7](images/fig7-cost-vs-accuracy.png)

Figure 7（原文 p.22）：改进成本对准确率。BaseRSI 45.5 GPU 小时、0 API token；次低的 Meta-Harness 51.4 小时、34.0M 输入 token；SFT 230.9 小时。

![Figure 8](images/fig8-case-rings.png)

Figure 8（原文 p.27）：数车标上的圆环（图里被改成 5 个）。原模型 0/10，只看得更细 0/5，两处都加 6/7。这题靠的是逐个数；8 个案例里有 6 个靠的是看得更细（Appendix G，p.25）。

![Figure 9](images/fig9-case-rings-inside.png)

Figure 9（原文 p.28）：同一题每档强度各跑 16 次，答对从 0/16（关）到 16/16（1.8），再到 13/16（2.0）。下图是每层门控沿回答的取值：读题时接近 0，思考和作答时打开。

## 作者写明的局限

原文无。正文和附录没有局限或未来工作一节，结论只有两行。

## 读的时候要留意的地方（阅读分析，不是原文说法）

- **大头是分辨率，而且基线没说给没给同样的分辨率。** 「看得更细」同时改了 patch 大小和预处理像素下限，小图的图像 token 涨幅远不止 4 倍（Figure 13 那张图从 72 涨到 2,115）。只把图放大放进请求、权重不动，ID 就有约 67.5（读 Figure 4h），已高于所有基线；OOD 67.2（p.18）。原文只说推理强度、token 预算、判分器相同，没提图像分辨率。
- **「不带 Harness」不等于不多花钱。** 规则文本不再占 token，但更多的图像 token 每次请求都要付。
- **「递归」打折扣。** 提案、路由、教师始终是原权重 $\theta_0$（Appendix B，Algorithm 1），改进后的模型不参与提下一条规则；8 代 269 个候选，写进权重的只有第 1、2 代各一条。
- **写进神经元的那部分增益偏小，且集中。** in-scope 的 +19.0 里，+14.7 来自看得更细；测试 ID 的 +4.1 按五个基准摊，约六成来自 VLMs Are Biased（78.4 → 91.1）。OOD 的 +1.9 和同类设定的波动一个量级：第 1–7 轮在 68.9–70.7 之间，强度 1.5 是 68.3、2.0 是 69.1，空改动（随机写入值）也有 69.1。
- **restoration 不预测 OOD。** 用 Table 20、22、24 里有 restoration 的 27 个设定算 Spearman：和 ID 0.70，和 OOD 0.26；27 个里只有 8 个的 OOD 高于「只看得更细」。
- **显著性只覆盖采样噪声。** Table 5 的配对 t 检验只有 3 对，都是同 640 题换随机种子；每种方法的改进过程只跑了一次，重跑一遍循环会差多少没报。验收检验的水平是 α = 0.10。
- **「超过自己的 Harness」有路由的因素。** 作者解释超出部分来自路由漏掉的题（p.6）；没有「规则对所有题都加」这个对照。
- **Proposition 2 的「完全一致」说的是把 gap 加到激活上。** 真正写进权重后只消掉 59.3% 的差距。
- **步骤遵循由原模型自己判**，和人工标注在 20 条里一致 18 条（p.18–19）。

## 与 Agent 主线的关系

- **定位**：`Agent/Skill-Evolution/` 里「Harness 和权重一起改」这一支。它拿 [RRSI](../%5BArxiv%202609.24972%5D%20RRSI/)、[Meta-Harness](../%5BArxiv%202603.28052%5D%20Meta-Harness/)、[GEPA](../%5BICLR%202026%5D%20GEPA/) 当基线，引用 [RHI](../%5BArxiv%202607.15524%5D%20RHI/) 作为只改 Harness 的代表。和 [MASS](../%5BArxiv%202610.12176%5D%20MASS/) 的差别是 MASS 用 LoRA SFT 内化，这篇不反传。
- **跨子方向**：写法上也属于 [Parametric-Memory](../../Parametric-Memory/)，和 [In-Place TTT](../../Parametric-Memory/%5BICLR%202026%5D%20In-Place%20TTT/) 都把 MLP 当键值记忆来改；后者在推理时更新，这篇离线写好后固定。
- **时间线里最接近的**（只看了 [TIMELINE.md](../TIMELINE.md) 的一句话，未读原文）：[Latent Harness](https://arxiv.org/abs/2611.01415) 把 Harness 行为蒸馏成激活偏移，[Evolve to Learn](https://arxiv.org/abs/2611.32390) 用自蒸馏把经验写回权重。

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
