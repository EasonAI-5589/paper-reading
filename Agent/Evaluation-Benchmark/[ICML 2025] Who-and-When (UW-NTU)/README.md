# Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems

- **论文**: Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems
- **作者**: Shaokun Zhang\*†, Ming Yin\*, Jieyu Zhang, Jiale Liu, Zhiguang Han, Jingyang Zhang, Beibin Li, Chi Wang, Huazheng Wang, Yiran Chen, Qingyun Wu（PSU, Duke, UW, NTU, Meta, Google DeepMind, OSU, AG2AI）
- **发表**: ICML 2025 Spotlight Poster（PMLR 267，[OpenReview GazlTYxZss](https://openreview.net/forum?id=GazlTYxZss)）
- **arXiv / DOI**: [arXiv:2505.00212](https://arxiv.org/abs/2505.00212)（v3 camera-ready 2025-06-02）
- **代码 / 数据**: [mingyin1/Agents_Failure_Attribution](https://github.com/mingyin1/Agents_Failure_Attribution)
- **Zotero**: 待补录（见 [zotero/README.md](../../../zotero/README.md)，Zotero 启动后 `zot.py add-arxiv 2505.00212`）

本文首次系统提出并形式化「**LLM 多智能体自动化失败归因（Automated Failure Attribution）**」研究问题：针对失败轨迹 $\tau = (s_0, a_0, \dots, s_T)$（$Z(\tau)=1$），定义**决定性错误（Decisive Error）**为使得将智能体 $i$ 在第 $t$ 步的动作替换为正确动作 $\tilde{a}_t$（并顺延修正后续步骤）即可把轨迹结果反转为成功 $Z(\tau^{(i,t)})=0$ 的**最早时间步对 $(i^*, t^*) = \arg\min_{(i,t)\in C(\tau)} t$**。为此作者构建 **Who&When** 基准，涵盖来自 **127 个多智能体系统**在 `GAIA` 与 `AssistantBench` 验证集上的 **184 条失败日志任务**：① **Algorithm-Generated**（126 条：98 GAIA + 28 AssistantBench，由 AG2 的 `CaptainAgent` + `GPT-4o` 自动组队，1–4 个 Agent、5–10 步）；② **Hand-Crafted**（58 条：30 GAIA + 28 AssistantBench，来自通用五智能体系统 `Magentic-One`，1–5 个 Agent、长 5–130 步）；由 3 位专家经三轮共识与交叉复核标注（合计 **84.3 人工小时**，第二轮不确定率 15%–30%、投票前分歧率最高达 50%）。在 **All-at-Once / Step-by-Step / Binary Search** 三种归因协议及有无真值（`w/ G` vs `w/o G`）下评测表明（摘要总体最佳约 **53.5%** Agent 级与 **14.2%** Step 级；Table 1 `GPT-4o`）：① 视野与精度存在明显权衡——`All-at-Once` 凭借全局视野取得最高 Agent 级准确率（Alg/Hand `w/ G`: `54.33% / 55.17%`，`w/o G`: `51.12% / 53.44%`，均高于 Random `29.10% / 12.00%`），但因长上下文「大海捞针」效应，其 Step 级精确率暴跌至 `12.50% / 5.26%`（`w/o G` `13.53% / 3.51%`），在 4 项中的 3 项甚至**低于 Random 基线**（`19.06% / 4.16%`）；② `Step-by-Step` 逐句增量判断在 3/4 情形取得最高 Step 级准确率（Alg `w/ G` `25.51%`，Hand `w/o G` `8.77%`），但因信息不全损害 Agent 级判别；`Binary Search` 居于两者之间；③ 上下文一拉长（Hand-Crafted Level 5: `93–130` 步），三类方法 Step 级准确率均趋近 **0%**；放宽容差至 `±5` 步时 `All-at-Once` 反超至 **43.10%**（Table 2）；④ 先 `All-at-Once` 锁定 Agent 再 `Step-by-Step` 精搜的混合方案（Table 3）可在 Hand-Crafted 上保持 `57.02%` Agent 率并将 Step 率提至 **12.28%**，但 token 消耗高达 `149,177`（为 All-at-Once `17,106` 的 8.7 倍）；⑤ 强推理模型亦未达可用水平（Table 4）：`OpenAI o1` 在 Step-by-Step 上达 `13.79%` Step（`36.21%` Agent），`DeepSeek R1` 在 4 项指标中有 3 项逊于 `GPT-4o`；不过三类基线在全集统计聚合层面仍能准确识别出最易出错的首要智能体（`WebSurfer`）。

**与主题的关系**: 奠定了「最早决定性错误 $(i^*, t^*)$」形式化定义与 `Who&When` 评测标准，直接催生了后续 [AgenTracer](../%5BICLR%202026%5D%20AgenTracer%20%28NUS-%E6%B8%AF%E4%B8%AD%E6%96%87-NTU%29/)、[Aegis](../%5BICLR%202026%5D%20Aegis%20%28%E5%8C%97%E5%A4%A7-%E6%B8%85%E5%8D%8E-NUS%29/)、[ReplayRCA](../%5BArxiv%202610.41025%5D%20ReplayRCA/) 与原团队多模态扩展 [Who&When Pro](../%5BNeurIPS%202026%5D%20Who-and-When-Pro/)。

## 对我们的用处

- **定义与基准参照**：其 Sec 2「反事实替换使结果翻转的最早步骤」是当前失败归因的公共语言，实验报告中必须拆清 `Agent-Level`、`Step-Level`（及带容差窗口）与 `w/ G vs w/o G` 两条线。
- **单步局部判别 vs 全局上下文权衡的早期警示**：也需对照其续作 [Who&When Pro](../%5BNeurIPS%202026%5D%20Who-and-When-Pro/) 的最新发现——随着现代原生超长上下文前沿模型普及，`All-at-Once` 与 `Step-by-Step` 的优劣已随早期锁定效应发生反转。

## BibTeX

```bibtex
@inproceedings{zhang2025which,
  title={Which Agent Causes Task Failures and When? On Automated Failure Attribution of {LLM} Multi-Agent Systems},
  author={Zhang, Shaokun and Yin, Ming and Zhang, Jieyu and Liu, Jiale and Han, Zhiguang and Zhang, Jingyang and Li, Beibin and Wang, Chi and Wang, Huazheng and Chen, Yiran and Wu, Qingyun},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  series={Proceedings of Machine Learning Research},
  volume={267},
  year={2025},
  url={https://openreview.net/forum?id=GazlTYxZss}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
