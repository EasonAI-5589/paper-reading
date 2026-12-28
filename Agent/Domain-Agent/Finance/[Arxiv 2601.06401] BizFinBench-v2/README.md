# BizFinBench.v2: Towards Reliable LLMs in Finance via Real-User Data and Offline/Online Bilingual Evaluation

- **论文**: BizFinBench.v2: Towards Reliable LLMs in Finance via Real-User Data and Offline/Online Bilingual Evaluation
- **作者**: Xin Guo, Rongjunchen Zhang, Guilong Lu, Xuntao Guo, Shuai Jia, Zhi Yang, Liwen Zhang
- **机构**: 同花顺 HiThink Research / 上海财经大学
- **发表**: arXiv 预印本（2026-01-10；前代 v1 为 `arXiv:2505.19457`）
- **arXiv / 链接**: [arXiv:2601.06401](https://arxiv.org/abs/2601.06401) · [GitHub (HiThink-Research/BizFinBench.v2)](https://github.com/HiThink-Research/BizFinBench.v2)

针对模拟/通用数据与真实金融业务落差巨大的问题，**BizFinBench.v2** 基于**中美股票市场真实用户问答数据**构建了首个离线+在线双轨双语金融评测基准，包含 **28,860 道问题**，横跨 **8 个离线任务与 2 个在线任务**。实测 **`GPT-5`** 准确率仅 **61.5%**，远未达到实际业务部署门槛（**84.8%**）；在参评闭源商业模型中，`DeepSeek-R1` 展现出更优的投资效能表现。

**与主题的关系**: 大规模中美股真实用户问答与线上线下双轨评估基线（前代 v1 `arXiv:2505.19457`），补充了高样本真实 C 端/投顾流量视角。

## 对我们的用处

- 明确给出了「实验室分 vs 业务可用门槛（84.8%）」的量化落差，并展示了离线回归与在线实时评估结合的双轨评测设计。

## BibTeX

```bibtex
@article{guo2026bizfinbenchv2,
  title   = {BizFinBench.v2: Towards Reliable LLMs in Finance via Real-User Data and Offline/Online Bilingual Evaluation},
  author  = {Guo, Xin and Zhang, Rongjunchen and Lu, Guilong and Guo, Xuntao and Jia, Shuai and Yang, Zhi and Zhang, Liwen},
  journal = {arXiv preprint arXiv:2601.06401},
  year    = {2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
