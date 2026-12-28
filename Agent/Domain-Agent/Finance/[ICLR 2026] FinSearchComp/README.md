# FinSearchComp: Towards a Realistic, Expert-Level Evaluation of Financial Search and Reasoning

- **论文**: FinSearchComp: Towards a Realistic, Expert-Level Evaluation of Financial Search and Reasoning
- **作者**: Liang Hu, Jianpeng Jiao, Jiashuo Liu, Yanle Ren, Zhoufutu Wen, Ge Zhang 等 23 位作者（含 Wenhao Huang, Yuwen Tang）
- **机构**: ByteDance Seed / Columbia Business School 等
- **发表**: **ICLR 2026**（arXiv 2025-09-16，29 页）
- **arXiv / 链接**: [arXiv:2509.13160](https://arxiv.org/abs/2509.13160) · [项目主页](https://randomtutu.github.io/FinSearchComp/) · [GitHub (randomtutu/FinSearchComp)](https://github.com/randomtutu/FinSearchComp)

**FinSearchComp** 是面向端到端开放域金融搜索与推理的开源基准，联合 **70 名金融专家**标注质控，包含横跨**全球与大中华市场**的 **635 道问题**，按真实分析师工作流拆分为三类任务：**时效数据抓取（Time-Sensitive Data Fetching）、简单历史查询（Simple Historical Lookup）与复杂历史调查（Complex Historical Investigation）**。横评 21 个模型/产品显示：`Grok 4 (web)` 领跑全球子集、`DouBao (web)` 领跑大中华子集；配备网页搜索与金融插件会显著拉高分数，且模型与工具的区域来源对表现有明显影响。

**与主题的关系**: 全球+大中华双市场开放域金融深搜代表作（与 `ByteDance Seed` 评测谱系及 `FinFIRST`、`FrontierFinance` 互补）。

## 对我们的用处

- 明确区分了时效取数、历史核对与复杂多跳调查三类检索难点，并揭示「中文/全球生态工具链地域匹配」对金融搜索 Agent 成绩的显著影响。

## BibTeX

```bibtex
@inproceedings{hu2026finsearchcomp,
  title     = {FinSearchComp: Towards a Realistic, Expert-Level Evaluation of Financial Search and Reasoning},
  author    = {Hu, Liang and Jiao, Jianpeng and Liu, Jiashuo and Ren, Yanle and Wen, Zhoufutu and Zhang, Kaiyuan and Zhang, Xuanliang and Gao, Xiang and He, Tianci and Hu, Fei and Liao, Yali and Wang, Zaiyuan and Yang, Chenghao and Yang, Qianyu and Yin, Mingren and Zeng, Zhiyuan and Zhang, Ge and Zhang, Xinyi and Zhao, Xiying and Zhu, Zhenwei and Namkoong, Hongseok and Huang, Wenhao and Tang, Yuwen},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  note      = {arXiv:2509.13160}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
