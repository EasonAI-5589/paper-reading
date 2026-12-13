# Scaling-Agent-Systems: Capable language models can outgrow the benefits of collaboration

- **论文**: Capable language models can outgrow the benefits of collaboration（arXiv 预印本标题：*Towards a Science of Scaling Agent Systems*）
- **作者**: Yubin Kim, Ken Gu, Chanwoo Park, Chunjong Park, Samuel Schmidgall, A. Ali Heydari, Yao Yan, Zhihan Zhang, Yuchen Zhuang, Yun Liu, Mark Malhotra, Paul Pu Liang, Hae Won Park, Yuzhe Yang, Xuhai Xu, Yilun Du, Shwetak Patel, Tim Althoff, Daniel McDuff, Xin Liu
- **机构**: Google Research、Google DeepMind、MIT
- **发表**: *Nature Machine Intelligence* Vol. 8, Issue 7, pp. 1157–1172（2026-07-24 正式发表；arXiv v1 提交于 2025-12-09，v3 更新于 2026-04-08）
- **arXiv / DOI**: [doi:10.1038/s42256-026-01268-y](https://doi.org/10.1038/s42256-026-01268-y) · [arXiv:2512.08296](https://arxiv.org/abs/2512.08296)
- **代码**: [ybkim95/agent-scaling](https://github.com/ybkim95/agent-scaling)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2512.08296`）

围绕「多智能体协作何时带来真实收益、何时会因协调税与错误传播反而掉分」这一基础问题，本文在统一工具、提示词与推理 Token 预算（均值 `4,800` tokens/trial）下，跨越 OpenAI、Gemini、Claude 三大模型家族 9+3 款基座与 6 个真正需要多步环境交互的 Agent 基准（`BrowseComp-Plus`、`Finance-Agent`、`PlanCraft`、`Workbench`、`SWE-bench Verified` 20 题子集、`Terminal-Bench` 20 题子集），受控评测了单智能体（SAS）与 4 类经典多智能体拓扑（`Independent`、`Decentralized`、`Centralized`、`Hybrid`）共 260 组配置。研究首次系统量化了三条缩放规律：1）**能力饱和效应**——当单智能体基线超过约 `45%` 时，多智能体协调呈现显著递减甚至负收益（$p=0.004$）；2）**任务结构极化**——在可并行分解的金融推理上最高带来 `+80.8%` 相对增益，而在强串行规划任务 `PlanCraft` 上却跌去 `-39%` 至 `-70.0%`（10 步后世界状态重叠度仅 `34%`），且工具密集型任务受协调开销反噬显著；3）**错误放大与协调税**——无中心核验的 `Independent` 架构将错误放大 `17.2×`，`Centralized` 则收敛到 `4.4×`，同时多智能体协调税高达 `58%–515%`。其拟合的预测模型在**同域留出配置（held-out within-domain configurations）**上的架构选优准确率达 `87%`（未见领域的绝对预测能力仍有限；留出前沿模型 MAS-only `MAE=0.061`）。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，奠定交互式多智能体架构—任务适配性、能力饱和阈值与错误放大分析的定量基础。

## 对我们的用处

- 明确给出了多智能体编排必须避开的三大陷阱：单智能体已超过 ~45% 的简单/串行任务不应硬上多智能体、无中心校验的并行分叉会剧烈放大错误、工具密集交互必须压低同步消息税。
- 文中对 `BrowseComp-Plus` 13 组异构混搭的补充实验表明，朴素中心化异构模型混搭均值反而比强同构基线低 `12.6 pp`，直接说明「如何设计具备能力感知与失败升级门控的异构派发机制」是值得深挖的关键切入口。
- 其严格对齐计算预算、公开全套执行轨迹与 `Success / 1K tokens` 效率指标的做法，为多智能体系统评测提供了高质量参照。

## BibTeX

```bibtex
@article{kim2026capable,
  title={Capable language models can outgrow the benefits of collaboration},
  author={Kim, Yubin and Gu, Ken and Park, Chanwoo and Park, Chunjong and Schmidgall, Samuel and Heydari, A. Ali and Yan, Yao and Zhang, Zhihan and Zhuang, Yuchen and Liu, Yun and Malhotra, Mark and Liang, Paul Pu and Park, Hae Won and Yang, Yuzhe and Xu, Xuhai and Du, Yilun and Patel, Shwetak and Althoff, Tim and McDuff, Daniel and Liu, Xin},
  journal={Nature Machine Intelligence},
  volume={8},
  number={7},
  pages={1157--1172},
  year={2026},
  doi={10.1038/s42256-026-01268-y},
  eprint={2512.08296},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
