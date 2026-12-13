# AOrchestra: Automating Sub-Agent Creation for Agentic Orchestration

- **论文**: AOrchestra: Automating Sub-Agent Creation for Agentic Orchestration
- **作者**: Jianhao Ruan, Zhihao Xu, Yiran Peng, Fashen Ren, Zhaoyang Yu, Xinbing Liang, Jinyu Xiang, Yongru Chen, Bang Liu, Chenglin Wu, Yuyu Luo, Jiayi Zhang
- **机构**: DeepWisdom、香港科技大学（广州）、中国人民大学、华东师范大学、Université de Montréal & Mila
- **发表**: ICML 2026 Poster（`icml.cc/virtual/2026/poster/65930`；arXiv 提交于 2026-02-03）
- **arXiv / DOI**: [arXiv:2602.03786](https://arxiv.org/abs/2602.03786)
- **代码**: [FoundationAgents/AOrchestra](https://github.com/FoundationAgents/AOrchestra)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2602.03786`）

针对现有「Sub-agent-as-Tools」范式大多依赖固定角色模板、缺乏对子代理动态构造的统一抽象而损害长程适应性的问题，AOrchestra 提出与框架无关的子代理四元组抽象 **$\langle \text{Instruction}, \text{Context}, \text{Tools}, \text{Model} \rangle$**：中心编排器在执行每一步按需将该四元组具体化——自动裁剪相关上下文、挑选最小工具子集与适配模型档位并即席派生专用子代理执行任务，同时借模型选型调控性能–成本帕累托权衡。在 GAIA、SWE-Bench（Verified）与 Terminal-Bench 三大挑战基准上，搭配 Gemini-3-Flash 的 AOrchestra 相比各基准最强基线取得 `16.28%` 的相对平均提升。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，代表以动态四元组按步即席派生异构子代理的主流中心化编排基线。

## 对我们的用处

- 是多智能体「动态上下文裁剪 + 工具/模型按需四元组派生」的核心对标基线（已开源 `FoundationAgents/AOrchestra` 且测于 `GAIA` / `Terminal-Bench` / `SWE-Bench`）。
- 留出的清晰切入点在于：其按步自由派生四元组缺乏针对「极简单代理免税留窗内联门控」、父子硬约束不变量保真投影契约，以及面向失败反馈的单调干净退回与升级状态机（且已被后续 `DeLM` 在 `Terminal-Bench 4.0` 与 `SWE-bench` 上击败）。

## BibTeX

```bibtex
@inproceedings{ruan2026aorchestra,
  title={AOrchestra: Automating Sub-Agent Creation for Agentic Orchestration},
  author={Ruan, Jianhao and Xu, Zhihao and Peng, Yiran and Ren, Fashen and Yu, Zhaoyang and Liang, Xinbing and Xiang, Jinyu and Chen, Yongru and Liu, Bang and Wu, Chenglin and Luo, Yuyu and Zhang, Jiayi},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year={2026},
  eprint={2602.03786},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
