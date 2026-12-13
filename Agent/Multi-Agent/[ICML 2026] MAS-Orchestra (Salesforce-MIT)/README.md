# MAS-Orchestra: Understanding and Improving Multi-Agent Reasoning Through Holistic Orchestration and Controlled Benchmarks

- **论文**: MAS-Orchestra: Understanding and Improving Multi-Agent Reasoning Through Holistic Orchestration and Controlled Benchmarks
- **作者**: Zixuan Ke, Yifei Ming, Austin Xu, Ryan Chin, Xuan-Phi Nguyen, Prathyusha Jwalapuram, Jiayu Wang, Semih Yavuz, Caiming Xiong, Shafiq Joty
- **机构**: Salesforce Research、MIT、University of Wisconsin-Madison
- **发表**: ICML 2026（Poster；arXiv v1 提交于 2026-01-21，v5 更新于 2026-05-21）
- **arXiv / DOI**: [arXiv:2601.14652](https://arxiv.org/abs/2601.14652)
- **代码 / 数据**: [SalesforceAIResearch/MAS-Orchestra](https://github.com/SalesforceAIResearch/MAS-Orchestra) · [MASBench (Hugging Face)](https://huggingface.co/datasets/Salesforce/MASBench)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2601.14652`）

针对自动多智能体系统（MAS）长期存在「代码级序列编排全局推理受限」以及「何时真正胜过单智能体（SAS）缺乏受控诊断」两大痛点，MAS-Orchestra 将编排建模为训练期单步全局函数调用强化学习问题：把 CoT、SC、Debate、Reflexion 与多轮搜索等目标导向子代理封装为黑盒函数，使编排器（基于 `Qwen-7B` 初始化并在 `8×H200` 上用 GRPO 训练）仅通过 `create_agent` 与 `create_flow` 在单步内一次性生成完整 MAS 拓扑，并引入用户可配置的 **Degree of MAS（DoM ∈ {Low, High}）** 约束结构自由度。同时提出由 `iGSM` 依赖图与 `RULER` NIAH 对抗注错构建的五轴受控基准 **MASBENCH**（`Depth`、`Horizon`、`Breadth`、`Parallel`、`Robustness`），实证揭示 MAS 仅在子代理「能力边缘（edge of competence）」、可并行分解或对抗信息污染场景显著跑赢 SAS，且指令微调模型作编排器初始化优于存在「亲自解题偏置」的推理模型 RLM。在子代理统一固定为 `GPT-120b (low)` 的公开评测中，`Avg@8` 分别达到 AIME24 `66.25%`、AIME25 `61.25%`、HotpotQA `49.00%`、BrowseComp+ `11.00%` 与 OOD GPQA `65.21%`。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，代表「训练期单步开环全局编排 + 受控能力边界诊断」范式。

## 对我们的用处

- 清晰界定了单步开环编排（执行期不观测中间结果）的能力边界：对可并行检索与抗投毒交叉核验收益明显，而在严格串行推理上由编排器直接委派给单一强代理更具性价比。
- 揭示了「指令微调模型 vs 推理模型」担任编排器初始化时的行为差异（后者容易自己先解题而非有效分工），对多智能体任务派发（Dispatch）选型很有参考价值。
- 其五轴受控诊断思路与公开基准实测口径提醒我们在多智能体动态编排、多轮反馈纠错与上下文投影研究中，必须显式区分人工预设模式与自适应在线路由的真实贡献。

## BibTeX

```bibtex
@inproceedings{ke2026masorchestra,
  title={MAS-Orchestra: Understanding and Improving Multi-Agent Reasoning Through Holistic Orchestration and Controlled Benchmarks},
  author={Ke, Zixuan and Ming, Yifei and Xu, Austin and Chin, Ryan and Nguyen, Xuan-Phi and Jwalapuram, Prathyusha and Wang, Jiayu and Yavuz, Semih and Xiong, Caiming and Joty, Shafiq},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year={2026},
  eprint={2601.14652},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
