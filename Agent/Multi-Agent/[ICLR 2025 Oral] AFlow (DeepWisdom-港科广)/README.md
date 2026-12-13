# AFlow: Automating Agentic Workflow Generation

- **论文**: AFlow: Automating Agentic Workflow Generation
- **作者**: Jiayi Zhang, Jinyu Xiang, Zhaoyang Yu, Fengwei Teng, Xiong-Hui Chen, Jiaqi Chen, Mingchen Zhuge, Xin Cheng, Sirui Hong, Jinlin Wang, Bingnan Zheng, Bang Liu, Yuyu Luo, Chenglin Wu
- **机构**: DeepWisdom、HKUST(GZ)、Renmin University of China、Nanjing University、Fudan University、KAUST、Université de Montréal & Mila、HKUST
- **发表**: ICLR 2025 Oral（arXiv v1 提交于 2024-10-14，v4 更新于 2025-04-15）
- **arXiv / DOI**: [arXiv:2410.10762](https://arxiv.org/abs/2410.10762)
- **代码**: [FoundationAgents/AFlow](https://github.com/FoundationAgents/AFlow)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2410.10762`）

针对手工编排工作流扩展性差及前期代码搜索方法（如 ADAS）线性启发式效率低的问题，AFlow 将工作流优化形式化为代码表示计算图空间上的蒙特卡洛树搜索（MCTS）：每个树节点代表一套完整的 Python 可执行工作流（由带模型、提示词、温度与输出格式参数的节点及组合算子构成）。搜索按 `1:4` 划分验证与测试集，借助结合空白模板兜底的软混合概率选择、基于树状历史经验与执行反馈的 LLM 节点改写扩展（20 轮迭代）及经验反向传播，自动发现数据集级最优静态工作流。在 QA（HotpotQA、DROP）、代码（HumanEval、MBPP）与数学（GSM8K、MATH Level-5 子集）6 项基准上，以 `GPT-4o-mini` 执行获得 `80.3%` 平均分，较手工基线平均提升 `5.7%`、较 ADAS 提升 `19.5%`，并让 `DeepSeek-V2.5` 在 HumanEval 上以相当于 `GPT-4o` 约 `4.55%` 的推理美元成本反超其单步精度。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，确立了「MCTS + 代码化工作流 + 预置算子」离线自动生成范式的经典基线。

## 对我们的用处

- 作为 2025–2026 年几乎所有动态编排方法共同对齐的基础对照，其开源代码仓成熟、复现门槛低，可直接纳入多智能体编排实验的静态离线搜索基准线。
- 需注意其两大结构与评测局限：一是产出数据集级单一静态图，跨子域异构或长尾难题泛化弱；二是主文帕累托图仅算测试集推理美元花费而未计入 20 轮离线 MCTS 搜索的高昂 Token 账单。

## BibTeX

```bibtex
@inproceedings{zhang2025aflow,
  title={AFlow: Automating Agentic Workflow Generation},
  author={Zhang, Jiayi and Xiang, Jinyu and Yu, Zhaoyang and Teng, Fengwei and Chen, Xiong-Hui and Chen, Jiaqi and Zhuge, Mingchen and Cheng, Xin and Hong, Sirui and Wang, Jinlin and Zheng, Bingnan and Liu, Bang and Luo, Yuyu and Wu, Chenglin},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025},
  eprint={2410.10762},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
