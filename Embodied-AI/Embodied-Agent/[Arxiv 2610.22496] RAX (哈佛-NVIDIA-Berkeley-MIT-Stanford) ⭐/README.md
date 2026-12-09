# RAX: Scaling Online Exploration for Robot Agents

- **论文**: Scaling Online Exploration for Robot Agents
- **作者**: Runhan Huang、Xiangcheng Zhang、Haoyu Chen、Yitong Li 等
- **机构**: Harvard / NVIDIA / UC Berkeley / MIT / Stanford
- **发表**: arXiv 预印本（2026-10-15）
- **arXiv / DOI**: [arXiv:2610.22496](https://arxiv.org/abs/2610.22496)
- **代码 / 项目页**: [https://robot-agent-exploration.com](https://robot-agent-exploration.com)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.22496`，见 [zotero/README.md](../../../zotero/README.md)）

哈佛、NVIDIA、UC Berkeley、MIT、Stanford 联合的开源机器人 Agent 框架 **RAX（Robot Agent eXploration）**，核心是**扩大在线探索规模**：通用编码 Agent 生成机器人控制代码，不依赖动作示教数据、手工动作原语或价值函数；通过在线探索找到能完成目标的决策序列，再编译成覆盖感知-规划-控制全回路的模块化程序。在单臂、双臂、灵巧手、移动和人形本体的高精度与长程任务上做了系统的多本体研究：未见环境上的泛化随探索规模稳定提升；仿真中平均超过最强基线 `+37.4%`；真机上不用人类演示就自主学会依赖记忆、铰接、高精度、可变形和长程移动操作等任务，并持续改进。

**与主题的关系**: 「探索规模 → 泛化」的具身 scaling 证据，与 [ENPIRE](../%5BArxiv%202606.19980%5D%20ENPIRE%20%28NVIDIA-CMU-Berkeley%29%20%E2%AD%90/) 同属编码 Agent 自主改进路线。

## 对我们的用处

- **探索规模与泛化的 scaling 曲线**：论证「环境交互预算」价值时的强证据，可用于 RSI / Agent 方向的动机部分。

## BibTeX

```bibtex
@article{huang2026rax,
  title={Scaling Online Exploration for Robot Agents},
  author={Huang, Runhan and Zhang, Xiangcheng and Chen, Haoyu and others},
  journal={arXiv preprint arXiv:2610.22496},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
