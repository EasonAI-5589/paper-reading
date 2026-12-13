# G-Designer: Architecting Multi-agent Communication Topologies via Graph Neural Networks

- **论文**: G-Designer: Architecting Multi-agent Communication Topologies via Graph Neural Networks
- **作者**: Guibin Zhang, Yanwei Yue, Xiangguo Sun, Guancheng Wan, Miao Yu, Junfeng Fang, Kun Wang, Tianlong Chen, Dawei Cheng
- **机构**: 同济大学、香港中文大学、National University of Singapore、Emory University、中国科学技术大学、UNC-Chapel Hill
- **发表**: ICML 2025 Spotlight（arXiv v1 提交于 2024-10-15，v2 更新于 2025-02-06）
- **arXiv / DOI**: [arXiv:2410.11782](https://arxiv.org/abs/2410.11782)
- **代码**: [yanweiyue/GDesigner](https://github.com/yanweiyue/GDesigner)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2410.11782`）

针对多智能体通信拓扑设计面临的「强通信带来高 Token 开销、弱连接或固定拓扑难以适配任务难度」两难问题，G-Designer 将多智能体系统建模为包含智能体节点与任务特定虚拟节点的多智能体图网络，并采用变分图自编码器（VGAE）根据当前任务编码自适应解码稀疏通信拓扑。在 6 项基准实验上，G-Designer 在 MMLU 达到 `84.50%`、在 HumanEval 达到 `89.90%` pass@1，同时在 HumanEval 上最高可压缩高达 `95.33%` 的通信 Token 开销，并在针对智能体的对抗攻击下仅下降 `0.3%` 准确率。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，是面向通信拓扑按需生成与稀疏化降本的 GNN 路由前作（后续演进为 `MaAS` 等工作）。

## 对我们的用处

- 为「按任务复杂度自适应生成稀疏拓扑以削减通信开销」提供了经典图生成对比思路，适合作为多智能体拓扑生成与剪枝谱系的演化起点。
- 需要结合 `Rethink-MAS` 的实证警示：仅靠图生成或边稀疏化仍需核验全节点真实 Prompt/Completion Token 与模型异构路由带来的实际收益。

## BibTeX

```bibtex
@inproceedings{zhang2025gdesigner,
  title={G-Designer: Architecting Multi-agent Communication Topologies via Graph Neural Networks},
  author={Zhang, Guibin and Yue, Yanwei and Sun, Xiangguo and Wan, Guancheng and Yu, Miao and Fang, Junfeng and Wang, Kun and Chen, Tianlong and Cheng, Dawei},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  year={2025},
  eprint={2410.11782},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
