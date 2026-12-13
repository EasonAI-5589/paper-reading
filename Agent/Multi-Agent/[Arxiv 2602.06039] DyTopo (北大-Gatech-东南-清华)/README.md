# DyTopo: Dynamic Topology Routing for Multi-Agent Reasoning via Semantic Matching

- **论文**: DyTopo: Dynamic Topology Routing for Multi-Agent Reasoning via Semantic Matching
- **作者**: Yuxing Lu, Yucheng Hu, Xukai Zhao, Jiuxin Cao
- **机构**: Peking University、Georgia Institute of Technology、Southeast University、Tsinghua University
- **发表**: arXiv 预印本（2026-02-05 提交，截至目前未见顶会正式录用记录）
- **arXiv / DOI**: [arXiv:2602.06039](https://arxiv.org/abs/2602.06039)
- **代码**: 作者官方代码暂未公开（GitHub 存在社区第三方复现，如 `softwarewrighter/dytopo-rs`）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2602.06039`）

针对传统多智能体框架依赖贯穿全轨迹的固定通信图或全连接广播、难以匹配多轮推理中阶段演化需求的问题，DyTopo 提出一种无需训练的推理期 Manager 引导逐轮语义路由框架：每轮先由 Manager 设定当前子目标并决定是否早停（上限 10 轮），各角色 Agent 在单次前向推理中同步产出公共消息、私有消息以及自然语言格式的 **Query（信息需求）** 与 **Key（可提供能力）** 短描述；经同步屏障后，利用 `all-MiniLM-L6-v2` 嵌入计算余弦相似度、按阈值与最大入度上限（`K_in=3`）动态构建稀疏有向图，沿激活入边按拓扑序聚合私有消息更新各自本地记忆缓冲。在 4 个基准（HumanEval、APPS-Competition、MATH-500、Omni-MATH）× 4 种同构骨干（`MiMo-V2-Flash`、`GPT-oss-120B`、`Llama3-8B`、`Qwen3-8B`）共 16 项设置中全部胜出，相对最强非 DyTopo 基线平均提升 `6.09 pp`（摘要报 `+6.2`），并在 HumanEval 上将多轮交互从固定 5 轮（`AgentScope` `19,520` tokens / `39.8s`）收敛至平均 `2.6` 轮（`9,453` tokens / `22.3s`）。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，代表「推理期零训练、基于 Query-Key 语义匹配的逐轮稀疏通信图重连与可解释轨迹」路线。

## 对我们的用处

- 「单次前向推理同步吐出语义 Need/Offer 描述符 → 按轮次动态过滤私有消息入边」提供了低侵入、可解释的阶段通信过滤范式，有效避免早期探索期与后期核验期之间的信息广播噪声。
- 暴露了两个关键技术缺口：一是每个 Agent 本地记忆 $\mathcal{H}_i^{(t+1)}$ 仍采用只增不减的直接拼接（长程易胀窗），二是代码任务中 Tester 角色仅口头描述测试逻辑而未接入真实沙盒执行验证，均是动态拓扑向真交互环境演进必须补齐的环节。

## BibTeX

```bibtex
@article{lu2026dytopo,
  title={DyTopo: Dynamic Topology Routing for Multi-Agent Reasoning via Semantic Matching},
  author={Lu, Yuxing and Hu, Yucheng and Zhao, Xukai and Cao, Jiuxin},
  journal={arXiv preprint arXiv:2602.06039},
  year={2026},
  eprint={2602.06039},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
