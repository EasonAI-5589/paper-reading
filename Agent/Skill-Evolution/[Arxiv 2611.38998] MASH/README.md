# MASH: Multi-Agent Harness Optimization Across Node, Edge, and Graph

- **论文**: Multi-Agent Harness Optimization Across Node, Edge, and Graph
- **作者**: Xinyu Lin, Yufan Liu, Chen Xu, Denghong Luan, Yongqi Li, Fuli Feng, Wenjie Wang
- **机构**: NUS、USTC、Carnegie Mellon University、PolyU
- **发表**: arXiv 预印本（2026-11-28）
- **arXiv / DOI**: [arXiv:2611.38998](https://arxiv.org/abs/2611.38998)
- **代码**: [GeniusNew/MASH_code_public](https://github.com/GeniusNew/MASH_code_public)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.38998`）

多智能体系统（MAS）的 Harness 同时涵盖单代理执行（Node）、智能体间协作（Edge）与全局群组协调（Graph）三个层级，直接照搬单代理优化循环会引发「同一底层根因经下游症状传播被重复诊断」和「多层级候选修复组合爆炸」两大难题。MASH 通过将观测症状追溯到「决策所需信息与实际收到信息之间的共享缺口」来做去重根因诊断，据此生成跨层级协同约束，并用渐进式成本递增的筛选器在下一轮前淘汰弱候选，在四类基准与四种 MAS 拓扑上一致领先现有 Harness 优化基线。

**与主题的关系**: 将 Harness 自动优化从单 Agent 推进到「Node × Edge × Graph」多智能体结构层的代表工作。

## 对我们的用处

- 把多智能体出错归因为「某决策节点所需信息与实际输入之间的共享缺口」能有效避免对着下游症状乱打补丁，对编排类工作流与多代理系统调优很有启发。

## BibTeX

```bibtex
@article{lin2026mash,
  title={Multi-Agent Harness Optimization Across Node, Edge, and Graph},
  author={Lin, Xinyu and Liu, Yufan and Xu, Chen and Luan, Denghong and Li, Yongqi and Feng, Fuli and Wang, Wenjie},
  journal={arXiv preprint arXiv:2611.38998},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
