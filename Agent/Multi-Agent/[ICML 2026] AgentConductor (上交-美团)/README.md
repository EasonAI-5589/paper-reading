# AgentConductor: Topology Evolution for Multi-Agent Competition-Level Code Generation

- **论文**: AgentConductor: Topology Evolution for Multi-Agent Competition-Level Code Generation
- **作者**: Siyu Wang, Ruotian Lu, Zhihao Yang, Yuchao Wang, Yanzhou Zhang, Lei Xu, Qimin Xu, Guojun Yin, Cailian Chen, Xinping Guan
- **机构**: Shanghai Jiao Tong University、Meituan
- **发表**: ICML 2026（Poster；arXiv v1 提交于 2026-02-19）
- **arXiv / DOI**: [arXiv:2602.17100](https://arxiv.org/abs/2602.17100)
- **代码**: 作者官方代码暂未公开（GitHub 存在社区第三方复现，如 `RobinElysia/Agent-Contuctor`）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2602.17100`）

现有拓扑剪枝与图生成方法在面对竞赛级代码生成时，往往既无法依据题目难度自适应调节拓扑稠密程度，又缺乏基于单测报错在单题内迭代演化拓扑的能力。AgentConductor 以 `Qwen2.5-3B-Instruct` 作为中心编排器（先经 `GPT-4o` 合成并严格校验的 `4,500` 条一/二轮拓扑样本做 LoRA SFT，再在 `4×A800` 上用 `verl` GRPO 结合安全沙盒反馈联合优化），按推断难度生成结构化 YAML 分层 DAG（支持层内并行与跨层引用），当首轮沙盒执行失败时根据细粒度报错（`WA/TLE/MLE/RE/CE`）在第二轮重构拓扑，最大交互轮数设上限 $K=2$；同时提出结合节点、边与直径惩罚项的拓扑密度指标及难度区间划分边界，防止对难题过度稀疏剪枝。在以 `gpt-4o-mini` 为执行节点的评测中，于 `APPS`（`58.8%` vs `MetaGPT 51.3%` / `Chain-of-Agents 41.6%`）、`LiveCodeBench v4`（`46.3%` vs `CoA 44.9%`）、`CodeContests`（`38.8%` vs `FlowReasoner 37.7%`）、`HumanEval`（`97.5%`）与 `MBPP`（`95.1%`）取得全面领先，在 APPS 上耗时 `277,600` Prompt + `79,800` Completion Tokens（低于 `AFlow` 的 `531,450 + 184,800`），并在 `GAIA`（`53.8%`）、`HLE`（`22.6%`）、`PopQA`（`50.3%`）展现跨领域迁移潜力。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，代表「难度区间校准密度约束 + 沙盒执行反馈驱动的多轮分层 DAG 演化」前沿路线。

## 对我们的用处

- 「难度区间划分的拓扑密度正则 + 细粒度沙盒错因分级奖励」能够有效抑制普通稀疏约束对高难问题误剪核心节点的倾向，与拓扑坍塌率诊断高度契合。
- 受限于多轮 GRPO 轨迹长度与训练开销，其轮间重演化硬上限仅设在 $K=2$ 轮、历史轮完整报错直接回喂编排器且执行层锁定单一同构模型，为探索真长程多轮协同、结构化上下文压缩及异构模型升级留下了清晰空间。

## BibTeX

```bibtex
@inproceedings{wang2026agentconductor,
  title={AgentConductor: Topology Evolution for Multi-Agent Competition-Level Code Generation},
  author={Wang, Siyu and Lu, Ruotian and Yang, Zhihao and Wang, Yuchao and Zhang, Yanzhou and Xu, Lei and Xu, Qimin and Yin, Guojun and Chen, Cailian and Guan, Xinping},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year={2026},
  eprint={2602.17100},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
