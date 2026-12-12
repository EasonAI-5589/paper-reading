# HarnessDev: Can LLMs Create and Evolve Their Own Agent Harness?

- **论文**: HarnessDev: Can LLMs Create and Evolve Their Own Agent Harness?
- **作者**: Yuhao Wu, Jingyuan Zhang, Jiajun Shi, Xinping Lei, Qingshui Gu, Yuxuan Zhang, Zexuan Wang, Chen He, Chen Huang, Maojia Song, Zhiyuan Zeng, Shaowen Wang, Jinkai Liu, Yunfeng Shi, Jiaheng Liu, Shen Yan, Wenhao Huang, Ge Zhang, Wenxuan Zhang（共 19 人）
- **机构**: ByteDance Seed × SUTD × Georgia Tech × M-A-P × TokenWave.AI
- **发表**: arXiv 预印本（2026-09-01）
- **arXiv / DOI**: [arXiv:2609.01437](https://arxiv.org/abs/2609.01437)
- **代码 / 数据**: [项目主页 self-developing-agents.github.io](https://self-developing-agents.github.io/)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.01437`，见 [zotero/README.md](../../../zotero/README.md)）

随着 Agent 从研究原型迈向生产工具，其实际能力高度依赖模型外部的可执行基础设施（即 Agent Harness）；然而现有评测往往只在人工选定的固定 Harness 上跑下游分数，很少检验**大模型本身能否从零开发并持续演化一套可运行的 Agent Harness**。**HarnessDev** 把评测对象从“单题任务答案”转向“**可运行 Harness 基础设施**”，设置两个阶段：**Creation（创造）**——模型从极简种子和少量样本出发编写完整可执行 Agent 系统；**Evolution（演化）**——以自建系统为起点根据下游执行反馈迭代修订，追求提升后续任务成绩。在跨越 **4 大领域、5 个下游基准共 2,207 道隐藏评测实例**上评测 **6 个创建大模型** 的 **能力（留出任务成功率）** 与 **效率（执行 Token 成本）**：1）自建 Harness 在**编程与深搜科研**域仍大幅落后成熟人类参考实现，但在**写作与机器学习实验**域已可追平甚至超越所选人工参考框架，同时执行成本差异悬殊；2）演化阶段虽能带来一定分数增益，但过程不稳定且向留出集迁移有限；3）固定运行时执行模型的受控实验表明，演化所得 Harness 的增益**强烈依赖于具体执行模型**，跨模型泛化能力仍然受限。

**与主题的关系**: 在 [Agent/Evaluation-Benchmark](../) 中把“Harness 制造与自我演化”立为一等可测元能力，与聚焦优化器大模型对比的 [HarnessOpt-Bench](../%5BArxiv%202608.06301%5D%20HarnessOpt-Bench%20%28Scale%20AI%29/) 同频共振，并为 [RSI](../../Harness-RSI/) 中的自改进脚手架提供了严苛的留出迁移与跨执行器审计尺子。

## 对我们的用处

- **区分「写作/ML」与「代码/深搜」两类任务的 Harness 演化难易度**：模型自建 Harness 在规则明确、循环迭代型工作流上已能逼近人类工程，但在需要强状态隔离与容错鲁棒性的编程/深搜基础设施上仍远不如成熟工程实践。
- **跨运行时底座验证防绑定**：做自动 Harness 演化实验时，若发现「对演化用执行模型提分、换到另一款强/弱底座却无效甚至掉分」，即属于典型的过拟合执行模型信号，应与 `RRSI`/`AHE` 的跨家族留出检验对齐。

## BibTeX

```bibtex
@article{wu2026harnessdev,
  title={HarnessDev: Can LLMs Create and Evolve Their Own Agent Harness?},
  author={Wu, Yuhao and Zhang, Jingyuan and Shi, Jiajun and Lei, Xinping and Gu, Qingshui and Zhang, Yuxuan and Wang, Zexuan and He, Chen and Huang, Chen and Song, Maojia and Zeng, Zhiyuan and Wang, Shaowen and Liu, Jinkai and Shi, Yunfeng and Liu, Jiaheng and Yan, Shen and Huang, Wenhao and Zhang, Ge and Zhang, Wenxuan},
  journal={arXiv preprint arXiv:2609.01437},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
