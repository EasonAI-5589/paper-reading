# EdgeBench: Unveiling Scaling Laws of Learning from Real-World Environments

- **论文**: EdgeBench: Unveiling Scaling Laws of Learning from Real-World Environments
- **作者**: Deyao Zhu, Xin Zhou, Shengling Qin, Xuekai Zhu, ..., Ge Zhang, Wangchunshu Zhou, Yantao Du, Wenhao Huang, Guang Shi（共 47 人）
- **机构**: ByteDance Seed（Seed Edge）
- **发表**: arXiv 预印本（2026-07-06）
- **arXiv / DOI**: [arXiv:2607.05155](https://arxiv.org/abs/2607.05155)
- **代码 / 数据**: 暂未在 arXiv 摘要披露具体仓库 URL（正文声明公开发布 51 题与完整评测框架，待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.05155`，见 [zotero/README.md](../../../zotero/README.md)）

预训练 Scaling Law 已清晰刻画了模型随数据与算力扩张的规律，但模型在**部署之后如何通过与真实环境持续交互进行在线学习（post-deployment environment learning）**一直缺乏定量定律。ByteDance Seed 团队构建了超长程真实环境学习基准 **EdgeBench**：包含横跨**科研发现、软件工程、组合优化、专业知识工作、形式化数学与交互式游戏**六大领域的 **134 道真实世界高难任务**，每道题支持在丰富多级反馈下连续运行 **至少 12 小时**（公开发布其中 **51 题**与完整评测框架）。基于总计约 **38,000 小时** Agent 环境交互日志的定量分析，本文首次发现并高精度拟合出环境学习整体性能遵循 **log-sigmoid Scaling Law（决定系数 $R^2 = 0.998$）**，并揭示跨代际前沿模型的**环境学习速度约每三个月翻一倍**。

**与主题的关系**: 在 [Agent/Evaluation-Benchmark](../) 中把 Agent 评估窗口从分钟级/数十分钟推向 **≥12 小时** 级别，并与 [RSI](../../Harness-RSI/) 形成直接理论桥梁——用严密的经验 Scaling Law 定量度量 Agent 从环境反馈中持续自学的速率与极限。

## 对我们的用处

- **用 log-sigmoid 规律预估长程自进化试验收益与停机时机**：在自改进/测试时演化实验中，不应盲目线性外推算力预算，可拟合 log-sigmoid 曲线识别平台饱和拐点并据此设置早停策略。
- **优先选用含多级密集反馈的 ≥12 小时评测基线**：检验持续记忆、Harness 演化或测试时学习算法时，单回合或短任务极易被预训练先验主导，可借鉴 EdgeBench 的公开 51 题子集与多级过程反馈架构。

## BibTeX

```bibtex
@article{zhu2026edgebench,
  title={EdgeBench: Unveiling Scaling Laws of Learning from Real-World Environments},
  author={Zhu, Deyao and Zhou, Xin and Qin, Shengling and Zhu, Xuekai and Ding, Hangliang and Zhong, Shu and Wen, Zixin and Xie, Zhonglin and Gou, Chenhui and Ren, Linxuan and Wang, Yueyang and Zhong, Junfeng and Liu, Rui and Gao, Tian and Lin, Yangguang and Zhang, Jingyuan and Song, Maojia and Qi, Xuan and Wu, Jinhong and Zhang, Chenyang and Piao, Yinzhu and Niu, Ziru and Lin, Hongbin and Meng, Lingxiang and Tang, Peng and Tang, Chengyao and Wu, Shanyu and Zheng, Huanyu and Liu, Yu and Zhu, Liya and Wang, He and Ding, Ming and Wan, Ziyu and Liu, Hao and Wang, Sibo and Zhu, Haotian and Zhang, Xintian and Chai, Nan and Liu, Yipeng and Lai, Panhao and Yuan, Sihang and Su, Zixin and Zhang, Ge and Zhou, Wangchunshu and Du, Yantao and Huang, Wenhao and Shi, Guang},
  journal={arXiv preprint arXiv:2607.05155},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
