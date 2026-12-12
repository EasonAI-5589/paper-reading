# TTHE: Test-Time Harness Evolution

- **论文**: TTHE: Test-Time Harness Evolution
- **作者**: Jun Nie, Yonggang Zhang, Jun Song, Qianshu Cai, Dahai Yu, Yike Guo, Xinmei Tian, Bo Han
- **机构**: HKBU、USTC、HKGAI、TCL Corporate Research HK
- **发表**: arXiv 预印本（2026-07-09；v3 更新于 2026-11-04，22 页 5 图）
- **arXiv / DOI**: [arXiv:2607.08124](https://arxiv.org/abs/2607.08124)
- **代码**: 暂未在 arXiv 摘要披露官方仓库链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.08124`，见 [zotero/README.md](../../../zotero/README.md)）

针对现有方法在训练或开发集优化好 Harness 后即于测试阶段冻结、从而在遭遇任务分布偏移、未知失败模式或工具交互变化时迅速失效的问题，**TTHE（Test-Time Harness Evolution）** 直接将「可执行的 Harness 程序」视作测试时自适应（Test-Time Adaptation）的状态载体。在无标签的测试批上，同一冻结 LLM 分别挂载不同角色 Harness 协同运行：多个 Agentic **Proposer** 围绕无标签执行轨迹反思探索多样化 Harness 程序改写方向，形成候选种群；**Judge** 利用执行轨迹及执行衍生代理信号挑选最优候选，确定当前批最终输出，并将其传递作为下一批适应的起点——全过程**不更新模型权重、不需要终答真值标签、也不需额外训练适配器模型**。在 Text-to-SQL、竞赛编程、软件工程、数据科学编码、终端任务与工具调用 6 个可验证执行基准上持续超越固定 ReAct 基线，同时揭示「执行衍生代理信号可靠性」是决定无监督测试时演化稳健与否的核心瓶颈。

**与主题的关系**: 归属 [Agent/RSI](../) 方向 3「冻结权重 Harness 自改进」中聚焦测试时无标签流式演化的早期代表；其无真值筛选在 [RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/) 实证对照中也因缺乏正则门控在部分 OOD 设置下出现过退化跌破初始 $H_0$，正好与 [Harness²](../%5BArxiv%202610.14224%5D%20Harness2%20%28Google%20Cloud%29%20%E2%9C%85%E2%AD%90/) 及 [UCoE](../%5BArxiv%202610.17609%5D%20UCoE/) 形成对比谱系。

## 对我们的用处

- **测试时可检查的程序级 TTA 范式**：当测试批存在明确可执行的局部环境信号（单测报错、SQL 执行反馈等）但无终答真值时，可直接演化可控、可审计的 Harness 程序而非盲改权重或隐状态。
- **警惕无真值代理信号的噪声放大**：部署测试时演化必须叠加最小净胜地板（如 `RRSI` 噪声门槛 $\delta$）与回归守门员（如 `Self-Regression-Test`），避免代理裁判偏置把坏改写滚雪球传给后续测试批。

## BibTeX

```bibtex
@article{nie2026tthe,
  title={TTHE: Test-Time Harness Evolution},
  author={Nie, Jun and Zhang, Yonggang and Song, Jun and Cai, Qianshu and Yu, Dahai and Guo, Yike and Tian, Xinmei and Han, Bo},
  journal={arXiv preprint arXiv:2607.08124},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
