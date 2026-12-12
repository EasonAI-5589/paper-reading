# Long-Horizon-Terminal-Bench 2.0: Automating Diverse Task Construction and Measuring Sustained Agent Progress

- **论文**: Long-Horizon-Terminal-Bench 2.0: Automating Diverse Task Construction and Measuring Sustained Agent Progress
- **作者**: Zongxia Li, Zhongzhi Li, Yucheng Shi, Ruhan Wang, Junyao Yang, Chengsong Huang, Zhichao Liu, Xiyang Wu, Anhao Li, Yue Yu, Ergan Shang, Fuxiao Liu, Tong Zheng, Ninghao Liu, Lichao Sun, Haitao Mi, Leowei Liang（共 17 人）
- **机构**: Tencent HY LLM Frontier × UMD / UGA / IU / NUS / WashU / UMN / CMU / PolyU / Lehigh
- **发表**: arXiv 预印本（2026-10-09，21 页 11 图 3 表含附录）
- **arXiv / DOI**: [arXiv:2610.14146](https://arxiv.org/abs/2610.14146)
- **代码 / 数据**: [项目主页 zli12321.github.io/LHTB](https://zli12321.github.io/LHTB/)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.14146`，见 [zotero/README.md](../../../zotero/README.md)）

长程终端基准必须能够衡量 Agent 是否在数小时交互中持续推进真实工作流，而不仅是在末端给一个脆弱的通过/失败二元判定。**Long-Horizon-Terminal-Bench 2.0（LHTB 2.0）** 在保留原有 **46 题**并修补任务与评测基础设施缺陷的基础上，新增扩展 **31 题**至 **77 题、横跨 13 个领域与 8 种任务类型**：核心方法是从可工作的科学或工程制品出发，构建参数化参考实现自动生成多场景——**公开 6 个场景作为行为证据，留出 3 个场景专供隐藏评测**——并通过**密集进度阶梯（dense progress ladders）**奖励部分真实进展同时防止背诵公开输出。同时，评测窗口从 90 分钟扩展至 **3 小时**，并**每 30 分钟**采集一次验证器检查点以直观测绘单次运行内的持续推进轨迹。跨 **15 个前沿模型共 1,145 条评测运行**显示：`GPT-6-astra` 以密集平均奖励 **0.69**（**37 题**达 $R\ge 0.95$）居首，`GPT-5.6-sol`（**0.67**，**32 题**达标）紧随其后；而在 **30 道重建类任务**上，纯二元终态得分均值仅 **0.221**、密集进度阶梯均分则达 **0.653**，充分揭示仅看终态通关掩盖了大量真实中间工程进展。

**与主题的关系**: 在 [Agent/Evaluation-Benchmark](../) 中与 [Terminal-Bench](../%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/)、[Benchmarks-as-Software](../%5BArxiv%202611.08417%5D%20Benchmarks-as-Software%20%28Stanford-Cornell%29%20%E2%AD%90/) 共同深化命令行终端长程评测基础设施，也是腾讯混元前沿探索组 [Terminal-RSI](../../Harness-RSI/%5BArxiv%202610.22192%5D%20Terminal-RSI%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-NUS%29%20%E2%9C%85%E2%AD%90/) 与 [Recursive-Self-Rewrite](../../Harness-RSI/%5BArxiv%202610.02826%5D%20Recursive-Self-Rewrite%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) 验证长程过程奖励提效的核心试金石。

## 对我们的用处

- **「密集进度阶梯 + 30 分钟检查点 + 公开/留出场景拆分」评测设计**：针对动辄跑 1–3 小时的复杂工程/科研任务，避免纯终态 0/1 评价导致全军覆没且无法区分模型差异；采用参数化生成的多场景集，公开行为证据场景与留出验真场景分离可严防死记测试输出。
- **直接对接长程 RL 过程奖励设计**：每半小时采集验证状态与分级阶梯打分不仅能用于评测，更是检验模型是否「前半程瞎忙还是稳步逼近」的诊断探针。

## BibTeX

```bibtex
@article{li2026longhorizon,
  title={Long-Horizon-Terminal-Bench 2.0: Automating Diverse Task Construction and Measuring Sustained Agent Progress},
  author={Li, Zongxia and Li, Zhongzhi and Shi, Yucheng and Wang, Ruhan and Yang, Junyao and Huang, Chengsong and Liu, Zhichao and Wu, Xiyang and Li, Anhao and Yu, Yue and Shang, Ergan and Liu, Fuxiao and Zheng, Tong and Liu, Ninghao and Sun, Lichao and Mi, Haitao and Liang, Leowei},
  journal={arXiv preprint arXiv:2610.14146},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
