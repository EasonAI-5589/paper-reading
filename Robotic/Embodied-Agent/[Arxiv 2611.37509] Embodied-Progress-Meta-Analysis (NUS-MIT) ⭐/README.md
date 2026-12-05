# Embodied-Progress-Meta-Analysis: How Much Has Embodied AI Progressed? A Meta-Analysis on Robot Manipulation Benchmarks vs. VLA, WAM, and LLM Agents

- **论文**: How Much Has Embodied AI Progressed? A Meta-Analysis on Robot Manipulation Benchmarks vs. VLA, WAM, and LLM Agents
- **作者**: Gang Yang、Nigel Jian Wei Goh、Shuo Sun、Christina Dao Wen Lee 等
- **机构**: NUS Advanced Robotics Centre / SMART / MIT Center for Collective Intelligence（Thomas W. Malone）
- **发表**: arXiv 预印本（2026-11-27）
- **arXiv / DOI**: [arXiv:2611.37509](https://arxiv.org/abs/2611.37509)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.37509`，见 [zotero/README.md](../../../zotero/README.md)）

NUS 与 MIT 的元分析：机器人操作策略（VLA、WAM，到最近的 LLM Agent）几个月就进步一次，但每个基准只在很窄的范围内能区分它们——老基准饱和，新基准上多数策略只有个位数，所以跨基准没法比，进步速度也量不出来。作者借鉴教育测量中的「测验等值（test linking）」，通过共有策略把不同基准连起来，把策略能力和任务难度放到**同一个 Elo 量表**上：策略在某任务上的成功几率等于能力与难度之比。用于 2022-12 至 2026-10 发布的 44 个策略、LIBERO / SimplerEnv / RoboTwin 2.0 / RoboDojo 四个基准（212 个测试用例、395,092 次试验），预测留出基准结果的平均分误差 6.8 点（按任务平均为 11.9）。结论：今天最好的策略约是 RT-1 的 18 倍；平均每 8.5 个月能力翻倍，2026 年 6 月以来最佳策略进步速度约为此前的 10 倍；新基准难度每年约增长 8.5 倍，RoboDojo 中位任务约是 LIBERO 的 1,200 倍难；除 RoboDojo 外的基准都已饱和，按当前速度 RoboDojo 约在 2027 年 9 月饱和。

**与主题的关系**: 给本目录所有榜单数字提供统一标尺；RoboDojo 背景见 [RoboDojo](../%5BArxiv%202607.04434%5D%20RoboDojo%20%28%E6%B8%AF%E5%A4%A7-Berkeley-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/)。

## 对我们的用处

- **用 Elo + 测验等值把不同基准放到一个量表上**：我们自己的评测或基准论文需要和多个已有基准对齐时，可以直接借这套方法。

## BibTeX

```bibtex
@article{yang2026embodiedprogress,
  title={How Much Has Embodied AI Progressed? A Meta-Analysis on Robot Manipulation Benchmarks vs. VLA, WAM, and LLM Agents},
  author={Yang, Gang and Goh, Nigel Jian Wei and Sun, Shuo and others},
  journal={arXiv preprint arXiv:2611.37509},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
