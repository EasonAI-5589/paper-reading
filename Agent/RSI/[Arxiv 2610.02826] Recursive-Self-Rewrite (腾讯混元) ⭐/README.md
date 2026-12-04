# Scaling Trajectories for Complex Tasks through Recursive Self-Rewrite

- **论文**: Scaling Trajectories for Complex Tasks through Recursive Self-Rewrite
- **作者**: Zongxia Li, Yucheng Shi, Zhongzhi Li, Junyao Yang, Ruhan Wang, Chengsong Huang, Fuxiao Liu, Haitao Mi, Jordan Boyd-Graber, Leowei Liang
- **机构**: Tencent HY LLM Frontier × UMD / UGA / NUS / IU / WashU / NTU
- **发表**: arXiv 预印本（2026-10-02，16 页 5 图）
- **arXiv / DOI**: [arXiv:2610.02826](https://arxiv.org/abs/2610.02826)
- **代码 / 权重**: [IntelligenceLab/RSR-27B](https://huggingface.co/IntelligenceLab/RSR-27B)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.02826`，见 [zotero/README.md](../../../zotero/README.md)）

高难任务上的成功轨迹是强化与微调模型极其宝贵的监督数据，但借助高度特化的专用 Harness（含特殊提示、外部脚手架干预等）找出的解法往往无法直接在常规通用 Harness 部署条件下复现。腾讯混元前沿探索组等提出 **Recursive Self-Rewrite（RSR）** 框架：先让同一底座模型 `Qwen-3.8-27B` 在多种特化 Harness 下协作攻克约 **3,000 道自建终端任务**（三套特化 Harness 联合解出 **759 题**，比池内最强单 Harness 高出 **34.3%**）；再引入 **Planner → Critic → Executor** 闭环——Planner 将异构成功轨迹抽象为可泛化步骤手册（Runbook），Critic 严格筛除验证器投机（verifier leakage）与答案泄漏并触发递归修订，Executor 则在全新隔离沙盒内**仅用标准通用 Harness** 照合格 Runbook 从头重走一遍，生成干净可迁移的轨迹。藉此把 **2,001 条特化源轨迹扩增为 11,094 条通用 Harness 重写轨迹**做 SFT 训练，显著击败原底座与直接源轨迹 SFT：相对于 `Qwen-3.8-27B` 基线，`pass@3` 在 Terminal-Bench 2 从 **57.0% → 74.2%**、Terminal-Bench 4 从 **1.5% → 9.1%**、自建 Terminal-Bench Hard 从 **39.0% → 63.0%**、Software Terminal-Bench 从 **3.0% → 6.0%**，LHTB 过程奖励从 **0.21 → 0.29**。

**与主题的关系**: 归属 [Agent/RSI](../) 方向 4「Harness × 模型权重协同演化」，亦是后续闭环作 [Terminal-RSI](../%5BArxiv%202610.22192%5D%20Terminal-RSI%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-NUS%29%20%E2%9C%85%E2%AD%90/) 中“RSR 阶段”的核心基础方法，正面解决了「外层强 Harness 搜得的解法如何无损蒸馏进标准通用 Harness 下的模型权重」这一关键难题。

## 对我们的用处

- **「多特化 Harness 广搜 + Runbook 清洗 + 通用 Harness 重走蒸馏」配方**：训练自有执行模型时，推理搜解期大可放开用多套强脚手架甚至引导探索，但在写入 SFT 数据集前必须经 Critic 防泄题核验并在目标极简通用 Harness 下独立跑通一次，避免把测试时脚手架偏置学死在权重里。

## BibTeX

```bibtex
@article{li2026scaling,
  title={Scaling Trajectories for Complex Tasks through Recursive Self-Rewrite},
  author={Li, Zongxia and Shi, Yucheng and Li, Zhongzhi and Yang, Junyao and Wang, Ruhan and Huang, Chengsong and Liu, Fuxiao and Mi, Haitao and Boyd-Graber, Jordan and Liang, Leowei},
  journal={arXiv preprint arXiv:2610.02826},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
