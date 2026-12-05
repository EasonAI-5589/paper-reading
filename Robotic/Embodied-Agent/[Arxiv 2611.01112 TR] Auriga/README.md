# Auriga Technical Report: A Task-Agnostic Agent Harness for Zero-Shot Embodied Manipulation

- **论文**: Auriga Technical Report: A Task-Agnostic Agent Harness for Zero-Shot Embodied Manipulation
- **作者**: Chengcheng Wang、Yuheng Shi、Siyu Xu、Yutong Wang 等
- **机构**: 未在论文首页披露（Author List 仅列贡献者）
- **发表**: 技术报告（TR）（2026-10-31）
- **arXiv / DOI**: [arXiv:2611.01112](https://arxiv.org/abs/2611.01112)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.01112`，见 [zotero/README.md](../../../zotero/README.md)）

任务无关的零样本操作 Agent Harness。先量化 RoboDojo 上的**规划-执行鸿沟**：去掉机械臂执行后，GPT-6 Astra 的成功率从参考控制接口下的 `22.5%` 升到 `76.2%`。Auriga 让模型基于**显式的任务信念**做全部决策，通过直接工具调用或合成的多步 Python 程序行动；Harness 提供标定后的 3D 测量、以手指为参考的双臂控制和**唯一的机器人准入网关**。动作前，模型在暂停的仿真中检查可视化轨迹预览；执行中，Harness 检查声明的阶段容差与抓取边界，一旦偏离就停机，并回传测量差异供原地恢复。经 13 轮跨任务能力迭代后冻结评测：RoboDojo `57.7%` SR（64.0 Score），是同模型参考 Harness 的两倍多，场景随机化下仍排第一（学习型策略最多掉 33.9%）；RoboCasa365 `73.2%`。

**与主题的关系**: 与 [Embo-Harness](../%5BArxiv%202611.31201%5D%20Embo-Harness%20%28NTU-%E5%95%86%E6%B1%A4%29%20%E2%AD%90/) 同属 Harness 工程化路线，突出执行前预览与执行中容差闸门。

## 对我们的用处

- **执行前轨迹预览 + 执行中容差闸门 + 单一准入网关**：和「不可逆操作前先停下把关」的安全 Harness 思路一致，可迁移到真机评测的安全层设计。

## BibTeX

```bibtex
@article{wang2026auriga,
  title={Auriga Technical Report: A Task-Agnostic Agent Harness for Zero-Shot Embodied Manipulation},
  author={Wang, Chengcheng and Shi, Yuheng and Xu, Siyu and others},
  journal={arXiv preprint arXiv:2611.01112},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
