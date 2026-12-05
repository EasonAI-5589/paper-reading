# Show-Harness: Just a VLM Agent Can Play Robots

- **论文**: Show-Harness: Just a VLM Agent Can Play Robots
- **作者**: Yanzhe Chen、Zechen Bai、Zhijun Cao、Wenzheng Zeng 等
- **机构**: NUS Show Lab（Mike Zheng Shou 组）
- **发表**: arXiv 预印本（2026-09-09）
- **arXiv / DOI**: [arXiv:2609.10522](https://arxiv.org/abs/2609.10522)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.10522`，见 [zotero/README.md](../../../zotero/README.md)）

NUS Show Lab 的具身 Harness：给 VLM 暴露一组**离散的语义动作单元**，由本体专属解释器确定性地落到机器人局部动作上，VLM 仍直接负责细粒度物理决策。同一接口下：① 闭源前沿 VLM 可零样本控制机器人；② 小型开源 VLM 只需几个 GPU 小时微调即可低成本部署。另做 `GUMI`（GUI Manipulation Interface），把同一语义动作空间扩展到 GUI 演示采集，人和 Agent 不用专门的遥操作硬件就能跨本体「玩」机器人。跨任务、跨本体、跨环境的泛化优于代表性的 agentic 与 VLA 范式。

**与主题的关系**: 「接口对了就能解锁 VLM 具身能力」路线的代表；同组综述见 [Survey-MMEA-PAPAV](../%5BArxiv%202610.30108%5D%20Survey-MMEA-PAPAV%20%28NUS%29/)。

## 对我们的用处

- **语义动作单元 + 确定性本体解释器**：把 CUA 的动作空间设计经验迁到机器人上，正好接 [Agent/Tool-Use](../../../Agent/Tool-Use/) 主题；GUMI 用 GUI 采演示的思路可用于低成本收集具身数据。

## BibTeX

```bibtex
@article{chen2026showharness,
  title={Show-Harness: Just a VLM Agent Can Play Robots},
  author={Chen, Yanzhe and Bai, Zechen and Cao, Zhijun and others},
  journal={arXiv preprint arXiv:2609.10522},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
