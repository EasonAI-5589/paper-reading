# AgenTracer-v2: Agentic Failure Tracer for LLM Agentic Systems

- **论文**: AgenTracer-v2: Agentic Failure Tracer for LLM Agentic Systems
- **作者**: Guibin Zhang, Haoyu Lu, Junhao Wang, He Zhu, Kun Wang, Wangchunshu Zhou, Shuicheng YAN
- **发表**: NeurIPS 2026 Poster（[OpenReview HyejvL5c6c](https://openreview.net/forum?id=HyejvL5c6c)，2026-09-24 公开记录 / 2026-11-18 Camera-Ready 修订，CC BY 4.0）
- **arXiv / 原文状态**: 暂未发现公开 arXiv 预印本；**当前仅核验 OpenReview 公开元数据与摘要**（完整论文 PDF 受 OpenReview 登录/人机验证限制且尚待公开释放，正文细节、模型骨干与分项实验表暂缺）
- **Zotero**: 待补录（见 [zotero/README.md](../../../zotero/README.md)，待 PDF 公开或本地获取后补建条目）

针对前作 [AgenTracer](../%5BICLR%202026%5D%20AgenTracer/) 与既有归因器受限于「被动一次性读取整条轨迹（passive, full-trajectory analysis）」、在超长且动态演化的执行轨迹上易失效的瓶颈，原团队提出主动式、多跳工具增强的失败归因智能体 **AgenTracer-v2**，将失败追踪重构为一个主动诊断决策过程。围绕数据与推理两条线：① 在数据侧构建框架无关的确定性系统回滚（deterministic system rollback）数据合成引擎 **Tracer-Flywheel**，自动产出 **8K** 条带精确故障归因标注的轨迹数据集（较前作 `TracerTraj-2.5K` 扩增约 3.2 倍）；② 在建模侧基于上述监督训练归因智能体，使其能够借助内置诊断工具协同执行 **token-efficient 全局摘要（global summarization）、定向向内钻取检查（targeted inward inspection）与向外探索（outward exploration）** 的多跳定位。根据公开摘要报告的实验结果，**AgenTracer-v2** 在归因准确率上持续超越 `GPT-5.2`、`Gemini-3-Pro` 及既有专用归因器最高达 **21.83%**，在超过 **300K tokens** 的超长轨迹上仍保持稳健表现，并能产出可行动的纠正反馈以显著提升下游智能体系统与多 LLM 强化学习训练效果。

**与主题的关系**: 延续 [Who&When](../%5BICML%202025%5D%20Who-and-When/) 与 [AgenTracer](../%5BICLR%202026%5D%20AgenTracer/) 谱系，将长程轨迹失败归因从被动全量阅读推进到「主动多跳工具检索 + 确定性回滚合成 8K 轨迹 + 300K+ 超长上下文稳健性」的最新代表作（NeurIPS 2026）。

## 对我们的用处

- 将失败归因器本身实现为「全局摘要 + 局部钻取」的**主动多跳工具调用智能体**，为突破超长上下文（300K+ tokens）下的注意力稀释提供了清晰的架构演进方向（可待全文公开后重点核查工具原语与训练配方）。
- `Tracer-Flywheel` 的确定性系统回滚合成思路可与 [Aegis](../%5BICLR%202026%5D%20Aegis/)、[Who&When Pro](../%5BNeurIPS%202026%5D%20Who-and-When-Pro/) 横向对照，用于评估「全状态回滚重演 vs 缓存热启动注入」在不同执行环境下的标签保真度。
- **核验边界提示**：本卡片所有事实严格限定于 OpenReview 公开摘要与元数据；后续引用具体基准提升基数、基座模型参数量或 RL 算法细节前，需待完整 PDF 公开后补读核实。

## BibTeX

```bibtex
@inproceedings{zhang2026agentracerv2,
  title={AgenTracer-v2: Agentic Failure Tracer for {LLM} Agentic Systems},
  author={Zhang, Guibin and Lu, Haoyu and Wang, Junhao and Zhu, He and Wang, Kun and Zhou, Wangchunshu and Yan, Shuicheng},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems (NeurIPS)},
  year={2026},
  url={https://openreview.net/forum?id=HyejvL5c6c}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
