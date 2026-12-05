# Survey-Agentic-Robotics-Functional: Agentic Robotics: A Functional Perspective

- **论文**: Agentic Robotics: A Functional Perspective
- **作者**: Shaoli Hu、Kaichen Zhou、Xuan Qi、Yuhong Zhao 等
- **机构**: HKUST（Fangneng Zhan 通讯）牵头，作者含 MIT（Paul Liang）、Harvard、Stanford（Mac Schwager）、CUHK 等，刘卓洋为作者之一
- **发表**: arXiv 预印本（2026-11-29）
- **arXiv / DOI**: [arXiv:2611.39572](https://arxiv.org/abs/2611.39572)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.39572`，见 [zotero/README.md](../../../zotero/README.md)）

港科大牵头、MIT / Harvard / Stanford 等参与的 agentic robotics 综述：研究机器人如何自主选择并协调可用能力达成目标，并用交互反馈修正行为。基础模型带来了理解目标、规划动作、评估结果的新手段，但要变成有效的物理行为，决策必须落在机器人的观测、执行能力和运行约束上。文章从四个**功能**方面组织近期系统：感知与状态表示；动作接口与执行要求；决策、规划与协调；闭环反馈与能力提升。分析基础模型、经典机器人方法和学习型策略各自在获取信息、选择可行动作、调整执行中的作用，并专门讨论闭环反馈如何把任务执行与能力提升（技能、程序、模型的改变）连起来；最后梳理基准与已报告结果，检查现有评测是否真正衡量了 agentic 执行与能力提升。

**与主题的关系**: 与 [Survey-Agentic-Robots](../%5BArxiv%202610.20442%5D%20Survey-Agentic-Robots%20%28%E6%B8%AF%E4%B8%AD%E6%96%87-%E5%A4%8D%E6%97%A6-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/)（四域 17 类）、[Survey-MMEA-PAPAV](../%5BArxiv%202610.30108%5D%20Survey-MMEA-PAPAV%20%28NUS%29/)（五能力）同题不同切法，这篇按「功能」切。

## 对我们的用处

- **按功能（感知 / 接口 / 决策 / 闭环改进）组织 agentic robotics**：三篇综述放一起，可直接拼出具身 Agent 方向 related work 的完整骨架。

## BibTeX

```bibtex
@article{hu2026surveyagenticrob,
  title={Agentic Robotics: A Functional Perspective},
  author={Hu, Shaoli and Zhou, Kaichen and Qi, Xuan and others},
  journal={arXiv preprint arXiv:2611.39572},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
