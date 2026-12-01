# Failure Broadens, Success Sharpens: Continual Adaptation of Tool-Use Agents with Dual-Polarity Memory

- **论文**: Failure Broadens, Success Sharpens: Continual Adaptation of Tool-Use Agents Across Diverse Tasks with Dual-Polarity Memory
- **作者**: Tianmai M. Zhang, Hoda Shajari, Amr Hendy, Xiaohu Liu, Piyush Behre, Omar Zia Khan, Ankur Gupta
- **机构**: University of Washington、Microsoft
- **发表**: NeurIPS 2026 Workshop (Towards Test-Time Continual Learning Agents) / arXiv 2026-11-25
- **arXiv / DOI**: [arXiv:2611.33612](https://arxiv.org/abs/2611.33612)
- **代码**: 未见公开官方仓库
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.33612`）

在异构多域工具调用任务流中，现有工作少有拆清「成功轨迹记忆」与「失败轨迹记忆」各自究竟贡献了什么能力。本文提出无需向量检索的轻量框架 DualPM（Dual-Polarity Memory with Periodic Maintenance）：在每条轨迹的局部成功与失败片段上分别生成可定制反思与程序记忆，并在长任务流上按容量上限周期性整合记忆以防膨胀。细粒度在线序列评测揭示了一个高度凝练的规律：**失败记忆主要负责「拓宽（broadens）」探索与覆盖边界，成功记忆主要负责「锐化（sharpens）」执行效率与准确度**，双极性结合才能同时吃透两头，并在 EvoMemBench 上验证了跨任务流可移植性。

**与主题的关系**: 用清晰可控的消融实验把「成功经验」和「失败教训」的机理作用拆开，与 `ReasoningBank` 形成直接递进对话。

## 对我们的用处

- 「Failure Broadens, Success Sharpens」是极好的经验设计准则：平时维护 Skill 或反思账本时，不能只存成功模板（容易路径依赖），也不能只记翻车表（缺少高效正例收敛），需双极性配对并配定期容量整理。

## BibTeX

```bibtex
@article{zhang2026dualpm,
  title={Failure Broadens, Success Sharpens: Continual Adaptation of Tool-Use Agents Across Diverse Tasks with Dual-Polarity Memory},
  author={Zhang, Tianmai M. and Shajari, Hoda and Hendy, Amr and Liu, Xiaohu and Behre, Piyush and Khan, Omar Zia and Gupta, Ankur},
  journal={arXiv preprint arXiv:2611.33612},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
