# MAST: Why Do Multi-Agent LLM Systems Fail?

- **论文**: Why Do Multi-Agent LLM Systems Fail?
- **作者**: Mert Cemri, Melissa Z. Pan, Shuyi Yang, Lakshya A. Agrawal, Bhavya Chopra, Rishabh Tiwari, Kurt Keutzer, Aditya Parameswaran, Dan Klein, Kannan Ramchandran, Matei Zaharia, Joseph E. Gonzalez, Ion Stoica
- **机构**: UC Berkeley、Intesa Sanpaolo
- **发表**: NeurIPS 2025 Datasets and Benchmarks Track Spotlight（`DOI: 10.52202/085713-4082`；arXiv 提交于 2025-03-17，v3 更新于 2025-10-26）
- **arXiv / DOI**: [doi:10.52202/085713-4082](https://doi.org/10.52202/085713-4082) · [arXiv:2503.13657](https://arxiv.org/abs/2503.13657)
- **代码 / 数据**: [multi-agent-systems-failure-taxonomy/MAST](https://github.com/multi-agent-systems-failure-taxonomy/MAST) · [MAST-Data (Hugging Face)](https://huggingface.co/datasets/mcemri/MAST-Data)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2503.13657`，见 [zotero/README.md](../../../zotero/README.md)）

针对多智能体系统（MAS）在主流基准上增益有限却缺少系统性失效归因基准的问题，UC Berkeley 收集并标注了涵盖 7 个主流 MAS 框架的 `1,600+` 条完整执行轨迹数据集 **MAST-Data**，并通过人类专家深度剖析 `150` 条轨迹（标注者间一致性 $\kappa=0.88$）构建首个多智能体失效分类法 **MAST**，归纳出三大类共 **14 种失效模式**：（i）系统规范与设计缺陷（System Design Issues）、（ii）智能体间错位（Inter-Agent Misalignment，如上下文重置、信息隐瞒、无视队友输入、重复死循环）以及（iii）任务验证与过早终止缺陷（Task Verification）。配套发布的 LLM-as-a-Judge 自动标注管线在 GPT-4 / Claude 3 / Qwen2.5 / CodeLlama 与跨领域轨迹上实证揭示：大量 MAS 失败源于组织控制流与验证机制缺陷，而非单模型本身推理能力不足。

**与主题的关系**: 归属 [Agent/Evaluation-Benchmark](../) 方向 2「评测协议、失败归因与基准审计」，是多智能体协同失效诊断与 [Aegis](../%5BICLR%202026%5D%20Aegis%20%28%E5%8C%97%E5%A4%A7-%E6%B8%85%E5%8D%8E-NUS%29/) 的核心分类学底座。

## 对我们的用处

- MAST 的 14 类失效模式（尤其是信息隐瞒、上下文重置丢失、无限重复循环与缺乏验证）为设计多智能体闭环控制流护栏与结构诊断指标提供了直接锚点。
- 可直接复用 `MAST` 分类法对多智能体运行失败轨迹做自动归因统计。

## BibTeX

```bibtex
@inproceedings{cemri2025mast,
  title={Why Do Multi-Agent LLM Systems Fail?},
  author={Cemri, Mert and Pan, Melissa Z. and Yang, Shuyi and Agrawal, Lakshya A. and Chopra, Bhavya and Tiwari, Rishabh and Keutzer, Kurt and Parameswaran, Aditya and Klein, Dan and Ramchandran, Kannan and Zaharia, Matei and Gonzalez, Joseph E. and Stoica, Ion},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track},
  year={2025},
  doi={10.52202/085713-4082},
  eprint={2503.13657},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
