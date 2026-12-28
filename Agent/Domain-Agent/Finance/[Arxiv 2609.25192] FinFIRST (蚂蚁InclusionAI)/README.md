# FinFIRST: Benchmarking Search Agents for Financial Information Retrieval, Sourcing and Traceability

- **论文**: FinFIRST: Benchmarking Search Agents for Financial Information Retrieval, Sourcing and Traceability
- **作者**: Wenqing Wang, Haitao Xiang, Xinyi Zhao, Mingming Yin, Ying Zhong, Zhaoxin Huan, Qiheng Zhou, Jin Zhu, Xiaolu Zhang, Shi Chang, Jun Zhou
- **机构**: 蚂蚁集团（Ant Group / InclusionAI）等
- **发表**: arXiv 预印本（2026-09-21，20 页，3 图 7 表）
- **arXiv / 链接**: [arXiv:2609.25192](https://arxiv.org/abs/2609.25192) · [HF Dataset (inclusionAI/FinFIRST)](https://huggingface.co/datasets/inclusionAI/FinFIRST)

针对既有金融搜索基准只判最终答案、难定位来源错漏与时效/口径偏差的问题，**FinFIRST** 由 50+ 名金融专家基于 18 域分类法、六轴覆盖蓝图、**138 个权威金融数据源注册表**与六阶段质控流水线，构建 **123 道难度梯度的金融深搜任务**，并为每题附带可溯源证据包及三维度原子 Rubric（**原始信息获取、来源核验、计算与答案形成**）。在统一工具环境下横评 15 组模型配置：**`Claude-Opus-5`** 拿下最高原子分 **87.59%**，**`GPT-5.6-Sol`** 拿下最高严格通过率 **71.54%**；所有系统在「计算与答案形成」维度上均一致落后于「原始信息获取」。

**与主题的关系**: [NovaHarness](../../../Harness-RSI/%5BArxiv%202612.07186%5D%20NovaHarness/) 的三大主评基准之一，强调金融搜索中“权威溯源、实体与期间对齐、单位与口径一致”的过程可验证性。

## 对我们的用处

- 138 个金融信源注册表 + 三维原子 Rubric（取数 / 验源 / 计算成形），直接提供了设计可追溯深搜 Agent 评测与出错定位的工具模板。

## BibTeX

```bibtex
@article{wang2026finfirst,
  title   = {FinFIRST: Benchmarking Search Agents for Financial Information Retrieval, Sourcing and Traceability},
  author  = {Wang, Wenqing and Xiang, Haitao and Zhao, Xinyi and Yin, Mingming and Zhong, Ying and Huan, Zhaoxin and Zhou, Qiheng and Zhu, Jin and Zhang, Xiaolu and Chang, Shi and Zhou, Jun},
  journal = {arXiv preprint arXiv:2609.25192},
  year    = {2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
