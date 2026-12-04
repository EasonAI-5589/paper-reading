# WideSearch: Benchmarking Agentic Broad Info-Seeking

- **论文**: WideSearch: Benchmarking Agentic Broad Info-Seeking
- **作者**: Ryan Wong, Jiawei Wang, Junjie Zhao, Li Chen, Yan Gao, Long Zhang, Xuan Zhou, Zuo Wang, Kai Xiang, Ge Zhang, Wenhao Huang, Yang Wang, Ke Wang（共 13 人）
- **机构**: **ByteDance Seed**
- **发表**: arXiv 预印本（v1 2025-08-11，v2 2025-08-28）
- **arXiv / DOI**: [arXiv:2508.07999](https://arxiv.org/abs/2508.07999)
- **项目 / 代码**: [widesearch-seed.github.io](https://widesearch-seed.github.io/) · [ByteDance-Seed/WideSearch](https://github.com/ByteDance-Seed/WideSearch)
- **Zotero**: 待补录（本机 Zotero 未启动，启动后 `zot.py add-arxiv 2508.07999`，见 [zotero/README.md](../../../zotero/README.md)）

现有 Agent 检索基准（如 BrowseComp 等）主要聚焦“深搜（deep search）”或综合研究报告生成，而真实科研调研与日常决策中大量任务受困于**“宽规模原子信息收集（wide-scale info-seeking）”**——认知难度不高，但需要针对成百上千实体做系统性穷举检索、去重核验并组织为严格完整的结构化表格。为此，ByteDance Seed 团队人工构建并经五阶段严格质控推出中英双语基准 **WideSearch**：包含横跨 15+ 真实领域、源自真实用户需求的 **200 道题目（英文 100 题 + 中文 100 题）**，每题要求智能体按目标列结构填满所有原子级客观条目，任意漏行、错项或混入冗余脏数据均会导致整表失败。基于 **Item-level F1**、**Row-level F1** 与 **整表成功率（Success Rate）** 评测 10+ 前沿单/多智能体及商业端到端搜索系统：多数系统单次整表成功率接近 **0%**（单智能体 `Avg@4` 最高 `OpenAI o3` 仅 **4.5%**、`Pass@4` 最高 **9.0%**；`Claude Sonnet 4 Thinking`、`Gemini 2.5 Pro`、`Doubao-Seed-1.6 Thinking` `Pass@4` 均仅 **5.0%**），`Row F1` 约 **20.7%–34.0%**、`Item F1` 约 **41.3%–57.9%**（测试时多次重试 Item F1 可逼近 80%）；相比之下，人类交叉核验在充分时间下可达到接近 **100%** 成功率。误差分析表明瓶颈并非“找不到单条事实”，而是不完整规划、缺乏交叉验证与大表格收口完整性失守。

**与主题的关系**: 在 [Agent/Evaluation-Benchmark](../) 中精准补全「深搜 vs 宽搜」坐标轴的另一半，与测网页深搜集合召回的 [DeepSearchQA](../%5BArxiv%202601.20975%5D%20DeepSearchQA%20%28DeepMind%29%20%E2%AD%90/) 形成直接双生对照（且 [Harbor-Index](../%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/) Table 12 显示其仅用 3 题即可达 $\rho=0.988$ 排名一致性）。

## 对我们的用处

- **评估调研与文献整理型 Agent 必须补上「Item F1 × Row F1 × 整表零遗漏率」三层指标**：只测单跳检索命中率会严重高估系统可靠性（Item F1 ~58% 对应整表成功率仅 2–5%），大规模文献建库、实验结果汇总与实体比对都卡在全量覆写校验与自查止停环节。
- **为长程多代理分解提供自然试金石**：WideSearch 题型天生适合「列规划 + 并发实体核查 + 严格 Schema 汇总校验」的分治 Harness，可直接用于检验主从协调与子代理上下文防污染设计。

## BibTeX

```bibtex
@article{wong2025widesearch,
  title={WideSearch: Benchmarking Agentic Broad Info-Seeking},
  author={Wong, Ryan and Wang, Jiawei and Zhao, Junjie and Chen, Li and Gao, Yan and Zhang, Long and Zhou, Xuan and Wang, Zuo and Xiang, Kai and Zhang, Ge and Huang, Wenhao and Wang, Yang and Wang, Ke},
  journal={arXiv preprint arXiv:2508.07999},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
