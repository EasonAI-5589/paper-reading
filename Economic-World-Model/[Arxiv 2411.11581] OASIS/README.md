# OASIS: Open Agent Social Interaction Simulations with One Million Agents

- **论文**: OASIS: Open Agent Social Interaction Simulations with One Million Agents
- **作者**: Ziyi Yang, Zaibin Zhang, Zirui Zheng, Yuxian Jiang, Ziyue Gan, Zhiyu Wang, Zijian Ling, Jinsong Chen, Martz Ma, Bowen Dong, Prateek Gupta, Shuyue Hu, Zhenfei Yin, Guohao Li, Xu Jia, Lijun Wang, Bernard Ghanem, Huchuan Lu, Chaochao Lu, Wanli Ouyang, Yu Qiao, Philip Torr, Jing Shao
- **机构**: Shanghai AI Lab、CAMEL-AI、University of Oxford、KAUST 等
- **发表**: arXiv 预印本（2024-11-18）
- **arXiv / DOI**: [arXiv:2411.11581](https://arxiv.org/abs/2411.11581)
- **代码**: [camel-ai/oasis](https://github.com/camel-ai/oasis)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2411.11581`）

面向 X 与 Reddit 等在线社交平台的大规模开源多智能体仿真器，将并发主体规模推高至 **100 万级**。系统集成了动态演化的社交图谱、多样化平台动作空间（关注、发帖、评论、转发等）以及基于兴趣与热度的推荐算法环境，在平台级实验中复现了信息级联扩散、群体极化与羊群效应，并对比了不同主体规模下的涌现差异——发现更大规模会显著增强群体动力学与观点多样性。

**与主题的关系**: 代表社会仿真从“几十人小镇”走向“百万级并发引擎”的系统工程拐点；在 EWM 中主要用于刻画**舆论情绪、信息传播与羊群效应**对市场预期的外生/内生冲击。

## 对我们的用处

- 可参考其推荐引擎 + 异步时间步调度架构，在金融/加密市场 EWM 中耦合“社交媒体舆情层”与“链上/盘口交易层”。
- 其不同主体规模（scale）下的涌现对比实验设计，适合用于检验 EWM 的规模敏感性（25 人 vs 1,000 人 vs 10 万人的相变）。

## BibTeX

```bibtex
@article{yang2024oasis,
  title={OASIS: Open Agent Social Interaction Simulations with One Million Agents},
  author={Yang, Ziyi and Zhang, Zaibin and Zheng, Zirui and Jiang, Yuxian and Gan, Ziyue and Wang, Zhiyu and Ling, Zijian and Chen, Jinsong and Ma, Martz and Dong, Bowen and others},
  journal={arXiv preprint arXiv:2411.11581},
  year={2024}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
