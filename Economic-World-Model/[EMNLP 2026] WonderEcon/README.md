# WonderEcon: An Interactive LLM-Agent System for Simulating Economies

- **论文**: WonderEcon: An Interactive LLM-Agent System for Simulating Economies
- **作者**: Jing Qian, Boyu Liu, Wenyuan Gu, Hang Ruan, Cheng Huo, Junjie Yang, Mingyu Deng, Jiale Han, Benyou Wang
- **机构**: 香港中文大学（深圳）等
- **发表**: EMNLP 2026 System Demonstrations（Best Demo Paper，2026-10）
- **arXiv / DOI**: [ACL Anthology:2026.emnlp-demos.77](https://aclanthology.org/2026.emnlp-demos.77/) | [DOI:10.18653/2026.emnlp-demos.77](https://doi.org/10.18653/2026.emnlp-demos.77) | [Demo](https://wonderecon.com)
- **代码**: [Planet-300894/WonderEcon](https://github.com/Planet-300894/WonderEcon)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-doi 10.18653/2026.emnlp-demos.77`）

获 **EMNLP 2026 Best Demo Paper** 的可配置交互式宏观经济多智能体系统，由两大组件构成：① **经济仿真引擎**——家庭、企业、商业银行、央行与政府在五大市场内遵循严格经济规则交互，形成自洽宏观闭环，每个带价格的经济动作走「Observation → Belief → Price → Action」四步自然语言流水线；② **Human-in-the-Loop 玩家接管系统**——允许真人用户在浏览器中直接接管某个经济主体、覆写其决策并与原 LLM 主体的反事实轨迹对比。

**与主题的关系**: `2608.06020` 蓝图团队的落地交互系统代表作，在 `Awesome-Economic-World-Models` 中列为 **L6 交互式经济孪生演示**之一。

## 对我们的用处

- 「Observation → Belief → Price → Action」四步显式决策链把“自由文本信念”压缩成“结构化报价与行动”，是让 LLM 接入严格经济结算引擎的极佳交互接口。
- 人类接管反事实对比（Human-in-the-Loop Override）非常适合作 EWM 可视化展示与行为对齐人工评测。

## BibTeX

```bibtex
@inproceedings{qian-etal-2026-wonderecon,
  title={{W}onder{E}con: An Interactive {LLM}-Agent System for Simulating Economies},
  author={Qian, Jing and Liu, Boyu and Gu, Wenyuan and Ruan, Hang and Huo, Cheng and Yang, Junjie and Deng, Mingyu and Han, Jiale and Wang, Benyou},
  booktitle={Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing: System Demonstrations},
  month=oct,
  year={2026},
  address={Budapest, Hungary},
  publisher={Association for Computational Linguistics},
  url={https://aclanthology.org/2026.emnlp-demos.77/},
  doi={10.18653/2026.emnlp-demos.77},
  pages={818--829}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
