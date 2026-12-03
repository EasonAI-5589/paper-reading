# Biomni: Autonomous biomedical research with an artificial intelligence agent

- **论文**: Autonomous biomedical research with an artificial intelligence agent
- **作者**: Kexin Huang, Serena Zhang, Hanchen Wang, Yuanhao Qu, …, Le Cong, Aviv Regev, Jure Leskovec（共 28 人；Stanford、Arc Institute、UC Berkeley、Princeton、UCSF、University of Washington 等）
- **发表**: Science 393(6813), eadz4351，2026-08-20（[DOI 10.1126/science.adz4351](https://doi.org/10.1126/science.adz4351)）
- **预印本**: bioRxiv 2025-06-02，题为 *Biomni: A General-Purpose Biomedical AI Agent*（[DOI 10.1101/2025.05.30.656746](https://doi.org/10.1101/2025.05.30.656746)）
- **代码 / 官网**: [GitHub: snap-stanford/Biomni](https://github.com/snap-stanford/Biomni) · [biomni.stanford.edu](https://biomni.stanford.edu/)
- **Zotero**: 未登记（2026-12-03 Eason 定暂不用 Zotero）

Biomni 是通用生物医学 Agent，分两部分。**Biomni-E1** 是环境：动作发现智能体从 25 个领域的上千篇论文里挖出工具、数据库和实验方案，整理成统一的 Agent 环境。**Biomni-A1** 是智能体：把大模型推理、检索增强的规划和代码执行结合起来，按任务临时组合工作流，不靠预设模板。论文在因果基因排序、药物重定位、罕见病诊断、微生物组分析和分子克隆上做了系统评测，不做任务专门调优；案例包括解读多模态数据、优化蛋白稳定性、调度湿实验仪器和生成可验证的实验方案。

**与主题的关系**: 生物医学方向「领域资源环境 + 通用 Agent」的代表作，也是本子方向的起点。

## 开源代码对照（commit `7748868`，2026-11-16）

- 官网首页写「150 个专用工具、59 个数据库、105 个软件」。代码里实际是 224 条工具说明（其中 40 个在线数据库查询工具、3 个通用执行工具）、76 个本地数据湖文件、113 个软件（Python 79、R 12、命令行 22）；官网页面自带的工具清单正好 150 个。
- 「25 个领域」对应 `biomni/biorxiv_scripts/process_all_subjects.py` 里的 25 个 bioRxiv 学科，只用于离线挖掘；装进智能体的工具按 22 个模块组织。
- 检索增强规划在代码里是：每题开始把工具、数据湖、软件、know-how 四类清单编号列给同一个大模型，让它回编号，选中的条目写进系统提示词；没有向量检索。代码执行支持 Python、R（`#!R`）和 Bash（`#!BASH`）。

## 对我们的用处

- 做生物医学 Agent harness 时的直接基线：「资源清单 + 大模型按题挑资源 + 代码执行」这套结构，以及工具说明、数据湖、软件清单、know-how 四类资源的组织方式，是改进检索和上下文装配的起点。
- 官网数字和开源代码对不上（见上），引用规模数字时要写明口径和版本。

## BibTeX

```bibtex
@article{huang2026biomni,
  title={Autonomous biomedical research with an artificial intelligence agent},
  author={Huang, Kexin and Zhang, Serena and Wang, Hanchen and Qu, Yuanhao and Lu, Yingzhou and Li, Ryan and Roohani, Yusuf and Qiu, Lin and Cao, Shiyi and Li, Gavin and Zhang, Junze and Yin, Di and Wierenga, Rick and Kavi, Deniz and Liu, Sherry and She, Tianwei and Marwaha, Shruti and Carter, Jennefer N. and Zhou, Xin and Wheeler, Matthew T. and Bernstein, Jonathan A. and Wang, Mengdi and He, Peng and Zhou, Jingtian and Snyder, Michael P. and Cong, Le and Regev, Aviv and Leskovec, Jure},
  journal={Science},
  volume={393},
  number={6813},
  pages={eadz4351},
  year={2026},
  doi={10.1126/science.adz4351}
}
```

> 当前仅完成基础收录：读过官网 PDF（`biomni.stanford.edu/paper.pdf`，是正刊还是预印本版本未核实）第 1–7 页，开源代码逐文件读过；正刊全文未读（science.org 需登录）。
