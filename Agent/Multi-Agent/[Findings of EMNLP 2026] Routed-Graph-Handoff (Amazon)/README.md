# Routed Graph Handoff: Adaptive Format Selection for Multi-Agent LLM Delegation

- **作者**　Pratyay Banerjee, Ankit Chadha
- **主要机构**　Amazon
- **版本**　Findings of EMNLP 2026
- **原文**　[ACL Anthology](https://aclanthology.org/2026.findings-emnlp.2008/) · [DOI 10.18653/2026.findings-emnlp.2008](https://doi.org/10.18653/2026.findings-emnlp.2008) · [arXiv 2608.25277v1](https://arxiv.org/abs/2608.25277v1) · [PDF](https://arxiv.org/pdf/2608.25277v1)

轻量路由器选择用自然语言还是带依赖关系的图来传递子任务。表 1 中 AppWorld 的纯图条件为 37.1%，纯自然语言与路由策略均为 51.7%。任务排序约束和执行器怎样解释图都会影响结果。

**与主题的关系**　[Multi-Agent](../README.md) · 按派发选择自然语言或类型化依赖图。

## 对我们的用处

把统一结构化、统一自然语言、按任务切换三个条件放到同一个执行器上。把格式选择那次调用也记入总账，按任务类型报告退化。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。

## BibTeX

```bibtex
@inproceedings{banerjee-chadha-2026-routed,
    title = {Routed Graph Handoff: Adaptive Format Selection for Multi-Agent {LLM} Delegation},
    author = {Banerjee, Pratyay  and
      Chadha, Ankit},
    editor = {Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond},
    booktitle = {Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2026},
    month = oct,
    year = {2026},
    address = {Budapest, Hungary},
    publisher = {Association for Computational Linguistics},
    url = {https://aclanthology.org/2026.findings-emnlp.2008/},
    doi = {10.18653/2026.findings-emnlp.2008},
    pages = {42756--42765},
    ISBN = {979-8-89176-462-0}
}
```
