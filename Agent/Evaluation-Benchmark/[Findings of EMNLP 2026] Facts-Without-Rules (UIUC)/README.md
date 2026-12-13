# Facts Without Rules: Boundary Metadata Collapse in Multi-Agent LLM Handoffs

- **作者**　Yian Wang, Agam Goyal, Eshwar Chandrasekharan, Hari Sundaram
- **主要机构**　UIUC
- **版本**　Findings of EMNLP 2026
- **原文**　[ACL Anthology](https://aclanthology.org/2026.findings-emnlp.422/) · [DOI 10.18653/2026.findings-emnlp.422](https://doi.org/10.18653/2026.findings-emnlp.422)

论文比较多种交接材料和压缩预算下事实与使用边界的保留程度。在 25 词约束下，事实仍可能保留得很好，相关边界却已经丢失。单独衡量事实覆盖无法定位这种错误。

**与主题的关系**　[Evaluation-Benchmark](../README.md) · 分别测量事实内容与约束其使用范围的元数据能否共同保留。

## 对我们的用处

把每条关键事实与适用对象、范围或前提作为一个评测单元。对齐预算后同时报告内容覆盖、边界覆盖和实际行为。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。

## BibTeX

```bibtex
@inproceedings{wang-etal-2026-facts,
    title = {Facts Without Rules: Boundary Metadata Collapse in Multi-Agent {LLM} Handoffs},
    author = {Wang, Yian  and
      Goyal, Agam  and
      Chandrasekharan, Eshwar  and
      Sundaram, Hari},
    editor = {Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond},
    booktitle = {Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2026},
    month = oct,
    year = {2026},
    address = {Budapest, Hungary},
    publisher = {Association for Computational Linguistics},
    url = {https://aclanthology.org/2026.findings-emnlp.422/},
    doi = {10.18653/2026.findings-emnlp.422},
    pages = {8877--8899},
    ISBN = {979-8-89176-462-0}
}
```
