# Handoff Debt: The Rediscovery Cost When Coding Agents Take Over Interrupted Tasks

- **作者**　Dipesh KC, Anjila Budathoki
- **主要机构**　UT Knoxville
- **版本**　EMNLP 2026
- **原文**　[ACL Anthology](https://aclanthology.org/2026.emnlp-main.738/) · [DOI 10.18653/2026.emnlp-main.738](https://doi.org/10.18653/2026.emnlp-main.738) · [arXiv 2606.02875v2](https://arxiv.org/abs/2606.02875v2) · [PDF](https://arxiv.org/pdf/2606.02875v2)
- **资料**　[代码](https://github.com/anjilab/agent-handoff-debt) · [公开轨迹和检查点元数据](https://huggingface.co/datasets/kc-academy/handoff-debt)

作者把 75 个 SWE-bench Verified 问题变成 181 个中断点，分别让三个后继模型读取仅仓库、原始轨迹、摘要或结构化笔记。主实验有 2,172 次接手。相对只交仓库，带上下文的条件把事件数中位数降低 20%–59%，累计提示词用量降低 42%–63%，最终解题率随模型而变（表 1–3）。

**与主题的关系**　[Multi-Agent](../README.md) · 固定中断时刻的工作区，对比四种交接方式以及重复探索的代价。

## 对我们的用处

固定工作区才能单独估计交接内容的作用。按原始 issue 做配对，把接手成本、能力切换与最终补丁通过率分别记录。不同检查点可能来自同一问题。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。

## BibTeX

```bibtex
@inproceedings{kc-budathoki-2026-handoff,
    title = {Handoff Debt: The Rediscovery Cost When Coding Agents Take Over Interrupted Tasks},
    author = {KC, Dipesh  and
      Budathoki, Anjila},
    editor = {Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond},
    booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
    month = oct,
    year = {2026},
    address = {Budapest, Hungary},
    publisher = {Association for Computational Linguistics},
    url = {https://aclanthology.org/2026.emnlp-main.738/},
    doi = {10.18653/2026.emnlp-main.738},
    pages = {17110--17126},
    ISBN = {979-8-89176-459-0}
}
```
