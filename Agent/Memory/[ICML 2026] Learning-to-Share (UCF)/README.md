# Learning to Share: Selective Memory for Efficient Parallel Agentic Systems

- **作者**　Joseph Fioresi, Parth Parag Kulkarni, Ashmal Vayani, Song Wang, Mubarak Shah
- **主要机构**　UCF
- **版本**　ICML 2026, PMLR 306, 31146–31160
- **原文**　[PMLR](https://proceedings.mlr.press/v306/fioresi26a.html) · [arXiv 2602.05965v2](https://arxiv.org/abs/2602.05965v2) · [预印本 PDF](https://arxiv.org/pdf/2602.05965v2)

并行团队获得相同的研究目标。论文第 3.2 节训练一个写入控制器，决定哪些中间结果供其他团队使用。第 4 节比较全部写入、由语言模型判断等变体。作者也指出记忆删除和修订没有纳入决策。

**与主题的关系**　[Memory](../README.md) · 学习选择哪些中间结果应写入跨团队共享记忆。

## 对我们的用处

区分是否写入、其他团队是否读取、读取时内容是否仍成立。分别控制记忆容量、信息是否重复以及旧记录所依赖的环境能否改变。

> 基础收录。结论来自所列论文及公开材料，未独立重跑模型。

## BibTeX

```bibtex
@InProceedings{pmlr-v306-fioresi26a,
  title = 	 {Learning to Share: Selective Memory for Efficient Parallel Agentic Systems},
  author =       {Fioresi, Joseph and Kulkarni, Parth Parag and Vayani, Ashmal and Wang, Song and Shah, Mubarak},
  booktitle = 	 {Proceedings of the 43rd International Conference on Machine Learning},
  pages = 	 {31146--31160},
  year = 	 {2026},
  editor = 	 {Zhang, Tong and Dudik, Miroslav and Jaggi, Martin and Agarwal, Alekh and Li, Sharon and Schuurmans, Dale and Zhu, Jerry and Berkenkamp, Felix and Dong, Hanze and Bietti, Alberto},
  volume = 	 {306},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {06--11 Jul},
  publisher =    {PMLR},
  pdf = 	 {https://raw.githubusercontent.com/mlresearch/v306/main/assets/fioresi26a/fioresi26a.pdf},
  url = 	 {https://proceedings.mlr.press/v306/fioresi26a.html},
}
```
