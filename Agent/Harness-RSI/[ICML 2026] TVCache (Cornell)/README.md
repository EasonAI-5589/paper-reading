# TVCache: A Tool-Value Cache for Post-Training LLM Agents

- **作者**　Abhishek Vijaya Kumar, Bhaskar Kataria, Byungsoo Oh, Emaad Manzoor, Rachee Singh
- **主要机构**　Cornell
- **版本**　ICML 2026, PMLR 306, 61539–61558
- **原文**　[PMLR](https://proceedings.mlr.press/v306/kumar26d.html) · [arXiv 2602.10986v1](https://arxiv.org/abs/2602.10986v1) · [预印本 PDF](https://arxiv.org/pdf/2602.10986v1)
- **资料**　[调用和等待的实现](https://github.com/TVCache/TVCache/blob/3a4f95a6582eea1e4b7e84a9f3a0c74eaa8fde02/tvcache/client/tvclient/tools/tool_call_executor.py#L113-L189)

在同一任务的多次采样中，相同指令可能因之前的操作不同而得到不同结果。TVCache 用工具调用图表示到达当前状态的路径。论文第 2–3 节讨论沙盒状态与可复用性，附录给出工具输出依赖状态和参数的前提。预印本标题中有 Stateful，PMLR 标题去掉了这个词。公开实现中，另一条采样若已在处理相同后缀，请求方会等待结果，测试结果也有缓存入口。

**与主题的关系**　[Harness-RSI](../README.md) · 以有状态的调用历史为键，在并行采样中共用工具和测试结果。

## 对我们的用处

比较命中率时记录历史是否相同、工具是否依赖外部状态、缓存查询与等待花费多少。把已完成的命中、等待中的合并与真正省去的执行次数分别统计。核对论文中的加速数据时，同时记录并行采样数和缓存查询开销。

> 基础收录。结论来自所列论文及公开材料，未独立重跑模型。

## BibTeX

```bibtex
@InProceedings{pmlr-v306-kumar26d,
  title = 	 {Tvcache: A Tool-Value Cache for Post-Training {LLM} Agents},
  author =       {Kumar, Abhishek Vijaya and Kataria, Bhaskar and Oh, Byungsoo and Manzoor, Emaad and Singh, Rachee},
  booktitle = 	 {Proceedings of the 43rd International Conference on Machine Learning},
  pages = 	 {61539--61558},
  year = 	 {2026},
  editor = 	 {Zhang, Tong and Dudik, Miroslav and Jaggi, Martin and Agarwal, Alekh and Li, Sharon and Schuurmans, Dale and Zhu, Jerry and Berkenkamp, Felix and Dong, Hanze and Bietti, Alberto},
  volume = 	 {306},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {06--11 Jul},
  publisher =    {PMLR},
  pdf = 	 {https://raw.githubusercontent.com/mlresearch/v306/main/assets/kumar26d/kumar26d.pdf},
  url = 	 {https://proceedings.mlr.press/v306/kumar26d.html},
}
```
