# FunSearch: Mathematical Discoveries from Program Search with Large Language Models

- **论文**: Mathematical discoveries from program search with large language models
- **作者**: Bernardino Romera-Paredes, Mohammadamin Barekatain, Alexander Novikov, Matej Balog, M. Pawan Kumar, Emilien Dupont, Francisco J. R. Ruiz, Jordan Ellenberg, Pengming Wang, Omar Fawzi, Pushmeet Kohli, Alhussein Fawzi
- **机构**: **Google DeepMind**
- **发表**: Nature, Vol. 625, pp. 468–474 (2024)
- **arXiv / DOI**: [10.1038/s41586-023-06924-6](https://doi.org/10.1038/s41586-023-06924-6)
- **代码**: [google-deepmind/funsearch](https://github.com/google-deepmind/funsearch)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-doi 10.1038/s41586-023-06924-6`）

FunSearch 提出将预训练代码大模型与确定性自动评估器配对，在「函数空间」而非「答案空间」做演化搜索：每一轮从多岛屿程序库采样高分父代函数拼入提示词，由 LLM 生成变异代码并在沙盒中自动执行打分。该方法在组合数学 Cap Set 问题与在线装箱启发式上发现了超越人类已知纪录的新解，同时用机器验证天然过滤了大模型幻觉。

**与主题的关系**: 整个 LLM 驱动代码/算法演化谱系（AlphaEvolve、ShinkaEvolve 等）的奠基之作，定义了「多岛屿程序数据库 + LLM 变异器 + 确定性沙盒评估器」的三件套原语。

## 对我们的用处

- 岛屿种群（防早熟收敛）与「搜可执行函数而非直接猜结果」的范式，适合迁移到视觉 Token 压缩打分函数、调度启发式及可控策略函数的自动搜索。
- 启示我们在任何自进化实验里，首要工作是构造低噪声、可自动执行的沙盒 `evaluator.py`。

## BibTeX

```bibtex
@article{romeraparedes2024funsearch,
  title={Mathematical discoveries from program search with large language models},
  author={Romera-Paredes, Bernardino and Barekatain, Mohammadamin and Novikov, Alexander and Balog, Matej and Kumar, M. Pawan and Dupont, Emilien and Ruiz, Francisco J. R. and Ellenberg, Jordan and Wang, Pengming and Fawzi, Omar and Kohli, Pushmeet and Fawzi, Alhussein},
  journal={Nature},
  volume={625},
  number={7995},
  pages={468--474},
  year={2024},
  doi={10.1038/s41586-023-06924-6}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
