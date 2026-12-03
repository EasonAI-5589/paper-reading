# ShinkaEvolve: Towards Open-Ended and Sample-Efficient Program Evolution

- **论文**: ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution
- **作者**: Robert Tjarko Lange, Yuki Imajuku, Edoardo Cetin
- **发表**: ICLR 2026（arXiv 2025-09-17，Sakana AI）
- **arXiv / DOI**: [arXiv:2509.19349](https://arxiv.org/abs/2509.19349)
- **代码**: [SakanaAI/ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2509.19349`）

ShinkaEvolve 直击 AlphaEvolve 类框架「样本效率低、动辄需要数千次昂贵 LLM 采样」的瓶颈，提出面向开放式程序演化的高样本效率框架：通过带新颖度过滤的拒绝采样、自适应父代选择与多岛屿交叉、以及动态多模型 Bandit 调度，把在圆堆叠、竞赛编程、LLM 训练损失函数设计等任务上达到 SOTA 所需的评估次数大幅压缩，并提供开箱即用的开源代码与演化谱系可视化 WebUI。

**与主题的关系**: 在有限 API 预算下最值得个人研究者直接复现和二次开发的开源 AlphaEvolve 升级版。

## 对我们的用处

- 其 **Bandit 动态选模型（自动权衡快慢模型性价比）+ 新颖度拒绝采样（少跑重复废变异）**非常适合中等 Token 预算下的科研算子、Loss/奖励函数与算法自动搜索。
- 官方开源仓库配套 WebUI 与 CLI，可直接作为我们搭建轻量自进化实验的底座框架。

## BibTeX

```bibtex
@inproceedings{lange2026shinkaevolve,
  title={ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution},
  author={Lange, Robert Tjarko and Imajuku, Yuki and Cetin, Edoardo},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026},
  eprint={2509.19349},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
