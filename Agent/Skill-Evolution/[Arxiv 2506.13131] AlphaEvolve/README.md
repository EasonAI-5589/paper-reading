# AlphaEvolve: A Coding Agent for Scientific and Algorithmic Discovery

- **论文**: AlphaEvolve: A coding agent for scientific and algorithmic discovery
- **作者**: Alexander Novikov, Ngân Vũ, Marvin Eisenberger, Emilien Dupont, Po-Sen Huang, Adam Zsolt Wagner, Sergey Shirobokov, Borislav Kozlovskii, Francisco J. R. Ruiz, Abbas Mehrabian, M. Pawan Kumar, Abigail See, Swarat Chaudhuri, George Holland, Alex Davies, Sebastian Nowozin, Pushmeet Kohli, Matej Balog
- **发表**: arXiv 预印本 (2025-06-16，Google DeepMind 技术白皮书)
- **arXiv / DOI**: [arXiv:2506.13131](https://arxiv.org/abs/2506.13131)
- **代码**: 官方未开源核心服务（已上线 Google Cloud / Gemini Enterprise）；主流开源复现见 [algorithmicsuperintelligence/openevolve](https://github.com/algorithmicsuperintelligence/openevolve)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2506.13131`）

AlphaEvolve 将 FunSearch 从「单函数搜索」升级为「完整多文件代码库演化」：通过 diff 块改写源码、大小模型混编采样（快模型高频广搜 + 强推理模型关键跃迁）、MAP-Elites 多维特征归档库以及三级级联自动评估（快筛淘汰低质候选后再跑重评测），在矩阵乘法（刷新 Strassen 56 年纪录）、组合数学开放问题，以及谷歌自身的数据中心调度、TPU 电路与内核优化中取得可验证落地收益。

**与主题的关系**: 工业级代码演化与工程级 RSI 的标杆蓝图，后续 `OpenEvolve`、`ShinkaEvolve`、`CodeEvolve`、`DeepEvolve` 均以它为直接参照或改进对象。

## 对我们的用处

- **大小模型混编（8:2 成本结构）+ 级联评估（Cascade）**是有限 Token 预算跑代码进化最核心的省钱手段，可直接套用到推理加速、多模态压缩策略与实验脚手架搜索。
- 明确了代码演化生效的边界：高度依赖快速、客观、抗作弊的机器评估器，对无自动评分器的任务不能直接硬套。

## BibTeX

```bibtex
@article{novikov2025alphaevolve,
  title={AlphaEvolve: A coding agent for scientific and algorithmic discovery},
  author={Novikov, Alexander and V{\~u}, Ng{\^a}n and Eisenberger, Marvin and Dupont, Emilien and Huang, Po-Sen and Wagner, Adam Zsolt and Shirobokov, Sergey and Kozlovskii, Borislav and Ruiz, Francisco J. R. and Mehrabian, Abbas and Kumar, M. Pawan and See, Abigail and Chaudhuri, Swarat and Holland, George and Davies, Alex and Nowozin, Sebastian and Kohli, Pushmeet and Balog, Matej},
  journal={arXiv preprint arXiv:2506.13131},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
