# AgentSquare: Automatic LLM Agent Search in Modular Design Space

- **论文**: AgentSquare: Automatic LLM Agent Search in Modular Design Space
- **作者**: Yu Shang, Yu Li, Keyu Zhao, Likai Ma, Jiahe Liu, Fengli Xu, Yong Li
- **机构**: 清华大学（电子工程系、深圳国际研究生院）
- **发表**: ICLR 2025 Poster（arXiv v1 提交于 2024-10-08，v2 更新于 2025-02-27）
- **arXiv / DOI**: [arXiv:2410.06153](https://arxiv.org/abs/2410.06153)
- **代码**: [tsinghua-fib-lab/AgentSquare](https://github.com/tsinghua-fib-lab/AgentSquare)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2410.06153`）

针对手工设计智能体结构难以迁移到新任务的问题，AgentSquare 提出模块化智能体自动搜索问题（Modularized LLM Agent Search, MoLAS）：将各类既有 LLM 智能体统一抽象为具有标准化 I/O 接口的四大基础功能模块——规划（Planning）、推理（Reasoning）、工具使用（Tool Use）与记忆（Memory），在此模块化空间上结合模块演化（Module Evolution）与跨架构重组（Recombination）搜索最优组合，并引入基于上下文代理模型（in-context surrogate）的性能预测器以提前跳过低潜力候选，降低评估成本。跨越网页、具身、工具调用与博弈等 6 类基准测试，AgentSquare 相对已有最佳手工设计平均取得 `+17.2%` 性能提升。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，代表以统一模块化 I/O 接口连接「自动智能体架构搜索与模块重组」的早期代表工作。

## 对我们的用处

- 四大功能模块（Planning / Reasoning / Tool Use / Memory）与统一 I/O 接口规范，为多智能体编排中子模块解耦与可插拔抽象提供了清晰参考。
- 属于离线搜索任务级架构的早期基线（如 `MaAS`、`AFlow` 均与其对标），未解决运行期在线异构路由、执行报错退回与并发写隔离问题。

## BibTeX

```bibtex
@inproceedings{shang2025agentsquare,
  title={AgentSquare: Automatic LLM Agent Search in Modular Design Space},
  author={Shang, Yu and Li, Yu and Zhao, Keyu and Ma, Likai and Liu, Jiahe and Xu, Fengli and Li, Yong},
  booktitle={The Thirteenth International Conference on Learning Representations (ICLR)},
  year={2025},
  eprint={2410.06153},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
