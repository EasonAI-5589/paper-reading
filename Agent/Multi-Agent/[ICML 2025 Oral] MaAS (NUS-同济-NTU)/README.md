# MaAS: Multi-agent Architecture Search via Agentic Supernet

- **论文**: Multi-agent Architecture Search via Agentic Supernet
- **作者**: Guibin Zhang, Luyang Niu, Junfeng Fang, Kun Wang, Lei Bai, Xiang Wang
- **机构**: National University of Singapore、Tongji University、Nanyang Technological University、Shanghai AI Laboratory、USTC
- **发表**: ICML 2025 Oral（arXiv v1 提交于 2025-02-06，v2 更新于 2025-06-09）
- **arXiv / DOI**: [arXiv:2502.04180](https://arxiv.org/abs/2502.04180)
- **代码**: [bingreeky/MaAS](https://github.com/bingreeky/MaAS)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2502.04180`）

现有自动化 MAS 设计大多为整个数据集搜寻单一固定且开销高昂的静态工作流，无法按查询难度与子域特征动态分配计算资源。MaAS 借鉴 NAS 超网思想，首次提出优化 $L$ 层（默认 $L=4$）概率化连续架构分布——**Agentic Supernet**：针对每条查询 $q$，轻量级控制器依据 `MiniLM` 句子嵌入与累计得分阈值逐层采样定制化算子子图（内置 `Early-Exit` 早停算子避免简单题浪费计算），随后结合环境反馈与成本惩罚联合更新超网分布梯度与算子文本梯度（Textual Gradient）。在统一锁定 `gpt-4o-mini` 底座的 6 项基准上，MaAS 在 GSM8K/MATH/MultiArith/HumanEval/MBPP 取得 `83.59%` 均分（高于 `AFlow` 的 `82.25%`），在多工具多域 `GAIA` 上取得 `20.69%`（大幅超越 `AFlow` `8.00%` 与 `AgentSquare` `16.34%`）；在 MATH 基准上，训练成本仅 `$3.38 / 53 min`、推理成本仅 `$0.42 / 19 min`（相当于现有手工/自动 MAS 推理开销的 `6%–45%`），并验证了跨模型（`Qwen-2.5-72B`、`Llama-3.1-70B`）与跨数据集迁移能力。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，是将传统「数据集级单一架构搜索」升级为「Query-level 概率超网按需采样与成本约束联合优化」的代表作。

## 对我们的用处

- 完整拆分报告训练与推理阶段的 Prompt Token、Completion Token、美元花费与总墙钟耗时（Table 3），是质量—成本帕累托评测与统一账单对照的核心参考标杆。
- 其控制器仅在执行前基于静态查询文本做开环前馈采样，尚未依据执行过程中的中间报错进行步间重路由，且主实验固定单一同构模型，适合作为对比「开环 Query-level 采样 vs 闭环多轮动态路由」的强有力基线。

## BibTeX

```bibtex
@inproceedings{zhang2025maas,
  title={Multi-agent Architecture Search via Agentic Supernet},
  author={Zhang, Guibin and Niu, Luyang and Fang, Junfeng and Wang, Kun and Bai, Lei and Wang, Xiang},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  year={2025},
  eprint={2502.04180},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
