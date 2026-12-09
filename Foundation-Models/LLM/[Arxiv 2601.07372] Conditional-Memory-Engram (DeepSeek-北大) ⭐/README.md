# Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models

- **论文**: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models
- **作者**: Xin Cheng, Rui Tian, Wangding Zeng, Damai Dai, Qinyu Chen 等（含 Dongyan Zhao, Wenfeng Liang）
- **机构**: DeepSeek / Peking University
- **发表**: arXiv 预印本（2026-01-12）
- **arXiv / DOI**: [arXiv:2601.07372](https://arxiv.org/abs/2601.07372)
- **代码**: 暂未在 arXiv 摘要披露代码链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2601.07372`，见 [zotero/README.md](../../../zotero/README.md)）

DeepSeek 与北大团队于 `2026-01` 提出的除 MoE（条件计算）之外的第二条稀疏轴——**条件记忆（Conditional Memory）**及其模块实现 **Engram**。团队指出标准 Transformer 缺乏原生知识查表原语，只能靠昂贵前向计算低效模拟静态检索；为此将经典 $N$-gram 嵌入升级为可扩展 **$O(1)$ 查表模块 `Engram`**，并发现 MoE 与静态记忆配比间的 **U 型缩放律（U-shaped scaling law）**。在严格等参数、等 FLOPs 条件下将 `Engram` 扩至 **27B 参数**：不仅知识检索提分（MMLU `+3.4`、CMMLU `+4.0`），通用推理与代码数学涨幅更大（BBH `+5.0`、ARC-C `+3.7`、HumanEval `+3.0`、MATH `+2.4`），长上下文 Multi-Query NIAH 从 `84.2` 跃升至 **`97.0`**——机制分析表明 `Engram` 把浅层从静态重构中解放出来、等效加深了计算网络并腾出注意力容量，且凭借确定性寻址可直接从主机内存运行时预取，几乎零 GPU 显存开销。

**与主题的关系**: 与阿里 [Qwen3.8-Next Architecture](../%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 中 51B 主机内存 n-gram 嵌入表设计异曲同工，也是 [Titans](../../../Agent/Memory/%5BArxiv%202501.00663%5D%20Titans%20%28Google%29%20%E2%9C%85%E2%AD%90/) / [Cortex](../../../Agent/Memory/%5BArxiv%202610.20399%20TR%5D%20Cortex%20%28%E5%AD%97%E8%8A%82Seed-%E6%B5%99%E5%A4%A7%29%20%E2%AD%90/) 等参数化记忆体系在「预训练静态稀疏记忆轴」方向的重要参照。

## 对我们的用处

- **把「死知识/局部模式」从计算图剥离到 Host Memory O(1) 查表**：等效免费加深推理深度并释放长上下文注意力预算，给 Agent 底座参数效率与长文检索带来直接架构启发。

## BibTeX

```bibtex
@article{cheng2026engram,
  title={Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models},
  author={Cheng, Xin and Tian, Rui and Zeng, Wangding and Dai, Damai and others},
  journal={arXiv preprint arXiv:2601.07372},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
