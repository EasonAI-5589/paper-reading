# Rethinking the Evaluation of Harness Evolution for Agents

- **论文**: Rethinking the Evaluation of Harness Evolution for Agents
- **作者**: Yike Wang, Huaisheng Zhu, Zhengyu Hu, Yige Yuan, Zhengyu Chen, Shakti Senthil, Hannaneh Hajishirzi, Yulia Tsvetkov, Noah A. Smith, Pradeep Dasigi, Teng Xiao
- **机构**: University of Washington (UW) · Allen Institute for AI (AI2) 等
- **发表**: arXiv 预印本（v1 2026-07-14，v4 2026-10-05）
- **arXiv / DOI**: [arXiv:2607.12227](https://arxiv.org/abs/2607.12227)
- **代码**: 待核实官方仓库链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.12227`）

该文直指 Harness 自进化领域的两大评测漏洞：其一是不与同等算力预算的简单任务级搜索（如同一 Harness 并行多次采样 Parallel Sampling）做公平对比；其二是在同一基准上既用验证信号搜索、又在同一基准上报分导致严重过拟合。作者将 Terminal-Bench 2.1 严格拆分为训练 45 题、验证 10 题与封存测试 34 题后发现，代表性 Harness 进化方法在独立测试集上三个模型相对基线仅 +1.2 / 0 / -1.4 个百分点（平均净增为 0），而在无单元测试反馈时简单的 Parallel Sampling 反而最稳（68.2 → 72.3）；但在 ARC-AGI-3 等长程环境里进化仍展现正收益。

**与主题的关系**: 自进化有效性检验（祛魅与方法论审计）的关键代表作，直接确立了「等预算基线 + 严格训练/验证/测试三切分」的评测底线。

## 对我们的用处

- 提醒我们任何自进化/演化实验都必须加入**同等 Token/算力预算的简单 Best-of-k / Parallel Sampling 基线**，并在真正封存的测试题上报分，避免把“多跑几遍的算力红利”误当成“进化算法收益”。

## BibTeX

```bibtex
@article{wang2026rethinking,
  title={Rethinking the Evaluation of Harness Evolution for Agents},
  author={Wang, Yike and Zhu, Huaisheng and Hu, Zhengyu and Yuan, Yige and Chen, Zhengyu and Senthil, Shakti and Hajishirzi, Hannaneh and Tsvetkov, Yulia and Smith, Noah A. and Dasigi, Pradeep and Xiao, Teng},
  journal={arXiv preprint arXiv:2607.12227},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
