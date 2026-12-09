# $T^5$: Twin-Critic Training for Token-Level Thoughts in Reinforcement Mid-Training

- **论文**: $T^5$: Twin-Critic Training for Token-Level Thoughts in Reinforcement Mid-Training
- **作者**: Nan Qiao, Yebin Yang, Weinong Wang, Shuning Wang, Shangpin Peng 等（含 Yonglong Tian, Ju Ren）
- **机构**: Tencent Hunyuan / Tsinghua University
- **发表**: arXiv 预印本（2026-09-26）
- **arXiv / DOI**: [arXiv:2609.32791](https://arxiv.org/abs/2609.32791)
- **代码**: 暂未在 arXiv 摘要披露代码链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.32791`，见 [zotero/README.md](../../../zotero/README.md)）

腾讯混元多模态负责人田永龙（`Yonglong Tian`）与清华团队联合提出的强化中训练（Reinforcement Mid-Training）token 级信用分配方法 **$T^5$**（`2026-09`）。针对从无标注文本学习内部隐式思考时，现有 GRPO 类分组方法需在每个前缀反复采样耗时巨大的难题，团队揭示即使学习单条 rollout 评论家，训推不匹配与 PPO clipping 仍会阻碍公共偏移抵消并引发策略更新漂移。`$T^5$` 通过**双评论家（Twin-Critic）**在热身与留出校验后生成两组优势估计，借助带**信号保留约束的条件矩鞍点目标**学习动作相关混合权重（将各前缀平均优势拉回零同时防止信号被抹除），并跨文本位置共享信息而免去重复前缀采样。实测相对 SOTA 无评论家方法平均基准再提 **`+7.8%`**，并将平均训练步耗时最高降低 **`63.4%`**。

**与主题的关系**: 腾讯混元在「强化中训练（RL Mid-Training）」阶段的代表性算法创新，与 [Hunyuan-A13B](../%5BArxiv%202609.27284%20TR%5D%20Hunyuan-A13B%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) 的快/慢推理训练、以及 [Agent/Memory](../../../Agent/Memory/) 的隐式思维训练 [Coconut](../../../Agent/Memory/%5BICLR%202025%5D%20Coconut%20%28Meta%29%20%E2%9C%85%E2%AD%90/) 形成方法对照。

## 对我们的用处

- **单条轨迹做 Token 级强化中训练并提速 63.4%**：无需高昂分支 rollout 即可在预训练/中训练语料上教会模型何时生成高质量 token 级内部思考，极具性价比。

## BibTeX

```bibtex
@article{qiao2026t5,
  title={$T^5$: Twin-Critic Training for Token-Level Thoughts in Reinforcement Mid-Training},
  author={Qiao, Nan and Yang, Yebin and Wang, Weinong and others},
  journal={arXiv preprint arXiv:2609.32791},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
