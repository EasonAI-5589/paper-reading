# MASS: Recursive Self-Improvement through Multi-Agent Self-Supervision

- **论文**: Recursive Self-Improvement through Multi-Agent Self-Supervision
- **作者**: Hyunin Lee, Jinglue Xu, Jeffrey Seely, Donghyun Lee, Somayeh Sojoudi, Matei Zaharia, Yujin Tang
- **机构**: UC Berkeley、Sakana AI
- **发表**: arXiv 预印本（2026-10-08）
- **arXiv / DOI**: [arXiv:2610.12176](https://arxiv.org/abs/2610.12176)
- **代码**: [SakanaAI/mass](https://github.com/SakanaAI/mass)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.12176`）

针对开放式研究等缺乏外部真值验证器的任务，单个同质模型往往难以有效批判和改进自身复杂推理。MASS 提出在「多智能体工作流演化搜索」与「自生成高分轨迹有监督微调（SFT）」之间交替自举的 RSI 框架：先由冻结基座演化受结构护栏约束的计算图式多智能体编排（发现角色分工与信息路由），再筛选高质量多智能体轨迹回训模型，使更新后的模型在下一轮同时担任更强的求解器、优化器与评估器。在 Qwen3.6-27B 上跑两轮 MASS 后，四个公开开放基准的单位输出 Token 性能提升 1.2–1.6 倍，且多智能体轨迹的训练效率优于 1.4 倍 Token 量的单智能体轨迹。

**与主题的关系**: 连接「L3 多智能体工作流演化」与「L1 参数权重内化」的代表作，是 `RHI` 提出模型—Harness 协同进化闭环后的完整实现。

## 对我们的用处

- 展示了在中等规模开源模型（27B 级）上把复杂多智能体协作与委派行为内化进权重的可行路径，摆脱冗长编排提示词税。
- 其结构护栏约束的计算图工作流搜索思路，适合作为多智能体编排演化基线。

## BibTeX

```bibtex
@article{lee2026mass,
  title={Recursive Self-Improvement through Multi-Agent Self-Supervision},
  author={Lee, Hyunin and Xu, Jinglue and Seely, Jeffrey and Lee, Donghyun and Sojoudi, Somayeh and Zaharia, Matei and Tang, Yujin},
  journal={arXiv preprint arXiv:2610.12176},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
