# ClawLoop: Self-Improving Agents via Harness-Native Training Loop

| 元信息 | |
|---|---|
| **标题** | ClawLoop: Self-Improving Agents via Harness-Native Training Loop |
| **作者** | Hansi Yang, Linji Hao, Hongyan Hao, An Wang, Han Wu, Qi Gu, Xunliang Cai |
| **机构** | 美团等 |
| **发表** | arXiv 预印本（2026-10-09） |
| **arXiv** | [arXiv:2610.14118](https://arxiv.org/abs/2610.14118) |
| **代码 / 资源** | 原文摘要未列代码仓 |
| **类型** | Harness-Native 自改进训练闭环（权重演化） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-07 基于 arXiv 官方元数据与摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

针对 Harness Agent 后训练一次性、依赖外部教师与评测不回流的问题，提出无外部教师的 Harness-Native 训练闭环：**任务合成 → SFT/RL 训练 → rollout 诊断报告回流驱动下一轮任务合成**，在固定 Harness 下持续提升模型权重能力（Qwen3.6-27B 在 SkillsBench、Claw-Eval-Live、ClawGym-Bench 上持续提升）。

## 对我们的用处

- **Harness 内生训练闭环**：把 rollout 诊断直接喂回任务合成器，适合做无教师模型的 Agent 持续后训练对照。

## BibTeX

```bibtex
@article{yang2026clawloop,
  title={ClawLoop: Self-Improving Agents via Harness-Native Training Loop},
  author={Hansi Yang and Linji Hao and Hongyan Hao and An Wang and Han Wu and Qi Gu and Xunliang Cai},
  journal={arXiv preprint arXiv:2610.14118},
  year={2026},
  url={https://arxiv.org/abs/2610.14118}
}
```
