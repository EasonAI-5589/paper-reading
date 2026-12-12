# FrogNano: Training a 4B Coding Agent via Online Task Synthesis

| 元信息 | |
|---|---|
| **标题** | FrogNano: Training a 4B Coding Agent via Online Task Synthesis |
| **作者** | Minseon Kim, Zhengyan Shi, Emiliano Penaloza, Christopher Cui, Roger Creus Castanyer, Maryam Hashemzadeh, Isadora White, Jonathan Light, Jeonghye Kim, Matheus Pereira, Darya Moldavskaya, Chinmay Singh, Fabio Vera, Baolin Peng, Xingdi Yuan, Marc-Alexandre Côté, Alessandro Sordoni |
| **机构** | Microsoft Research Montréal |
| **发表** | arXiv 预印本（2026-09-07） |
| **arXiv** | [arXiv:2609.07925](https://arxiv.org/abs/2609.07925) |
| **代码 / 资源** | 原文摘要未列代码仓 |
| **类型** | 在线任务合成 + 小模型 Coding Agent RL |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-07 基于 arXiv 官方元数据与摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

针对静态任务过滤跟不上策略能力演化的问题，提出面向小参数 Coding Agent 的**在线任务合成流水线**：利用当前 checkpoint 的 rollout 实时校准合成任务难度，在约 1,500 个 SWE 环境中将任务生成与 DPPO RL 交替迭代 5 轮，不蒸馏大模型即可将 Qwen3.5-4B 在 SWE-bench Verified 上从 `39.4%` 提升至 `61.5%`。

## 对我们的用处

- **小模型在线课程合成**：验证了不靠大模型蒸馏、仅靠当前策略 rollout 校准难度就能大幅拉升 4B Coding Agent。

## BibTeX

```bibtex
@article{kim2026frognano,
  title={FrogNano: Training a 4B Coding Agent via Online Task Synthesis},
  author={Minseon Kim and Zhengyan Shi and Emiliano Penaloza and Christopher Cui and Roger Creus Castanyer and Maryam Hashemzadeh and Isadora White and Jonathan Light and Jeonghye Kim and Matheus Pereira and Darya Moldavskaya and Chinmay Singh and Fabio Vera and Baolin Peng and Xingdi Yuan and Marc-Alexandre Côté and Alessandro Sordoni},
  journal={arXiv preprint arXiv:2609.07925},
  year={2026},
  url={https://arxiv.org/abs/2609.07925}
}
```
