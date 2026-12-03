# Self-Evolving Coding Agents via Harness-Policy Optimization

| 元信息 | |
|---|---|
| **标题** | Self-Evolving Coding Agents via Harness-Policy Optimization |
| **作者** | Zhepei Wei, Wenlin Yao, Baolin Peng, Danqing Wang, Qianhui Wu, Hao Cheng, Yu Meng, Jianfeng Gao |
| **发表** | arXiv 预印本（2026-10-16；Microsoft Research / UVA） |
| **arXiv** | [arXiv:2610.22791](https://arxiv.org/abs/2610.22791) |
| **代码 / 资源** | 原文摘要未列代码仓 |
| **类型** | Harness × 策略交替 RL 共演化（H-step / P-step） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-03 基于 arXiv 官方元数据与完整摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

微软研究院等提出 **Self-HPO**：以正在演化的策略模型自身作为 Harness 提案者，交替执行 **H-step**（当前策略分析自身失败并提出新 Harness 候选）与 **P-step**（在选中 Harness 下用 RL 更新策略权重），并把训练中暴露的难题作为下一轮 Harness 搜索集。在三个编码基准上将 `Qwen3.5-35B-A3B` 平均解决率从 **`57.8% → 64.8%`** 且 OOD 泛化；拆解表明联合增益**大于**单改 Harness 与单训权重之和，且同时扩大 `Pass@1` 与 `Pass@k` 前沿。

## 对我们的用处

- **交互式难题回流机制**：用 RL 训练期自动暴露的难样本动态喂给下一轮 Harness 搜索，比静态写死搜索集更贴合策略演进中的真实短板。

## BibTeX

```bibtex
@article{wei2026self_hpo,
  title={Self-Evolving Coding Agents via Harness-Policy Optimization},
  author={Zhepei Wei and Wenlin Yao and Baolin Peng and Danqing Wang and Qianhui Wu and Hao Cheng and Yu Meng and Jianfeng Gao},
  journal={arXiv preprint arXiv:2610.22791},
  year={2026},
  url={https://arxiv.org/abs/2610.22791}
}
```
