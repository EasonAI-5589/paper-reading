# CoEvo-RSI: When Harnesses Evolve, Which Models Should Follow?

| 元信息 | |
|---|---|
| **标题** | CoEvo-RSI: When Harnesses Evolve, Which Models Should Follow? |
| **作者** | Jiaqi Su, Guibin Zhang, Jie-Jing Shao, Cong Pang, Tiankuo Yao, Ivor Tsang, Haiyan Yin, Shuicheng Yan |
| **发表** | arXiv 预印本（2026-10-18；NUS / A*STAR 等） |
| **arXiv** | [arXiv:2610.25078](https://arxiv.org/abs/2610.25078) |
| **代码 / 资源** | 原文摘要未列代码仓 |
| **类型** | 模型 × Harness 双向历史继承共演化 |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-03 基于 arXiv 官方元数据与完整摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

直击模型-Harness 共演化中的 **脑-身错配（brain-body mismatch）**：演化后的 Harness（身）要求模型（脑）没学过的行为，或束缚了模型已具备的能力。**CoEvo-RSI** 引入共享演化归档与双向历史继承——元 Agent 根据执行反馈，同步协调「从历史设计演进 Harness」与「选择/合并模型 checkpoint 并在选中 Harness 下微调」。仅用自身拒绝采样轨迹做 SFT，就让 `Qwen3.5-9B` 在多智能体失败归因（TraceElephant 超 `DeepSeek-V4-Pro` **`+14.16`**）与智能家居（HomeBench VM 超 `GLM-5.3` **`+4.90`**）上抗衡超大闭源模型。

## 对我们的用处

- **解决脑-身错配的新抓手**：不止单向「顺着最新权重改 Harness」，还把「历史 checkpoint 挑选/模型合并」纳入演化动作空间，用轻量 SFT 即可显著抬升小模型上限。

## BibTeX

```bibtex
@article{su2026coevo_rsi,
  title={CoEvo-RSI: When Harnesses Evolve, Which Models Should Follow?},
  author={Jiaqi Su and Guibin Zhang and Jie-Jing Shao and Cong Pang and Tiankuo Yao and Ivor Tsang and Haiyan Yin and Shuicheng Yan},
  journal={arXiv preprint arXiv:2610.25078},
  year={2026},
  url={https://arxiv.org/abs/2610.25078}
}
```
