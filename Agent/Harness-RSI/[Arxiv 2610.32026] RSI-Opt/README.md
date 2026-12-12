# RSI-Opt: Recursive Self-Improvement Optimizer Agents For Model Training

| 元信息 | |
|---|---|
| **标题** | RSI-Opt: Recursive Self-Improvement Optimizer Agents For Model Training |
| **作者** | Binghang Lu, Yige Sun, Guang Lin |
| **机构** | Purdue University |
| **发表** | arXiv 预印本（2026-10-23） |
| **arXiv** | [arXiv:2610.32026](https://arxiv.org/abs/2610.32026) |
| **代码 / 资源** | 原文摘要未列代码仓 |
| **类型** | 自指元改进 / 训练优化器 Agent RSI |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-03 基于 arXiv 官方元数据与完整摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

构建面向神经网络训练动态调优的即插即用 RSI 优化器 Agent，跨轮演化四类资产：**Prompt、流程手册（playbook）、实测优化器代码库、决策节拍（decision cadence）**；元 Agent 依据历史训练证据改写策略并用归档池留种，甚至自主跑 CPU 代理实验验证。5 代演化中 `Opus 5.5` 原始汇总 $z$-score 从 `+10.48` 升至 `+14.33`，跨模型迁到 `GPT-5.5` 留出任务从 `-0.36` 升至 `+3.11`；在 Burgers PDE 上相对固定 Prompt 降均相对 $L_2$ 误差 `2.7×`（Opus 5.5）至 `8.8×`（GPT-6.1）。

## 对我们的用处

- **四件套经验载体组织**：把经验拆成 `Prompt + Playbook + 已测代码库 + 触发节拍` 四块并用低成本代理实验预筛，对模型训练与科研 Agent 调参极具参考价值。

## BibTeX

```bibtex
@article{lu2026rsi_opt,
  title={RSI-Opt: Recursive Self-Improvement Optimizer Agents For Model Training},
  author={Binghang Lu and Yige Sun and Guang Lin},
  journal={arXiv preprint arXiv:2610.32026},
  year={2026},
  url={https://arxiv.org/abs/2610.32026}
}
```
