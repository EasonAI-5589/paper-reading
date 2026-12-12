# MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent

- **论文**: MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent
- **作者**: Hongli Yu, Tinghong Chen, Jiangtao Feng, Jiangjie Chen, Weinan Dai, Qiying Yu, Ya-Qin Zhang, Wei-Ying Ma, Jingjing Liu, Mingxuan Wang, Hao Zhou
- **机构**: **ByteDance Seed** × 清华大学智能产业研究院（Tsinghua AIR / SIA-Lab）
- **发表**: **ICLR 2026 Oral**（arXiv v1 2025-07-03，v2 2026-07-29）
- **arXiv / DOI**: [arXiv:2507.02259](https://arxiv.org/abs/2507.02259)
- **项目 / 代码**: [memagent-sialab.github.io](https://memagent-sialab.github.io/) · [BytedTsinghua-SIA/MemAgent](https://github.com/BytedTsinghua-SIA/MemAgent)
- **Zotero**: 待补录（本机 Zotero 未启动，启动后 `zot.py add-arxiv 2507.02259`，见 [zotero/README.md](../../../zotero/README.md)）

传统长上下文方案要么在注意力层做长度外推与稀疏近似，要么依赖外部检索而缺少端到端任务目标优化，在超长文档外推时仍受限于计算复杂度与精度衰减。ByteDance Seed 与清华 AIR 联合团队将长文本处理重塑为**端到端可训的 Agent 工作流（MemAgent）**：将任意长文档切分为固定块流式读入，维护一个**固定长度的工作记忆槽位并采用覆写更新策略（overwrite strategy）**，以严格的 $O(N)$ 线性复杂度、恒定窗口开销读取超长输入；训练期进一步扩展 **DAPO** 算法为多独立上下文对话生成（independent-context multi-conversation RL），让模型端到端学会在受限记忆槽内保留决定答案的关键事实并丢弃冗余。实验证明，仅在 **32K** 长度上用 **8K 上下文窗口**训练的模型，可直接线性外推至 **3.5M tokens** QA 任务且性能衰减 **< 5%**，并在 **512K RULER** 测试中取得 **95%+** 的准确率。

**与主题的关系**: 归属 [Agent/Memory](../) 第 1 节「外置与架构记忆」（与字节同门的 [Context-Folding](../../Harness-RSI/%5BArxiv%202510.11967%5D%20Context-Folding%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) 共同代表吴永辉旗下 **ByteDance Seed** 用端到端 RL 训“有界上下文状态管理”的双支柱，且已被本仓精读作 [Mem-T](../%5BArxiv%202601.23014%5D%20Mem-T%20%28%E5%8C%97%E5%A4%A7-NUS-NTU%29%20%E2%9C%85/) 和综述 [Memory in the Age of AI Agents](../%5BArxiv%202512.13564%5D%20Memory%20in%20the%20Age%20of%20AI%20Agents%20%28NUS-%E4%BA%BA%E5%A4%A7-%E5%A4%8D%E6%97%A6%29%20%E2%9C%85/) 列为核心基线）。

## 对我们的用处

- **「固定槽位覆写 + 独立上下文多轮 DAPO」打破超长轨迹窗口爆炸**：处理百万字级文献库或超长实验日志时，相比让上下文无限增长或单纯截断，定长结构化记忆覆写配合分段 RL 训练能在常数显存预算下把信息保留外推两个数量级。
- **明确了工作记忆（Working Memory RL）与事实/技能记忆的分工边界**：`MemAgent` 专攻单任务超长流式信息的定长状态压缩，适合与跨任务长期记忆库（如 `MemEvolve`、`Hy-Memory`）上下分层叠加使用。

## BibTeX

```bibtex
@inproceedings{yu2026memagent,
  title={MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent},
  author={Yu, Hongli and Chen, Tinghong and Feng, Jiangtao and Chen, Jiangjie and Dai, Weinan and Yu, Qiying and Zhang, Ya-Qin and Ma, Wei-Ying and Liu, Jingjing and Wang, Mingxuan and Zhou, Hao},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
