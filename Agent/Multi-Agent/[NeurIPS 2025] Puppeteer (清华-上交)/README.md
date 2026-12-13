# Puppeteer: Multi-Agent Collaboration via Evolving Orchestration

- **论文**: Multi-Agent Collaboration via Evolving Orchestration
- **作者**: Yufan Dang, Chen Qian, Xueheng Luo, Jingru Fan, Zihao Xie, Ruijie Shi, Weize Chen, Cheng Yang, Xiaoyin Che, Ye Tian, Xuantang Xiong, Lei Han, Zhiyuan Liu, Maosong Sun
- **机构**: Tsinghua University、Shanghai Jiao Tong University、BUPT、Siemens、Tencent Robotics X
- **发表**: NeurIPS 2025（Poster；arXiv v1 提交于 2025-05-26，v2 更新于 2025-10-21）
- **arXiv / DOI**: [arXiv:2505.19591](https://arxiv.org/abs/2505.19591) · DOI: `10.52202/085713-5502`
- **代码**: [OpenBMB/ChatDev (branch: `puppeteer`)](https://github.com/OpenBMB/ChatDev/tree/puppeteer)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2505.19591`）

针对静态拓扑难以适应多变任务复杂度并随规模放大带来高额协调冗余的问题，本文提出「提线木偶（Puppeteer）」式中心化演化编排范式：将每个候选 Agent 定义为「底座模型 × 推理模式 × 工具集」三元组 $a=(m, r, t)$，把隐式有向协作图展开为偏序动作序列，由中心策略网络依据实时累积系统状态 $S_t$ 逐轮选择一个 Agent 执行（或触发 `Terminator` 提前终止）。编排器使用 REINFORCE 在 `8×A800` 上训练 2–6 小时，将终局正确率/质量奖励与对数步长成本惩罚相结合，在演化中动态抑制冗余路径并自发涌现出紧凑的循环验证结构。在 `Mimas`（3B–14B 小模型池）与 `Titan`（72B–405B 与闭源大模型池）两个异构子空间下的 `GSM-Hard`、`MMLU-Pro`、`SRDD` 与 `CommonGen-Hard` 四项任务中，演化后均分分别达到 `0.6324` 与 `0.7731`（领先 `AFlow` 的 `0.5364` 与 `0.6899`），并伴随训练期内单题平均 Token 消耗下降。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，代表「基于 REINFORCE 的中心化逐轮序列化动态路由与早停演化」范式。

## 对我们的用处

- 「隐式协作图折叠为偏序序列化决策 + `Terminator` 早停惩罚」设计非常简洁，为多轮任务中的轮次止损与精简循环协同提供了可借鉴的基线思路。
- 作者在局限性中坦承其仅依赖终局稀疏标量奖励、缺乏中间步报错反馈与父子上下文过滤，且全局状态直接累加传入决策层——这恰好指明了结合真实沙盒中间反馈、上下文隔离投影与跨轮退回机制的改进空间。

## BibTeX

```bibtex
@inproceedings{dang2025puppeteer,
  title={Multi-Agent Collaboration via Evolving Orchestration},
  author={Dang, Yufan and Qian, Chen and Luo, Xueheng and Fan, Jingru and Xie, Zihao and Shi, Ruijie and Chen, Weize and Yang, Cheng and Che, Xiaoyin and Tian, Ye and Xiong, Xuantang and Han, Lei and Liu, Zhiyuan and Sun, Maosong},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={38},
  year={2025},
  doi={10.52202/085713-5502},
  eprint={2505.19591},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
