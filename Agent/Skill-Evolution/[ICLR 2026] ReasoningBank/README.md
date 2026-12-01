# ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory

- **论文**: ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory
- **作者**: Siru Ouyang, Jun Yan, I-Hung Hsu, Yanfei Chen, Ke Jiang, Zifeng Wang, Rujun Han, Long T. Le, Samira Daruki, Xiangru Tang, Vishy Tirumalashetty, George Lee, Mahsan Rofouei, Hangfei Lin, Jiawei Han, Chen-Yu Lee, Tomas Pfister
- **发表**: ICLR 2026（arXiv v1 2025-09-29，v2 2026-03-16，Google Cloud AI Research 等）
- **arXiv / DOI**: [arXiv:2509.25140](https://arxiv.org/abs/2509.25140)
- **代码**: [google-research/reasoning-bank](https://github.com/google-research/reasoning-bank)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2509.25140`）

ReasoningBank 面向测试题流上的在线自进化，让 Agent 在每道题结束后通过自评判断成败（无需标准答案），分别从成功与失败轨迹中提炼最多 3 条去具体化、可迁移的通用策略记忆追加进记忆库；做下一题时按题目向量相似度检索最相近的旧题记忆拼入系统提示词。它在 WebArena（684 题）上较无记忆基线提升 4.6–8.3 个百分点且减少步数，在 SWE-bench Verified 上提升 3.4–4.6 个百分点；其对照设计（固定检索与合并方式，只更换所存经验形式）清晰对比了无记忆、原始成功轨迹（Synapse）、成功流程（AWM）与成败策略记忆。

**与主题的关系**: 经验记忆自进化路线的代表作，也是评估「只更换经验载体、固定检索框架」的重要对照基准。

## 对我们的用处

- 「同检索、同合并、只换存什么经验形式」的对照实验范式可直接迁移到 Agent 轨迹经验与 Skill 归档评测设计。
- 需注意其局限：消融显示自评成败标签换成随机猜仍有明显收益，且在后续专业交付基准复测中表现呈涨跌互现，说明记忆条目质量与检索数量（取 1 题优于取 4 题）需严控噪声。

## BibTeX

```bibtex
@inproceedings{ouyang2026reasoningbank,
  title={ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory},
  author={Ouyang, Siru and Yan, Jun and Hsu, I-Hung and Chen, Yanfei and Jiang, Ke and Wang, Zifeng and Han, Rujun and Le, Long T. and Daruki, Samira and Tang, Xiangru and Tirumalashetty, Vishy and Lee, George and Rofouei, Mahsan and Lin, Hangfei and Han, Jiawei and Lee, Chen-Yu and Pfister, Tomas},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026},
  eprint={2509.25140},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
