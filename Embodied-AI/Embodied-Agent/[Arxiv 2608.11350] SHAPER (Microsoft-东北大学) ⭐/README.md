# SHAPER: Self-Evolving Embodied Agents via Skill-Harness Evolution

- **论文**: Self-Evolving Embodied Agents via Skill-Harness Evolution
- **作者**: Peidong Wang、Zhiming Ma、Ying Chang、Xufang Luo 等
- **机构**: Microsoft Research / Northeastern University（东北大学）
- **发表**: arXiv 预印本（2026-08-11）
- **arXiv / DOI**: [arXiv:2608.11350](https://arxiv.org/abs/2608.11350)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2608.11350`，见 [zotero/README.md](../../../zotero/README.md)）

微软研究院与东北大学提出 **SHAPER**：免训练的具身自演化框架。模型参数冻结，只通过目标环境的 rollout 演化两个非参数部分——**可复用技能**和**上下文-代码 Harness**；同一个冻结模型同时充当规划器和优化器。它面向固定接口的场景（很多以代码为中心的方法依赖的可编程机器人 API 在这类场景里用不了）。在 VLABench 和 ESI-Bench 上，与纯执行、SFT、免验证器选择 / 投票等测试时扩展基线比较，结果表明在训练昂贵、不可行或不合适时，**技能 + Harness 优化**是具身自演化的实用路线。

**与主题的关系**: 把数字 Agent 的 Harness / Skill 自演化方法迁到具身场景的代表，对应 [Agent/RSI](../../../Agent/Harness-RSI/) 中「冻结权重 Harness/Skill 自改进」一节。

## 对我们的用处

- **冻结模型同时当规划器和优化器，演化 Skill + Harness**：可作为 Harness 自演化方法在具身环境上的对照基线。

## BibTeX

```bibtex
@article{wang2026shaper,
  title={Self-Evolving Embodied Agents via Skill-Harness Evolution},
  author={Wang, Peidong and Ma, Zhiming and Chang, Ying and others},
  journal={arXiv preprint arXiv:2608.11350},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
