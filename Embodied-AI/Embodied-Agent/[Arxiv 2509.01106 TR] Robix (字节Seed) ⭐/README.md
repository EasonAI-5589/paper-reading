# Robix: A Unified Model for Robot Interaction, Reasoning and Planning

- **论文**: Robix: A Unified Model for Robot Interaction, Reasoning and Planning
- **作者**: Huang Fang、Mengxi Zhang、Heng Dong、Wei Li 等
- **机构**: ByteDance Seed
- **发表**: 技术报告（TR）（2025-09-01）
- **arXiv / DOI**: [arXiv:2509.01106](https://arxiv.org/abs/2509.01106)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2509.01106`，见 [zotero/README.md](../../../zotero/README.md)）

字节 Seed 把机器人推理、任务规划与自然语言交互统一进单个 VLM，作为分层机器人系统的「高层认知层」：动态生成给低层控制器的原子指令和给人的语言回复，支持**主动对话、实时打断处理与执行中的常识推理**。三阶段训练：① 继续预训练强化 3D 空间理解、视觉定位与任务推理；② SFT 把人机交互与任务规划统一建模为「推理-动作序列」；③ RL 提升推理与动作的一致性和长程连贯性。在交互式任务执行上超过开源与商用基线（GPT-4o、Gemini 2.5 Pro），覆盖开放式、多阶段、受限、无效与被打断等多类指令。

**与主题的关系**: 大厂「具身大脑」路线的字节代表作，与 [Gemini-Robotics-1.5](../%5BArxiv%202510.03342%20TR%5D%20Gemini-Robotics-1.5%20%28Google%20DeepMind%29%20%E2%AD%90/)、[RynnBrain-1.1](../%5BArxiv%202607.17977%20TR%5D%20RynnBrain-1.1%20%28%E9%98%BF%E9%87%8C%E8%BE%BE%E6%91%A9%E9%99%A2%29%20%E2%AD%90/)、[Hy-Embodied-VLM-1.0](../%5BArxiv%202607.12894%20TR%5D%20Hy-Embodied-VLM-1.0%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) 对照读。

## 对我们的用处

- **把对话、打断与规划统一成一条推理-动作序列，再用 RL 拉一致性**：给具身 Agent 做「指令被打断 / 改口」类长程任务评测时，可借鉴其指令类型划分。

## BibTeX

```bibtex
@article{fang2025robix,
  title={Robix: A Unified Model for Robot Interaction, Reasoning and Planning},
  author={Fang, Huang and Zhang, Mengxi and Dong, Heng and others},
  journal={arXiv preprint arXiv:2509.01106},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
