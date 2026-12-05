# VLAs-as-Tools: Towards Long-horizon Embodied Agents with Tool-Aligned Vision-Language-Action Models

- **论文**: Towards Long-horizon Embodied Agents with Tool-Aligned Vision-Language-Action Models
- **作者**: Zixing Lei、Changxing Liu、Yichen Xiong、Minhao Xiong 等
- **机构**: SJTU（陈思衡组）/ 中关村学院 / 北航
- **发表**: arXiv 预印本（2026-05-13）
- **arXiv / DOI**: [arXiv:2605.13119](https://arxiv.org/abs/2605.13119)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2605.13119`，见 [zotero/README.md](../../../zotero/README.md)）

上海交大提出 **VLAs-as-Tools**：高层 VLM Agent 负责场景分析、全局规划与恢复，一族专用 VLA 工具各自执行有界子任务。为把 Agent 规划和 VLA 执行紧密耦合，设计了 **VLA 工具族接口**，暴露显式的工具选择和执行中的进度反馈，实现事件触发的重规划，不需要 Agent 持续轮询；又提出 **Tool-Aligned Post-Training（TAPT）**，构造与调用对齐的训练单元，用工具族残差适配器高效特化。π0.5 在 LIBERO-Long 上提升 `4.8` 个点、在 RoboTwin 上提升 `23.1` 个点，调用忠实度（Non-biased Rate）提升 `15.0` 个点。

**与主题的关系**: 与 [ART-VLA-Tool-Use](../%5BArxiv%202608.14047%5D%20ART-VLA-Tool-Use%20%28Astribot-%E6%B8%85%E5%8D%8E-%E6%B8%AF%E4%B8%AD%E6%96%87%29/) 互为对照；和 [Gemini-Robotics-1.5](../%5BArxiv%202510.03342%20TR%5D%20Gemini-Robotics-1.5%20%28Google%20DeepMind%29%20%E2%AD%90/) 的「ER 编排 + VLA 执行」同构，但开源可复现。

## 对我们的用处

- **VLA 当可调用工具 + 进度反馈触发重规划**：RoboTwin +23.1 的结果对 VLA 方向的长程任务最直接，可作为「规划器 + VLA」分层基线。

## BibTeX

```bibtex
@article{lei2026vlasastools,
  title={Towards Long-horizon Embodied Agents with Tool-Aligned Vision-Language-Action Models},
  author={Lei, Zixing and Liu, Changxing and Xiong, Yichen and others},
  journal={arXiv preprint arXiv:2605.13119},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
