# Freehand: The Bitter Lesson Comes to Agent Harnesses

- **论文**: Freehand: The Bitter Lesson Comes to Agent Harnesses
- **作者**: Zezi Zeng, Yuke Zhao, Muzhao Tian, Yifan Yang, Qi Dai, Bei Liu, Kai Qiu, Bohan Zhuang, Jihua Zhu, Chong Luo
- **机构**: Microsoft Research Asia × XJTU / ZJU / Fudan
- **发表**: arXiv 预印本（2026-12-01，31 页 7 图 15 表）
- **arXiv / DOI**: [arXiv:2612.02442](https://arxiv.org/abs/2612.02442)
- **代码**: [microsoft/FreeHand](https://github.com/microsoft/FreeHand) · [项目主页](https://microsoft.github.io/FreeHand/)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2612.02442`，见 [zotero/README.md](../../../zotero/README.md)）

主流 Agent Harness 习惯在模型看题之前替其做好大量预设决策——用系统提示规定解题步骤、用固定工具套件与硬超时限定行动边界、用固定阈值触发上下文压缩；然而对前沿大模型而言，这些曾服务于弱模型的拐杖正变成限制能力上限的牢笼。**Freehand** 将 Rich Sutton 的「Bitter Lesson」直接贯彻到 Agent Harness 设计，仅立一条核心原则：**只给模型一个受控 Shell、一块自主管理的记忆与一个用量计量器（Meter），其余决策全部交还给模型**。跨 **5 个领域 × 3 个前沿模型家族共 11 组评测设置**，Freehand 全线击败各家官方一等原生 Harness（Codex、Claude Code、Gemini CLI）：均分高出 **+5.1 分**、平均成本降低 **49%**，同条件并排重跑速度最快（其他 Harness 多耗 **17%–62%** 时间）；同时还超越 OpenCode、Pi、DeepSeek Harness 及依然固定工作流和超时的纯 Bash 基线。控制实验同时揭示能力分界线：当底座换成较弱梯队模型时，带预设约束的原生 Harness 反而重新占优，印证「**模型越强，最好的 Harness 就是替模型做决定最少的那个**」。

**与主题的关系**: 在 [Agent/Harness](../) 中确立「极简主义与模型自主控制权」一极，与主张由模型自己调用折叠接口的 [Letting Models Manage Their Own Context](../%5BArxiv%202611.34147%20TR%5D%20Letting%20Models%20Manage%20Their%20Own%20Context%20%28NVIDIA%29%20%E2%9C%85%E2%AD%90/) 相互印证，并为 [RSI](../../RSI/) 中所有做加法的自动演化 Harness 提供最强「极简对照底线」。

## 对我们的用处

- **区分模型梯队与脚手架控制权边界**：对前沿推理模型应撤除过细的工作流脚手架、固定工具集与僵化超时，转为「单一可靠执行面 + 自管理记忆 + 实时预算计量表（Meter）」架构；仅面向弱小底座才保留结构化护栏。
- **所有 Harness 优化工作的新对照基线**：评估复杂多智能体编排或演化式 Harness 增益时，必须把 `Freehand` 级极简无预设基线纳入对照表，以排查「复杂工程实际上只是掩盖了额外提示或耗时开销」。

## BibTeX

```bibtex
@article{zeng2026freehand,
  title={Freehand: The Bitter Lesson Comes to Agent Harnesses},
  author={Zeng, Zezi and Zhao, Yuke and Tian, Muzhao and Yang, Yifan and Dai, Qi and Liu, Bei and Qiu, Kai and Zhuang, Bohan and Zhu, Jihua and Luo, Chong},
  journal={arXiv preprint arXiv:2612.02442},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
