# Harness Tax for GUI Agents

- **论文**: Harness Tax for GUI Agents
- **作者**: Ji Zhao, Taiqiang Wu, Xinlei Yu, Caoyuan Ma 等（含 Jiaqi Wang, Wenqi Shao，共 23 位）
- **机构**: 上海AI Lab
- **发表**: arXiv 预印本（2026-11-26，Shanghai AI Lab）
- **arXiv / DOI**: [arXiv:2611.36377](https://arxiv.org/abs/2611.36377)
- **代码**: 项目主页：[masslab-sii.github.io/Harness2](https://masslab-sii.github.io/Harness2/)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.36377`，见 [zotero/README.md](../../../zotero/README.md)）

上海 AI Lab 团队在 GUI Agent 领域定量揭示**“Harness Tax（脚手架税）”**的诊断审计工作（`2026-11`）：把同一底座模型从定制 Harness 换到另一套 Harness 时性能常发生剧烈坍塌。作者开源可组合评测框架 `$Harness^2$`（**126 种 Harness 配置**，正交覆盖动作接口、输出协议与观测-历史表达）并定义融合均值与跨 Harness 波动率的 **Harness Index（HI）**。横评 8 个开闭源模型在 55 个固定任务上的消融显示：**仅更换动作接口，两个模型即可出现超过 `50 pp` 的正反跳水甚至直接排名反转**；而历史压缩普遍拉低均分，加入校验反馈可恢复绝大多数格式错。

**与主题的关系**: 与终端/编码榜单审计 [Harbor-Index](../%5BNeurIPS%202026%5D%20Harbor-Index%20%28Cornell-%E5%8C%97%E5%A4%A7-Stanford%29%20%E2%9C%85%E2%AD%90/)、[Leaderboard-Harness-Audit](../%5BArxiv%202612.00693%5D%20Leaderboard-Harness-Audit%20%28UW%29%20%E2%9C%85/) 组成「榜单 Harness 敏感度三部曲」，提醒在对比 [Agent/Tool-Use](../../Tool-Use/) 中各家 CUA 模型分数前必须先剥离动作协议与历史表达偏差。

## 对我们的用处

- **换个动作接口差 50+ pp 甚至排名反转**：以后做 CUA/GUI 实验对比或挑底座模型时，必须固定多套 Harness 测均值+方差（HI），绝不能单看官方特调 Harness 的榜单分。

## BibTeX

```bibtex
@article{zhao2026harnesstax,
  title={Harness Tax for GUI Agents},
  author={Zhao, Ji and Wu, Taiqiang and Yu, Xinlei and others},
  journal={arXiv preprint arXiv:2611.36377},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
