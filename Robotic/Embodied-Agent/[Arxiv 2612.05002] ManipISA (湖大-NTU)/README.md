# ManipISA: Lower Cost, Better Actions: ManipISA for Open-Weight Robot Agents

- **论文**: Lower Cost, Better Actions: ManipISA for Open-Weight Robot Agents
- **作者**: Lei Ye、Xin Li、Annan Wang、Zunhan Wang 等
- **机构**: Hunan University / NTU / USTC
- **发表**: arXiv 预印本（2026-12-03）
- **arXiv / DOI**: [arXiv:2612.05002](https://arxiv.org/abs/2612.05002)
- **代码 / 项目页**: [https://github.com/Harbara-Ai/ManipISA](https://github.com/Harbara-Ai/ManipISA)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2612.05002`，见 [zotero/README.md](../../../zotero/README.md)）

湖南大学、NTU 与中科大借鉴计算机体系结构里的**指令集（ISA）分层抽象**，提出交互式代码执行框架 ManipISA，让低成本 LLM 也能做有竞争力的机器人操作：LLM 只负责高层规划和目标生成，执行层负责计算机器人运动、监控执行并验证目标是否达成，动作后的视觉与状态反馈支撑闭环重规划，两层之间用显式动作语义连接。不用特权输入，开箱即用的 ManipISA + DeepSeek Flash/high 在 RoboDojo 上得 39.18 分、成功率 32.65%，超过已发表的 GPT-6 Astra 直接控制基线（28.97 / 22.48%）、DeepSeek Flash 基线（2.99 / 1.92%）以及多个 VLA / WAM 基线；每次成功的 API 花费约 0.46 美元。换 GPT-6 Astra 做规划器时，全部 RoboDojo 任务成功率 57.14%、得分 61.31。

**与主题的关系**: 与 [uni-robot-agent](../%5BArxiv%202611.01560%5D%20uni-robot-agent%20%28%E6%B8%85%E5%8D%8E-Berkeley%29%20%E2%AD%90/)、[Fast-RUA](../%5BArxiv%202612.06021%20TR%5D%20Fast-RUA%20%28%E6%98%9F%E5%8A%A8%E7%BA%AA%E5%85%83%29/) 同属「把 RUA 做便宜」的路线。

## 对我们的用处

- **用 ISA 式显式动作语义把 LLM 与执行层解耦**：动作语义定义好，便宜模型也能用；可作为我们控制 API 成本时的接口设计参考。

## BibTeX

```bibtex
@article{ye2026manipisa,
  title={Lower Cost, Better Actions: ManipISA for Open-Weight Robot Agents},
  author={Ye, Lei and Li, Xin and Wang, Annan and others},
  journal={arXiv preprint arXiv:2612.05002},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
