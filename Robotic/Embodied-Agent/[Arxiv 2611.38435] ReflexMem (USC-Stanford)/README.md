# ReflexMem: Fast, Verified Memory for Agentic Vision-Language-Action Policies

- **论文**: ReflexMem: Fast, Verified Memory for Agentic Vision-Language-Action Policies
- **作者**: Jike Zhong、Yuxiang Lai、Ke Wang、Ming Li 等
- **机构**: USC / Emory / Stanford / OSU 等
- **发表**: arXiv 预印本（2026-11-28）
- **arXiv / DOI**: [arXiv:2611.38435](https://arxiv.org/abs/2611.38435)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.38435`，见 [zotero/README.md](../../../zotero/README.md)）

USC、Stanford 等为 agentic VLA 系统（语言级规划器驱动 VLA 策略）设计的记忆层。很多操作任务取决于已经看不到的事实：灯闪了几次、东西放在哪个箱子、上一次放置是否成功。已有方法要么把视觉历史压成 token 让策略学着解码，要么让 VLM 每次决策写一次记忆，可能漏掉两次调用之间的短暂事件，也可能记下「命令了什么」而不是「发生了什么」。核心洞察：**写记忆要快且经过验证，读记忆只在记忆变化时才需要推理**。轻量感知程序在 CPU 上处理观测流、检测候选事件；验证器确认是机器人造成的事件后才写入显式、可读的任务状态；子目标写手只在状态变化时被调用，把下一步的短指令交给架构不变的 VLA。以 π0.5 为策略，两个真机任务 60/60 全部完成，舀豆任务是最强基线的两倍；RoboMME 上用 Agent 写的运动例程达 92.9%，与真值记忆只差约 3 点；RMBench 单事实任务 88.0%。写入每帧仅 0.16 ms。

**与主题的关系**: 具身记忆的工程化方案，与 [EmbodiedMemory-Bench](../%5BArxiv%202609.28236%5D%20EmbodiedMemory-Bench%20%28%E6%B5%99%E5%A4%A7%29/)、[π0.6-MEM](../../VLA-WM/%5BPI%202026%5D%20MEM%20%28PI-Stanford-Berkeley-MIT%29%20%E2%9C%85%E2%AD%90/) 对读。

## 对我们的用处

- **写入快且验证、读取按需推理的记忆分工**：给带记忆的 VLA 设计记忆模块时可直接借鉴「只在状态变化时调用大模型」。

## BibTeX

```bibtex
@article{zhong2026reflexmem,
  title={ReflexMem: Fast, Verified Memory for Agentic Vision-Language-Action Policies},
  author={Zhong, Jike and Lai, Yuxiang and Wang, Ke and others},
  journal={arXiv preprint arXiv:2611.38435},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
