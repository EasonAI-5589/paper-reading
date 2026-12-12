# CUAWright: A Minimal Unified Interface for Digital Agents

- **论文**: CUAWright: A Minimal Unified Interface for Digital Agents
- **作者**: Yadong Lu, Theodore Lee, Yifei Li, Lawrence Keunho Jang 等（含 Huan Sun, Ahmed Hassan Awadallah）
- **机构**: Microsoft
- **发表**: arXiv 预印本（2026-10-02）
- **arXiv / DOI**: [arXiv:2610.04116](https://arxiv.org/abs/2610.04116)
- **代码**: 暂未在 arXiv 摘要披露代码链接（OSU & Microsoft Research）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.04116`，见 [zotero/README.md](../../../zotero/README.md)）

OSU 与微软研究院提出的颠覆重型 GUI Harness 的极简终端数字代理框架 `CUAWright`（仅约 **3,000 行代码**）：放弃人类预先写死的重型桌面/浏览器专属动作集，**仅以 `bash` 命令作唯一动作接口、以文件系统作为可自建工具与管理上下文的可演化空间**，允许编码能力强的模型直接按需编写小工具操控系统底层状态。在 `OSWorld 2.0` 上相对 `GPT-5.5` 基线部分奖励提升 **`33.2%` 且估算成本下降 `37.5%`**；在 `Online-Mind2Web` 与长程 `Odysseys` 分别胜纯 GUI Harness `4.7%` 与 `44.0%`，并在高精度 `CAD` 任务同样胜出其它 CLI 框架。

**与主题的关系**: 极简主义思想与 [Freehand](../../Harness-RSI/%5BArxiv%202612.02442%5D%20Freehand%20%28Microsoft%29%20%E2%AD%90/)（MSRA Bitter Lesson 极简终端 Harness）完全同频，也是对 [Harness Tax for GUI Agents](../../Evaluation-Benchmark/%5BArxiv%202611.36377%5D%20GUI-Harness-Tax%20%28%E4%B8%8A%E6%B5%B7AI%20Lab%29%20%E2%AD%90/) 中重型 GUI Harness 负担的正面回答。

## 对我们的用处

- **数字环境远比表面 GUI 更可编程**：随着底座编程能力增强，给 Agent 一把干净的 `bash` + 文件系统让它现写一次性或可复用 CLI/脚本，比硬点界面又快又准。

## BibTeX

```bibtex
@article{lu2026cuawright,
  title={CUAWright: A Minimal Unified Interface for Digital Agents},
  author={Lu, Yadong and Lee, Theodore and Li, Yifei and others},
  journal={arXiv preprint arXiv:2610.04116},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
