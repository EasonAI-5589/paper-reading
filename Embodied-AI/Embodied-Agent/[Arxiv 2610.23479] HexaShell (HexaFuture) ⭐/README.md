# HexaShell: A Thin Harness for Exploring the Limits of VLM Agents as Robot Coding Agents

- **论文**: HexaShell: A Thin Harness for Exploring the Limits of VLM Agents as Robot Coding Agents
- **作者**: Hongcheng Gao、Alex Zhou、Jay Zhu、Zelin Zheng 等
- **机构**: HexaFuture（hexafuture.ai）
- **发表**: arXiv 预印本（2026-10-16）
- **arXiv / DOI**: [arXiv:2610.23479](https://arxiv.org/abs/2610.23479)
- **代码 / 项目页**: [https://hexafuture.ai](https://hexafuture.ai)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.23479`，见 [zotero/README.md](../../../zotero/README.md)）

「薄 Harness」路线：Harness 只负责把 Agent 的命令变成机器人运动，Agent（Codex + GPT-6-Astra，medium 推理）通过一条命令行驱动双臂机器人，看 3 路已标定的 RGB 相机。每次失败后 Agent 读日志、找原因，**编写或修复叫作 tool 的小程序**，像修失败测试一样把学到的东西沉淀成代码；工具只能用机器人自己的观测，靠多视角三角化和「相机射线与已知平面求交」定位物体，必要时移动腕部相机补第二视角。每任务在 10 个布局上构建工具后冻结，再在 10 个新布局上测试：论文 v1 在 RoboDojo 全部 42 个任务上达 `39.7%` SR / 48.0 progress，结论是**瓶颈在接触而不在推理**。截至 2026-12-05，RoboDojo 官方榜 HexaShell 条目（后续版本）以 `89.8%` 排第 1。

**与主题的关系**: RoboDojo 榜首的「编码 Agent 当机器人程序员」路线；与 [PyRUA-Lean](../%5BArxiv%202610.01939%5D%20PyRUA-Lean%20%28%E5%8C%97%E5%A4%A7-NUS-NVIDIA%29%20%E2%AD%90/)、[SOLVE](../%5BArxiv%202611.34750%5D%20SOLVE%20%28%E6%B8%85%E5%8D%8E-NVIDIA%29%20%E2%AD%90/)、[Auriga](../%5BArxiv%202611.01112%20TR%5D%20Auriga/) 构成榜单前列。

## 对我们的用处

- **失败 → 读日志 → 写 / 修工具 → 冻结评测的编码 Agent 循环**：和 Harness / RSI 方向的「技能即代码」完全同构，可作为具身版 RSI 最简单的可复现基线。

## BibTeX

```bibtex
@article{gao2026hexashell,
  title={HexaShell: A Thin Harness for Exploring the Limits of VLM Agents as Robot Coding Agents},
  author={Gao, Hongcheng and Zhou, Alex and Zhu, Jay and others},
  journal={arXiv preprint arXiv:2610.23479},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
