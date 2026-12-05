# Agentic-WAM: Agentic World Action Models

- **论文**: Agentic World Action Models
- **作者**: Zhuoyang Liu、Dantong Niu、Botong Zhang、Boning Shao 等
- **机构**: UC Berkeley / NVIDIA / UPenn（一作刘卓洋 Zhuoyang Liu，合作者含 Jiaming Liu、Renrui Zhang）
- **发表**: arXiv 预印本（2026-10-21）
- **arXiv / DOI**: [arXiv:2610.30136](https://arxiv.org/abs/2610.30136)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.30136`，见 [zotero/README.md](../../../zotero/README.md)）

刘卓洋一作的 **AW-0**：把「世界-动作模型（WAM）」和「agentic robotics」合到一起。WAM 能给操作提供视觉预见和未来预测，但缺少可组合的技能复用机制；agentic robotics 用代码做规划推理、复用技能，却往往缺少对物理动力学的预测性落地。AW-0 在统一的 **Mixture-of-Transformers** 里把**代码、未来视频、机器人动作**建模成三条耦合的生成流：代码专家生成带参数的技能例程与控制逻辑，视频与动作专家分别生成未来视觉状态和低层电机指令。代码有两重作用：在世界模型内部组织多步预测与控制；同时把技能表示为可复用程序，供之后的 agentic 执行调用。另有自动整理管线，给机器人与人类视频轨迹标注对齐的程序，并把重复出现的例程固化成可复用技能库。在 RoboTwin 2.0 和真机双臂任务上，任务表现、语言遵循都优于 VLA 与 WAM 基线。

**与主题的关系**: 本目录与 [VLA-WM](../../VLA-WM/) 的交汇点：同一作者的 [LaST0](../../VLA-WM/%5BarXiv%202601.05248%5D%20LaST0%20%28%E5%8C%97%E5%A4%A7-%E5%8C%97%E8%88%AA-%E6%B8%AF%E4%B8%AD%E6%96%87%29%20%E2%9C%85/)（隐空间时空 CoT）已精读；同类「代码当技能」思路见 [PyRUA-Lean](../%5BArxiv%202610.01939%5D%20PyRUA-Lean%20%28%E5%8C%97%E5%A4%A7-NUS-NVIDIA%29%20%E2%AD%90/)、[HexaShell](../%5BArxiv%202610.23479%5D%20HexaShell%20%28HexaFuture%29%20%E2%AD%90/)。

## 对我们的用处

- **代码 / 视频 / 动作三流 MoT：代码既组织世界模型内的多步预测，又沉淀为可复用技能**：与我们「VLA + 视频世界模型共享注意力」的策略方向结构最接近，可直接对照分支设计；RoboTwin 2.0 结果可横向比较。

## BibTeX

```bibtex
@article{liu2026agenticwam,
  title={Agentic World Action Models},
  author={Liu, Zhuoyang and Niu, Dantong and Zhang, Botong and others},
  journal={arXiv preprint arXiv:2610.30136},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
