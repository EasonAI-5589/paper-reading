# Seed1.8 Model Card: Towards Generalized Real-World Agency

- **论文**: Seed1.8 Model Card: Towards Generalized Real-World Agency
- **作者**: Bytedance Seed
- **机构**: ByteDance Seed
- **发表**: arXiv 预印本 / Model Card（2026-03-21）
- **arXiv / DOI**: [arXiv:2603.20633](https://arxiv.org/abs/2603.20633)
- **代码**: 暂未在 arXiv 摘要披露代码链接（官方 Model Card / 技术报告，待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2603.20633`，见 [zotero/README.md](../../../zotero/README.md)）

字节跳动 Seed 团队于 2026-03 发布的通用真实世界代理（Generalized Real-World Agency）旗舰模型卡：突破传统单轮预测范式，将多轮交互、工具使用与多步执行作为核心目标。`Seed1.8` 在保持强大纯文本 LLM 与视觉语言（VLM）理解能力的基础上，提供统一的代理接口，原生支持搜索、代码生成与执行以及 GUI 界面交互；部署侧具备延迟与成本感知推理能力，包含可配置思考模式（configurable thinking modes）与面向图像和视频的优化视觉编码，并在标准基准与贴近实际应用的工作流上系统评测了基础能力、多模态理解与代理行为。

**与主题的关系**: 与 [Seed2.0](../%5BArxiv%202607.00248%20TR%5D%20Seed2.0%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) 一脉相承的 ByteDance Seed 通用底座前代旗舰，重点补齐可配置思考模式与搜索/代码/GUI 统一代理接口；协同构成与 [Context-Folding](../../../Agent/Harness-RSI/%5BArxiv%202510.11967%5D%20Context-Folding%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)、[EdgeBench](../../../Agent/Evaluation-Benchmark/%5BArxiv%202607.05155%5D%20EdgeBench%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)、[HarnessDev](../../../Agent/Evaluation-Benchmark/%5BArxiv%202609.01437%5D%20HarnessDev%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) 配套的底座能力拼图。

## 对我们的用处

- **统一代理接口 + 可配置思考模式**：把搜索、代码沙盒与 GUI 交互收进同一底座原语，并按延迟/成本预算调节思考深度，适合作为多步真实环境评测的参考基线。
- **视频/图像编码优化与长程多轮执行协同**：为后续 `Seed2.0` 的长尾知识与复杂指令遵循奠定早期多模态代理训练配方。

## BibTeX

```bibtex
@article{bytedanceseed2026seed18,
  title={Seed1.8 Model Card: Towards Generalized Real-World Agency},
  author={{Bytedance Seed}},
  journal={arXiv preprint arXiv:2603.20633},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
