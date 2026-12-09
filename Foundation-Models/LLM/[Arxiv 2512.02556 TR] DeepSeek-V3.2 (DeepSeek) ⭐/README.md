# DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models

- **论文**: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models
- **作者**: DeepSeek-AI
- **机构**: DeepSeek
- **发表**: arXiv 预印本 / 技术报告（2025-12-02）
- **arXiv / DOI**: [arXiv:2512.02556](https://arxiv.org/abs/2512.02556)
- **代码**: 暂未在 arXiv 摘要披露代码链接（官方技术报告，待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2512.02556`，见 [zotero/README.md](../../../zotero/README.md)）

DeepSeek 于 `2025-12` 发布的关键开源旗舰过渡技术报告，聚焦在保持高计算效率的同时拉齐闭源前沿的推理与 Agent 能力。三大技术突破包括：（1）**DeepSeek Sparse Attention（DSA）**：在大幅降低长上下文计算复杂度的同时保持长窗性能（后被 `GLM-5` 等模型直接采用）；（2）**可扩展强化学习框架（Scalable RL）**：通过稳健的 RL 协议并放大后训练算力投入，使 `DeepSeek-V3.2` 整体比肩 `GPT-5`，高算力变体 `DeepSeek-V3.2-Speciale` 超越 `GPT-5` 并比肩 `Gemini-3.0-Pro`，在 2025 IMO 与 IOI 均达金牌水平；（3）**大规模 Agentic 任务合成流水线**：系统化批量合成多步交互工具调用推理数据用于大规模 Agentic 后训练，显著提升复杂交互环境下的泛化与指令遵循鲁棒性。

**与主题的关系**: 既是 [DeepSeek-V4](../%5BArxiv%202606.19348%20TR%5D%20DeepSeek-V4%20%28DeepSeek%29%20%E2%AD%90/) 的直接前代基线，其 DSA 稀疏注意力也被同期的 [GLM-5](../../Agent/%5BArxiv%202602.15763%20TR%5D%20GLM-5%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/) 采用，其中文大厂 Agentic 任务合成与长程 RL 思路与 [Agent/RSI](../../../Agent/RSI/) 的环境演化/合成线直接呼应。

## 对我们的用处

- **DSA 长上下文效率与 Agentic 任务合成双引擎**：展示「稀疏注意力 + 可验证交互任务批量合成 RL」如何成为 2026 年开源底座竞争的核心标配。

## BibTeX

```bibtex
@article{deepseek2025v32,
  title={DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models},
  author={{DeepSeek-AI}},
  journal={arXiv preprint arXiv:2512.02556},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
