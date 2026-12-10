# GLM-5: from Vibe Coding to Agentic Engineering

- **论文**: GLM-5: from Vibe Coding to Agentic Engineering
- **作者**: GLM-5-Team, Aohan Zeng, Xin Lv, Zhenyu Hou 等（含 Yuxiao Dong, Jie Tang）
- **机构**: Zhipu AI (Z.AI) / Tsinghua University
- **发表**: arXiv 预印本 / 技术报告（2026-02-17）
- **arXiv / DOI**: [arXiv:2602.15763](https://arxiv.org/abs/2602.15763)
- **代码**: [github.com/zai-org/GLM-5](https://github.com/zai-org/GLM-5)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2602.15763`，见 [zotero/README.md](../../../zotero/README.md)）

智谱与清华 KEG 团队于 `2026-02` 发布的 `GLM-5` 技术报告，明确提出推动编码范式从 **Vibe Coding 迈向 Agentic Engineering**。模型延续前代 Agentic / Reasoning / Coding（ARC）三栖定位，架构上采用 **DSA（DeepSeek Sparse Attention）** 在保持长上下文保真度的同时大幅削减训练与推理开销；后训练系统层面重构了一套**生成与训练彻底解耦的异步强化学习基础设施（asynchronous RL infrastructure）**，并配合全新的**异步 Agent RL 算法**，使模型能够高效从超长程复杂交互轨迹中学习，在主流开源基准与端到端真实软件工程挑战上取得大幅突破。

**与主题的关系**: 架构上直接复用 [DeepSeek-V3.2](../../LLM/%5BArxiv%202512.02556%20TR%5D%20DeepSeek-V3.2%20%28DeepSeek%29%20%E2%AD%90/) 的 DSA 稀疏注意力，异步生成-训练解耦 RL 架构可与 [MiniMax-M2](../%5BArxiv%202605.26494%20TR%5D%20MiniMax-M2%20%28MiniMax%29%20%E2%AD%90/)（`Forge` 系统）及 [AgentIF](../../../Agent/Evaluation-Benchmark/%5BNeurIPS%202025%20Spotlight%5D%20AgentIF%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/) 联动来看；后继旗舰 [GLM-5.4 ✅](../%5BZ.ai%202026%20TR%5D%20GLM-5.4%20%28%E6%99%BA%E8%B0%B1%29%20%E2%9C%85/) 即以本底座的 `~750B` 稀疏权重为起点，通过续训把中间 `28` 层（`L27–54`）改造成 `2` 轮 `Loop Transformer`。

## 对我们的用处

- **异步 Agent RL 基础设施**：长程编码/终端 Agent 训练的最大瓶颈在 rollout 拖尾与环境并发，`GLM-5` 给出了「生成-训练解耦 + 长程异步算法」的大厂解法。
- **从 Vibe Coding 到 Agentic Engineering**：对应我们关注的端到端仓库级工程基准（如 `NL2Repo-Bench`、`DeliverBench`）。

## BibTeX

```bibtex
@article{glm52026agentic,
  title={GLM-5: from Vibe Coding to Agentic Engineering},
  author={{GLM-5-Team} and Zeng, Aohan and others},
  journal={arXiv preprint arXiv:2602.15763},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
