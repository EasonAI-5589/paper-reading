# The MiniMax-M2 Series: Mini Activations Unleashing Max Real-World Intelligence

- **论文**: The MiniMax-M2 Series: Mini Activations Unleashing Max Real-World Intelligence
- **作者**: Aili Chen, Aonian Li, Baichuan Zhou 等
- **机构**: MiniMax
- **发表**: arXiv 预印本 / 技术报告（2026-05-26，35 页）
- **arXiv / DOI**: [arXiv:2605.26494](https://arxiv.org/abs/2605.26494)
- **代码**: 暂未在 arXiv 摘要披露代码链接（官方技术报告，待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2605.26494`，见 [zotero/README.md](../../../zotero/README.md)）

MiniMax 于 `2026-05` 发布的 `MiniMax-M2` 系列 MoE 底座技术报告（至 `M2.7`）：遵循「极小激活释放最大真实智能」原则，旗舰 `M2` **总参数 229.9B、单 token 仅激活 9.8B**。端到端面向 Agentic 部署打造三大支柱：（1）**可执行工作区数据管道**：在真实代码库与办公协作环境里大规模产出可验证、以产出物对齐奖励（artifact-aligned reward）校准的 Agent 轨迹；（2）**Forge 可扩展 Agent 原生 RL 系统**：内置 windowed-FIFO 调度、前缀树合并（prefix-tree merging）与训练-推理-Agent 三层解耦，同时支持白盒与黑盒 Agent；（3）**早期自进化能力（M2.7）**：模型已能自主调试自身训练任务并修改脚手架代码（scaffold），以不足 10B 激活算力跻身编码、深搜、办公与推理前沿。

**与主题的关系**: 底座定位上与 [GLM-5](../%5BArxiv%202602.15763%20TR%5D%20GLM-5%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/)、[Hunyuan-A13B](../../LLM/%5BArxiv%202609.27284%20TR%5D%20Hunyuan-A13B%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) 同处轻量高性价比 Agentic MoE 赛道，也是后续百万窗原生多模态旗舰 [MiniMax-M4](../%5BArxiv%202612.11484%20TR%5D%20MiniMax-M4%20%28MiniMax%29%20%E2%9C%85/)（沿用并演化出 `Forge+AFlow`、`CISPO`、`DSpark` 与全自动任务合成）的前代奠基；其中 `M2.7`「模型自主改训练与改脚手架」直接跨界打通了 [Agent/RSI](../../../Agent/Harness-RSI/) 的自指与 Harness×权重协同演化。

## 对我们的用处

- **Forge 系统的前缀树合并与三层解耦**：多轮树状分支 rollout 时消除重复前缀算力浪费，是自建 Agentic RL 框架极有价值的工程模式。
- **Artifact-aligned reward + 自改脚手架（M2.7）**：直接验证「强底座模型 + 自进化工作流」在实际大厂模型迭代中的可行性。

## BibTeX

```bibtex
@article{minimax2026m2,
  title={The MiniMax-M2 Series: Mini Activations Unleashing Max Real-World Intelligence},
  author={Chen, Aili and Li, Aonian and Zhou, Baichuan and others},
  journal={arXiv preprint arXiv:2605.26494},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
