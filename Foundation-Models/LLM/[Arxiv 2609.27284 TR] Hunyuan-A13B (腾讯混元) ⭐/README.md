# Hunyuan-A13B Technical Report

- **论文**: Hunyuan-A13B Technical Report
- **作者**: Tencent Hunyuan Team
- **机构**: Tencent Hunyuan
- **发表**: arXiv 预印本 / 技术报告（2026-09-23）
- **arXiv / DOI**: [arXiv:2609.27284](https://arxiv.org/abs/2609.27284)
- **代码**: 暂未在 arXiv 摘要披露代码仓库链接（摘要明确已开源 Hunyuan-A13B）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.27284`，见 [zotero/README.md](../../../zotero/README.md)）

腾讯混元于 `2026-09` 发布的开源 MoE 语言模型 `Hunyuan-A13B` 技术报告：**总参数 80B、每 token 仅激活 13B 参数**，面向兼顾强能力与低部署延迟的生产级 Agent 与推理场景。模型在经过严格过滤、强化 STEM 数据精选的 **20T token** 语料上预训练，并叠加高质量 SFT 与大规模强化学习。核心特性之一是**快/慢双模式思维链框架（dual-mode Chain-of-Thought）**，能根据任务复杂度自适应调节推理深度——常规请求走快思考以保高吞吐低延迟，复杂多步难题走慢思考，在数学、科学、编程、通用语言理解与 Agent 任务上以 13B 激活规模逼近远更大尺寸模型的表现。

**与主题的关系**: 腾讯混元近一年面向中轻量化部署的开源主力 MoE 底座，与腾讯自研的 [T^5 Twin-Critic](../%5BArxiv%202609.32791%5D%20T5-Twin-Critic%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/)（强化中训练）、[HiLS-Attention](../%5BArxiv%202607.02980%5D%20HiLS-Attention%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)（无限上下文稀疏注意力）及 [Terminal-RSI](../../../Agent/Harness-RSI/%5BArxiv%202610.22192%5D%20Terminal-RSI%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-NUS%29%20%E2%9C%85%E2%AD%90/) 共同组成混元 2026 技术栈。

## 对我们的用处

- **80B-A13B 甜点区间 + 快/慢双模 CoT**：为日常 Agent 交互延迟与复杂规划深度之间的动态路由提供清晰开源参考基线。

## BibTeX

```bibtex
@article{tencent2026hunyuana13b,
  title={Hunyuan-A13B Technical Report},
  author={{Tencent Hunyuan Team}},
  journal={arXiv preprint arXiv:2609.27284},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
