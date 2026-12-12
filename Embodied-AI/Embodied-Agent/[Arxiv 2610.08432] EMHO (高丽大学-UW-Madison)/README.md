# EMHO: EMbodied Agent Harness Optimization via Experience Traces

- **论文**: EMHO: EMbodied Agent Harness Optimization via Experience Traces
- **作者**: Hyun Jung Lee、Jungtaek Kim、Jongwon Jeong、Tae-Eui Kam 等
- **机构**: Korea University / UW–Madison / University of Arkansas
- **发表**: arXiv 预印本（2026-10-06）
- **arXiv / DOI**: [arXiv:2610.08432](https://arxiv.org/abs/2610.08432)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.08432`，见 [zotero/README.md](../../../zotero/README.md)）

高丽大学与 UW–Madison 提出 **EMHO（EMbodied Agent Harness Optimization）**：冻结具身模型，在稀疏环境反馈下，通过分析执行轨迹和历史 Harness 版本反复修订 Harness。优化的不只是技能或恢复提示，而是 Agent 怎样监控进度、使用视觉工具、落地观测、应对失败。为了用一个共享 Harness 覆盖多个子任务，提出 `EMHO-Merge`：用回合级的得失来指导有证据支撑的修订，决定修订后的行为何时、如何生效，缓解多子任务联合优化时的取舍。在 EmbodiedBench 的导航与操作任务上，EMHO 稳定提升 Qwen 9B 和 27B 的成功率；定性分析显示它不只是修复失败和无效动作，还会改变 Agent 理解和交互环境的方式。

**与主题的关系**: 与 [SHAPER](../%5BArxiv%202608.11350%5D%20SHAPER%20%28Microsoft-%E4%B8%9C%E5%8C%97%E5%A4%A7%E5%AD%A6%29%20%E2%AD%90/) 同属冻结权重的具身 Harness 自演化，是 [Agent/RSI](../../../Agent/Harness-RSI/) 第③类方法的具身版本。

## 对我们的用处

- **按回合级得失合并多子任务的 Harness 修订（EMHO-Merge）**：解决「一个 Harness 改好 A 任务却伤到 B 任务」的通用问题，可直接借鉴到我们的 Harness 演化实验。

## BibTeX

```bibtex
@article{lee2026emho,
  title={EMHO: EMbodied Agent Harness Optimization via Experience Traces},
  author={Lee, Hyun Jung and Kim, Jungtaek and Jeong, Jongwon and others},
  journal={arXiv preprint arXiv:2610.08432},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
