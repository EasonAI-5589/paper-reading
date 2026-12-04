# Harness Self-Evolution for Long-Horizon Terminal Agents

- **论文**: Harness Self-Evolution for Long-Horizon Terminal Agents
- **作者**: Ruhan Wang, Yucheng Shi, Zongxia Li, Junyao Yang, Zhongzhi Li, Yue Yu, Haitao Mi, Dongruo Zhou, Leowei Liang
- **机构**: Tencent HY LLM Frontier × Indiana University / UMD / UGA / NUS
- **发表**: arXiv 预印本（2026-10-20，38 页 7 图 7 表含附录）
- **arXiv / DOI**: [arXiv:2610.27435](https://arxiv.org/abs/2610.27435)
- **代码**: 暂未在 arXiv 摘要披露官方仓库链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.27435`，见 [zotero/README.md](../../../zotero/README.md)）

长程终端 Agent 普遍面临高随机性导致的可靠性落差——同一模型在同一配置下第一次可能顺利做对，重跑却因细微错误沿长动作链与上下文传播而失手。**RiseHarness** 提出在**冻结底座模型权重**前提下迭代演化 Harness 的框架：专门筛选出同一配置下「既有成功轨迹又有失败轨迹」的临界（flippable）任务，把成功运行当成失败分析的直接参照对照；同时将外部 Agent 执行轨迹与内部运行时监控（runtime monitor）的 Harness 追踪对齐，经由 **Harness Handbook** 把重复出现的问题精准定位到命令执行、反馈传递、上下文管理或完成判定等跨任务共享源码机制；随后主动检索其他开源 Harness 框架的同类机制实现并适配到当前模型与执行协议中，通过行为检查与多轮重复评估确认净收益后作为下轮种子。RiseHarness 把「**特定执行模型**」视作 Harness 适配的基本单元，研究如何靠改良共享交互机制把模型已具备的潜能转化为稳定的跨任务可靠性。

**与主题的关系**: `Tencent HY LLM Frontier` 长程终端演进六连发之一，归属 [Agent/RSI](../) 方向 3「冻结权重 Harness 自改进」，与聚焦「跨题单次成功/失败对照」的 `RHI` / `TransHarness` 思路相近，但在机制层面引入内部 Harness 运行时监控与「跨开源框架采纳成熟实现」的工程闭环。

## 对我们的用处

- **优先抓取「时成时败临界题」做配对诊断**：全错题常缺可执行线索，而同配置下有时成功有时失败的题目直接暴露出可靠性短板，用成功轨迹反照失败分岔点最省诊断 Token。
- **跨开源 Harness 库检索借鉴实现**：演化器不必每次从零发明补丁，先通过类似 `Harness Handbook` 将故障定位到交互模块，再检索成熟框架里的久经考验模式做协议适配与回归核验。

## BibTeX

```bibtex
@article{wang2026harness,
  title={Harness Self-Evolution for Long-Horizon Terminal Agents},
  author={Wang, Ruhan and Shi, Yucheng and Li, Zongxia and Yang, Junyao and Li, Zhongzhi and Yu, Yue and Mi, Haitao and Zhou, Dongruo and Liang, Leowei},
  journal={arXiv preprint arXiv:2610.27435},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
