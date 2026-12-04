# Terminal-RSI: Recursive Self-Improving Terminal Agents via Recursive Self-Rewrite and Policy-Refine

- **论文**: Terminal-RSI: Recursive Self-Improving Terminal Agents via Recursive Self-Rewrite and Policy-Refine
- **作者**: Junyao Yang, Zongxia Li, Yucheng Shi, Zhongzhi Li, Ruhan Wang, Ruiwen Zhou, Haitao Mi, Shuicheng Yan, Leowei Liang
- **机构**: Tencent HY LLM Frontier × NUS（颜水成等）
- **发表**: arXiv 预印本（2026-10-15；v3 更新于 2026-10-30，26 页 16 图 5 表）
- **arXiv / DOI**: [arXiv:2610.22192](https://arxiv.org/abs/2610.22192)
- **代码**: 暂未在 arXiv 摘要披露官方仓库链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.22192`，见 [zotero/README.md](../../../zotero/README.md)）

对于终端长程 Agent 而言，如何把验证器返回变成高质量策略更新、并把零碎的中间进展推进为端到端完整解决是核心难点。腾讯混元前沿探索组联合 NUS 提出五阶段递归自改进框架 **Terminal-RSI**，交替运行已验证轨迹的 **Recursive Self-Rewrite（RSR）** 与携带评论家传承的强化学习 **Recursive Policy-Refine（RPR）**：1）提出 **TB-GAE（Turn-Boundary Skip-Observation GAE）**，在跨交互轮次进行折扣衰减的同时完整保留 token 级细粒度基线；2）以 **FDR（Family Dense Reward）** 跨任务族校准语义进展，并用 **SPR（Success-Prioritized Reward）** 在奖励空间把严格全对与有界部分 credit 明确隔离；3）用 **Warm-up Critic**、**递归评论家交接（recursive critic handoff）** 与分阶段学习率稳定衔接两类阶段。从 `Qwen3.8-27B` 起步经由 `RSR-1 → RPR-1 → RSR-2 → RPR-2` 五阶段递归演化得到 `Terminal-RSI-27B`：在 Terminal-Bench 2.1 达到 **86.52%**、Terminal-Bench Hard 达 **79.00%**、Terminal-Bench 3.0 达 **16.95%**、Terminal-Bench 4.0 达 **19.84%**；在 LHTB 上过程奖励由 **0.21 升至 0.37**（严格完成率从 **0/46 提至 5/46**），SWR100 成功率由 **3.00% 翻倍至 6.00%**。

**与主题的关系**: 归属 [Agent/RSI](../) 方向 4「Harness × 模型权重协同演化」，将先导工作 [Recursive-Self-Rewrite](../%5BArxiv%202610.02826%5D%20Recursive-Self-Rewrite%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) 从单轮 SFT 升级为多代「RSR 自重写蒸馏 ↔ RPR 评论家传承 PPO」递归自举引擎，并与 [LHTB-2.0](../../Evaluation-Benchmark/%5BArxiv%202610.14146%5D%20LHTB-2.0%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) 共同构建「过程密集评价 → 长程策略精炼」完整闭环。

## 对我们的用处

- **多轮 RL 的 Critic 继承与观测边界衰减设计**：做超长多轮工具调用 RL 时，普通 token-level GAE 易被冗长环境 observation 淹没或因跨代重置 Critic 产生初期崩溃；可参考 `TB-GAE`（跳过环境观测词保留轮边界衰减）+ `SPR`（严控部分进展奖不超过完全解决）+ `Critic Handoff`。

## BibTeX

```bibtex
@article{yang2026terminalrsi,
  title={Terminal-RSI: Recursive Self-Improving Terminal Agents via Recursive Self-Rewrite and Policy-Refine},
  author={Yang, Junyao and Li, Zongxia and Shi, Yucheng and Li, Zhongzhi and Wang, Ruhan and Zhou, Ruiwen and Mi, Haitao and Yan, Shuicheng and Liang, Leowei},
  journal={arXiv preprint arXiv:2610.22192},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
