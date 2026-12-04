# Agentic Harness Engineering: Observability-Driven Automatic Evolution of Coding-Agent Harnesses

- **论文**: Agentic Harness Engineering: Observability-Driven Automatic Evolution of Coding-Agent Harnesses
- **作者**: Jiahang Lin, Shichun Liu, Chengjun Pan, Lizhi Lin, Shihan Dou, Zhiheng Xi, Xuanjing Huang, Hang Yan, Zhenhua Han, Tao Gui, Yu-Gang Jiang
- **机构**: Fudan University、Peking University、Shanghai Qiji Zhifeng（奇绩智峰，NexAU-AHE）
- **发表**: arXiv 预印本（2026-04-28；v5 更新于 2026-11-22）
- **arXiv / DOI**: [arXiv:2604.25850](https://arxiv.org/abs/2604.25850)
- **代码**: [china-qijizhifeng/agentic-harness-engineering](https://github.com/china-qijizhifeng/agentic-harness-engineering)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2604.25850`，见 [zotero/README.md](../../../zotero/README.md)）

自动化演化编程 Agent 的 Harness 长期停留在手工调参，核心卡在三点：跨可编辑组件的异构动作空间、淹没关键信号的海量原始轨迹 Token、以及每次编辑效果难以准确归因。**Agentic Harness Engineering（AHE / NexAU-AHE）** 围绕三项匹配的**可观测性支柱**搭建闭环演化系统：1）**组件可观测性（Component Observability）**：为每个可编辑 Harness 模块赋予显式、可独立回滚的文件级代码表示；2）**经验可观测性（Experience Observability）**：将数百万原始轨迹 Token 蒸馏成可逐层下钻（drill-down）的紧凑证据语料库供演化 Agent 消费；3）**决策可观测性（Decision Observability）**：强制每次编辑附带自我声明的效果预测并在下一轮任务级结果上对照核验，把修改变成可证伪契约而非盲目试错。经 10 轮 AHE 迭代，Terminal-Bench 2 `pass@1` 从 **69.7% 提升至 77.0%**，超越人工精调框架 Codex-CLI（71.9%）及自进化基线 ACE、TF-GRPO；冻结演化产出的 Harness 无需重演即可泛化迁移——在 SWE-bench Verified 上以少 **12%** Token 登顶总成功率，且在 Terminal-Bench 2 上为三个跨家族替代模型带来 **+5.1 至 +10.1 pp** 增益。消融定位表明真正可跨模型迁移的收益来自**工具、中间件与长期记忆结构**，而非系统提示词里的散文式策略。

**与主题的关系**: 归属 [Agent/RSI](../) 方向 3「冻结权重 Harness 自改进」，是 `RRSI`、`Harness²` 等后续代表作对齐的头号自动化 Harness 基线，并与 [Demystifying Autoresearch Harness](../../Harness/%5BArxiv%202611.28244%5D%20Demystifying-Autoresearch-Harness%20%28%E6%B8%AF%E7%A7%91%E5%A4%A7-NTU-NVIDIA%29/) 互相印证结构组件优于散文提示词。

## 对我们的用处

- **把每轮 Harness 编辑变成「预测—核验」可证伪契约**：自动改写工作流或工具逻辑前显式写明预期修复哪几题、下一轮立刻按题级结果对账，可大幅减少盲目试错并方便回滚坏改写。
- **分层下钻轨迹语料 + 结构组件优先演化**：直接喂百万级全量日志或只改 system prompt 性价比低；演化火力应聚焦可复用的文件级工具定义、中间件与长期记忆组件，配合分层证据索引给演化器按需下钻。

## BibTeX

```bibtex
@article{lin2026agentic,
  title={Agentic Harness Engineering: Observability-Driven Automatic Evolution of Coding-Agent Harnesses},
  author={Lin, Jiahang and Liu, Shichun and Pan, Chengjun and Lin, Lizhi and Dou, Shihan and Xi, Zhiheng and Huang, Xuanjing and Yan, Hang and Han, Zhenhua and Gui, Tao and Jiang, Yu-Gang},
  journal={arXiv preprint arXiv:2604.25850},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
