# FeatureLoop: Benchmarking Coding Agents under Evolving Requirements

- **论文**: Benchmarking Coding Agents under Evolving Requirements
- **作者**: Jia Feng, Alyssa Wu, Cuiyun Gao, Yunlong Wang, Songyuanyi Lu, Zhichao Hu
- **机构**: **Tencent Hunyuan** × The Chinese University of Hong Kong (CUHK) × Harbin Institute of Technology (HIT)
- **发表**: arXiv 预印本（v1 2026-10-26，v2 2026-10-29，51 页含附录）
- **arXiv / DOI**: [arXiv:2610.35488](https://arxiv.org/abs/2610.35488)
- **Zotero**: 待补录（本机 Zotero 未启动，启动后 `zot.py add-arxiv 2610.35488`，见 [zotero/README.md](../../../zotero/README.md)）

真实软件工程中，需求往往从粗糙草稿起步，随着用户试用实现再多轮追加或修正；仅凭静态单轮需求下的“最终一次通过”无法刻画编码智能体在持续协作中的可靠性。腾讯混元联合港中大、哈工大团队推出 **FeatureLoop**：从 **34 个真实代码仓库**（横跨 **5 种主流编程语言**、**7 类软件形态**）人工精审构建 **61 道持久工作区演进任务**，每道任务围绕同一研发目标经历两类交互反馈循环——**演进反馈（evolution feedback，追加或澄清需求）**与**完成反馈（completion feedback，指出已声明需求的功能失效）**——并采用累积式可执行检查同时跟踪「新特性达成、历史故障修复、既有功能无回归保留」三项指标。在 **12 个前沿模型**上的评测表明：即便配合双反馈环，最强模型也仅完成 **72.1%** 的任务；更关键的是，所有模型在已暴露失败的阶段里，**在两次纠偏修订内成功恢复的比例平均仅 15.4%**，普遍暴露出不完全修复（incomplete repairs）、改新坏旧的功能回归（regressions），以及各模型在反馈利用率与 Token 效率上的显著分化。

**与主题的关系**: 在 [Agent/Evaluation-Benchmark](../) 中补全了「静态仓库从零生成（[NL2Repo-Bench](../%5BICML%202026%5D%20NL2Repo-Bench%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/)）/ 静态 GitHub Issue 修复（`SWE-bench`）→ 多轮需求动态演进与防回归维护」的关键缺口。

## 对我们的用处

- **评估交互式编码 Harness 必须测「累积回归率 + 两次纠偏内恢复率」**：真实工程里 Agent 最常见的翻车不是首轮写不出，而是在收到用户新需求或报错后改崩原有功能；FeatureLoop 的累积检查协议可直接用来验证代码/Skill 演进时的回归防护门控。
- **补充多轮协作人机干预效率基准**：15.4% 的两轮内修复恢复率暴露出当前编码智能体难以从用户失败反馈中做精准局部修补，适合作为验证失败归因器（如 `AgenTracer-v2`）与持久行为契约（如 `Self-Regression-Test`）真实提效的硬评测集。

## BibTeX

```bibtex
@article{feng2026featureloop,
  title={Benchmarking Coding Agents under Evolving Requirements},
  author={Feng, Jia and Wu, Alyssa and Gao, Cuiyun and Wang, Yunlong and Lu, Songyuanyi and Hu, Zhichao},
  journal={arXiv preprint arXiv:2610.35488},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
