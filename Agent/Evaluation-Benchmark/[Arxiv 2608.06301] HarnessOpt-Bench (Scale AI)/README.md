# HarnessOpt-Bench: Evaluating LLMs at Harness Optimization

- **论文**: HarnessOpt-Bench: Evaluating LLMs at Harness Optimization
- **作者**: Varun Ursekar, Apaar Shanker, Yash Maurya, Shehab Yasser, Vijay S. Kalmath, Veronica Chatrath, Yuan Xue
- **机构**: Scale AI
- **发表**: arXiv 预印本（2026-08-06；v2 更新于 2026-11-30）
- **arXiv / DOI**: [arXiv:2608.06301](https://arxiv.org/abs/2608.06301)
- **代码 / 数据**: [scaleapi/vero](https://github.com/scaleapi/vero/tree/main)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2608.06301`，见 [zotero/README.md](../../../zotero/README.md)）

Agent 系统的真实表现不仅由模型权重决定，也受外层 Harness（提示词、工具接口、控制流、记忆与编排代码）深刻塑造，使得「**由 AI 自动优化 Agent Harness**」既成为提升系统上限的路径，也成为评测模型自身高阶工程能力的新赛道。Scale AI 推出 **HarnessOpt-Bench**（仓库 `vero`），提供一个完全沙盒化的端到端 Harness 优化评测环境：充当**优化器**的前沿大模型运行在编码 Harness 内部，受固定预算与「昂贵且具随机性的任务评测」双重约束，反复编辑并评估目标 Agent 的 Harness，最终提交最优候选在**留出测试分区**计算相对起始基线的归一化增益。作者评测 **5 个前沿模型**在两套共享框架与各自原生编码 Harness 下优化 **4 项下游任务**（每条件独立 3 次）：10 对模型两两对比中有 **7 对呈现清晰差距**，且当把优化产出的最终 Harness 换放到**两个未见过的目标执行模型**上运行时，优化器排名结论依然成立；此外，原生编码 Harness 相较共享框架并未显现稳定优势，最终涨幅高度受制于任务特性与基线起点强弱。

**与主题的关系**: 在 [Agent/Evaluation-Benchmark](../) 中与 ByteDance Seed 的 [HarnessDev](../%5BArxiv%202609.01437%5D%20HarnessDev%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) 一道把评测维度从“运行给定 Harness 解题”升级为“评测模型改进 Harness 的元工程能力”；前者偏静态沙盒重算与优化器横向打榜，后者偏从零创建与跨执行器泛化。

## 对我们的用处

- **评估不同 LLM 当「元代码演化器」选型基准**：在各类 RSI / Meta-Harness 工作流里选用哪家模型扮演 outer-loop 诊断与改写器时，可参照 `HarnessOpt-Bench` 跨 3 次随机重跑 + 更换下游未见目标模型的评测协议，检验优化器是否真正在发现通用工程规律。
- **注意随机评测方差与多次独立重复（3 runs）底线**：针对目标环境具随机性的 Harness 优化基准，单轮跑分极易误导排序，必须像本书一样按多 seed 独立重复报告留出分区归一化收益。

## BibTeX

```bibtex
@article{ursekar2026harnessopt,
  title={HarnessOpt-Bench: Evaluating LLMs at Harness Optimization},
  author={Ursekar, Varun and Shanker, Apaar and Maurya, Yash and Yasser, Shehab and Kalmath, Vijay S. and Chatrath, Veronica and Xue, Yuan},
  journal={arXiv preprint arXiv:2608.06301},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
