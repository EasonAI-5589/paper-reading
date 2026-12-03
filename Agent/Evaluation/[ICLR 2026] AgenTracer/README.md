# AgenTracer: Who Is Inducing Failure in the LLM Agentic Systems?

- **论文**: AgenTracer: Who Is Inducing Failure in the LLM Agentic Systems?
- **作者**: Guibin Zhang†, Junhao Wang†, Junjie Chen†, Wangchunshu Zhou, Kun Wang, Shuicheng Yan（NUS, CUHK, OPPO, NTU）
- **发表**: ICLR 2026 Poster（[OpenReview l05DseqvuD](https://openreview.net/forum?id=l05DseqvuD)）
- **arXiv / DOI**: [arXiv:2509.03312](https://arxiv.org/abs/2509.03312)（v2 2025-09-04）
- **项目 / 后续**: [项目主页](https://bingreeky.github.io/atracer/)（注：同团队后续扩展主动式多跳追踪器 `AgenTracer-v2` 已中稿 NeurIPS 2026 Poster，[OpenReview HyejvL5c6c](https://openreview.net/forum?id=HyejvL5c6c)）
- **Zotero**: 待补录（Zotero 启动后 `zot.py add-arxiv 2509.03312`）

针对多智能体长轨迹失败归因手工成本高、前沿推理模型直接判别准确率常低于 10% 的痛点，作者提出「**反事实重跑（Counterfactual Replay）+ 程序化故障注入（Programmatic Fault Injection）**」全自动标注流水线 **AgenTracer**，与轻量级专训归因模型 **AgenTracer-8B**。基于 `Who&When` 的「最早决定性错误」定义（满足在该步替换为理想修正动作 $a'_t$ 并重演后续轨迹即可使任务从失败反转为成功的最小时间步 $(i^*, t^*)$），团队采集 6 套多智能体框架（MetaGPT、AutoGen、Smolagents、AgentPrune、AFlow、OWL-Workforce）在编程（MBPP+、KodCode、Blackjack）、数学（MATH、GSM8K）与通用任务（GAIA、HotpotQA）上的 4,655 条轨迹，由 `DeepSeek-R1` 驱动反事实重跑（失败集 $\mathcal{D}^-$）与注入扰动（成功集 $\mathcal{D}^+$）构建 **TracerTraj-2.5K**（2,476 条，含 1,288 编程 / 630 数学 / 558 通用），并用动态裁剪 GRPO + 格式门控多粒度奖励（Agent 级 0/1 命中 + Step 级高斯时间核平滑衰减）微调 `Qwen3-8B`。在未见过的 `Who&When` 基准上，`AgenTracer-8B` 在 Handcraft 子集（`w/ G` 与 `w/o G`）取得 **69.10% / 63.82%**（Agent 级）与 **20.68% / 20.68%**（Step 级），超越 `Gemini-2.5-Pro`（Agent `51.72%`，Step `9.72/6.90%`）与 `Claude-Sonnet-4`（Agent `56.90/50.00%`）；在 TracerTraj-Math `w/o G` 下 Step 级达 **57.63%**。将 `<think>` 归因诊断反馈给现有多智能体系统连跑 3 轮试错，`OWL + GAIA` 提升 **+4.8%**、`MaAS + MATH-500` 提升 **+14.21%**（而同期 GPT-4.1 CRITIC 反而下降）。

**与主题的关系**: 「通过逐步替换为修正动作并重跑以定位最早决定性错误步」的经典因果归因与反事实重放范式代表作（ICLR 2026）。

## 对我们的用处

- 「在失败轨迹中逐步替换动作并重跑以检验决定性步骤」已被本文及 `Who&When` 等确立为既有标准归因范式，后续做失败分析研究应直接引用该做法并在此基础上聚焦新的切入维度（如错因类型拆分、跨模型/跨领域或文档干预）。
- 实验表明「直接向归因器暴露参考答案 $G$ 有时反而降低归因准确率」（如 `Claude-Sonnet-4` 在 TracerTraj-Math 上 `w/ G` 46.03% 低于 `w/o G` 50.79%），设计诊断实验提示词时需防范标准答案诱发的 hindsight 捷径干扰。
- **方法差异提示**：本文输出止步于「哪个 Agent、哪一步」，未按可修复性对错误原因分类，也未对比「无干预原样重跑」的自然恢复率或专家书写指引对照。

## BibTeX

```bibtex
@inproceedings{zhang2026agentracer,
  title={AgenTracer: Who Is Inducing Failure in the LLM Agentic Systems?},
  author={Zhang, Guibin and Wang, Junhao and Chen, Junjie and Zhou, Wangchunshu and Wang, Kun and Yan, Shuicheng},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026},
  url={https://openreview.net/forum?id=l05DseqvuD}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
