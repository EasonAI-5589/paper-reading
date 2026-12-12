# System Optimizations for Cost-Efficient Agent Harnesses

- **论文地址**: https://arxiv.org/abs/2611.12122
- **代码 / 项目主页**: 暂未在论文首页披露代码链接（提出了跨 Claude Code / Codex 的统一插桩平台 `Agency`）
- **发布日期 / 机构**: 2026-11，UC Berkeley / Northwestern University / UIUC
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Serving-KV](../README.md) 中**位于 Harness 与推理 API 之间的跨框架成本系统优化层（`Agency`）**，从「请求形态与上下文生命周期」侧面与 [Agent/Harness](../../../../Agent/Harness-RSI/) 互为上下游。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

系统剖析真实 Claude Code / Codex 长轨迹中 Token 成本累积瓶颈，提出透明插桩层 **Agency** 与 5 项上下文/工具系统优化，在不改模型且不掉准确率的前提下直接砍掉高达 **35%** 账单成本。

## 核心机制与主要结论

- **真实轨迹成本归因 5 大发现**：即使开启 Prefix Caching，重读既有上下文仍占总账单高达 **73%**；长轨迹成本是短轨迹 **10–100×**；高频工具调用在相同 token 下因打破缓存/增轮次引发高达 **26×** 成本放大；Agent 平均仅消费 **27%** 的工具输出字符。
- **Agency 透明插桩抽象**：作为 HTTP/工具调用中间层无缝挂接 Claude Code、OpenAI Codex 等现成 Harness，把结构化压缩、惰性工具裁剪与冗余探索去重做成可插拔策略。
- **真实 Coding/Retrieval 评测**：在 100 道软件工程题（SWE-Bench / SWE-Bench Pro / Terminal-Bench 2）与 100 道文档检索题（OfficeQA Pro）跨 Opus/Sonnet/GPT-6 等前沿模型上，不损失正确率下实现最高 **35%** 端到端费用削减。

## 对我们的用处

- 给出多轮编码 Agent「为什么贵（73% 重读缓存命中区外 + 工具输出 73% 无效噪声）」的最硬核实证数据，对长上下文视觉/文本 Token 压缩与 Harness 上下文工程都有极高指导价值。

## BibTeX

```bibtex
@article{park2026agency,
  title={System Optimizations for Cost-Efficient Agent Harnesses},
  author={Park, Jongseok and Yu, Jiaxiang and Zhou, Eric and Hong, Tony and Kim, Sunga and Afifi, Yusuf and Wong, Ian and Stoica, Ion and Cheung, Alvin},
  journal={arXiv preprint arXiv:2611.12122},
  year={2026}
}
```
