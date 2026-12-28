# LiveTradeBench: Seeking Real-World Alpha with Large Language Models

- **论文**: LiveTradeBench: Seeking Real-World Alpha with Large Language Models
- **作者**: Haofei Yu, Fenghai Li, Jiaxuan You
- **机构**: UIUC（ulab-uiuc）
- **发表**: **ICLR 2026**（arXiv 2025-11-05，16 页）
- **arXiv / 链接**: [arXiv:2511.03628](https://arxiv.org/abs/2511.03628) · [GitHub (ulab-uiuc/live-trade-bench)](https://github.com/ulab-uiuc/live-trade-bench)

**LiveTradeBench** 直击静态金融基准缺乏真实动态不确定性与前瞻泄露风险的问题，设计实时在线交易评测环境，遵循三大原则：① **实时价格与新闻流**（消除离线回测与信息泄露）；② **多资产组合配置抽象**（从单标的买卖扩展到百分比仓位分配与风险管理）；③ **双结构异构市场**（美股与 **Polymarket 预测市场**）。基于 **21 个 LLM 的 50 天实盘流评测**发现：高 LMArena 排名并不等价于更强交易结果；不同模型呈现出鲜明的风险偏好与推理风格；部分 LLM 能有效吸收实时信号动态调仓。

**与主题的关系**: 动态在线交易与预测市场决策评测代表作，与 [Hedge-Bench](../%5BArxiv%202606.03918%5D%20Hedge-Bench%20%28Trata%29/)、[FinMem](../%5BarXiv%202311.13743%5D%20FinMem/) / [FinAgent](../%5BarXiv%202402.18485%5D%20FinAgent%20%28NTU-NUS-%E6%B5%99%E5%A4%A7%29/) 形成静态→历史快照→实时流的三级对照。

## 对我们的用处

- 为金融与交易 Agent 提供了完全无前瞻泄露的实时流式组合评估协议（同时覆盖股票与预测市场），适合作为通用排行榜之外的动态决策校准器。

## BibTeX

```bibtex
@inproceedings{yu2026livetradebench,
  title     = {LiveTradeBench: Seeking Real-World Alpha with Large Language Models},
  author    = {Yu, Haofei and Li, Fenghai and You, Jiaxuan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  note      = {arXiv:2511.03628}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
