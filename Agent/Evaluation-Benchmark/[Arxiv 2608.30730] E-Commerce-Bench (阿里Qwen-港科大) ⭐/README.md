# E-Commerce Bench: Evaluating LLM Agents on Long-Horizon Autonomous Business Operation

- **论文**: E-Commerce Bench: Evaluating LLM Agents on Long-Horizon Autonomous Business Operation
- **作者**: Wei Fan, Xinjie Shen, Xudong Guo, Jianhong Tu 等（含 Yangqiu Song, Dayiheng Liu）
- **机构**: 阿里Qwen-港科大
- **发表**: arXiv 预印本（2026-08-31，Alibaba Qwen × HKUST）
- **arXiv / DOI**: [arXiv:2608.30730](https://arxiv.org/abs/2608.30730)
- **代码**: [github.com/QwenLM/E-CommerceBench](https://github.com/QwenLM/E-CommerceBench)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2608.30730`，见 [zotero/README.md](../../../zotero/README.md)）

阿里 Qwen 与港科大开源的 365 天超长程自主电商经营与多轮议价基准 `E-Commerce Bench`（`2026-08`）。Agent 在全年并发经营多家网店，历经大促、自然灾害与供应链冲击，需自主市场调研、与供应商多轮议价补货、定价、履约与管现金流。极具巧思的工程设计是**“确定性博弈内核 + LLM 自然语言外壳”**：买家需求与退货走固定模型，供应商让步与定价由确定性谈判内核裁定、**LLM 仅作语言润色**，保证完全可复现。7 维评测 18 个前沿模型：`GPT-5.6 Sol` 把 10 万本金赚到 **1,431,425** 却在反欺诈排第 **16/18**；开源中 `Qwen3.8-Max-Preview` 赚 `416,252`（胜 GLM 5.2 +38%），展现最强跨季议价学习。

**与主题的关系**: 与 [EcoGym](../%5BNeurIPS%202026%5D%20EcoGym%20%28OPPO%29%20%E2%9C%85/)（365 天 POMDP 长程经济环境）同赛道互补，同时是后续 Qwen 自研环境合成工作 [VHD-Play](../../Harness-RSI/%5BArxiv%202609.27321%5D%20VHD-Play%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 的关键外推测试床。

## 对我们的用处

- **确定性内核 + LLM Verbalizer**：既保留自然语言多轮谈判真实感，又 100% 锁死底层经济规则复现性；多目标雷达图（盈利 vs 反欺诈 16/18）避免单看盈利掩盖风险。

## BibTeX

```bibtex
@article{fan2026ecommerce,
  title={E-Commerce Bench: Evaluating LLM Agents on Long-Horizon Autonomous Business Operation},
  author={Fan, Wei and Shen, Xinjie and Guo, Xudong and others},
  journal={arXiv preprint arXiv:2608.30730},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
