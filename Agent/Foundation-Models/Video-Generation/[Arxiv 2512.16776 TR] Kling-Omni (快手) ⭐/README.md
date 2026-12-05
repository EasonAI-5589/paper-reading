# Kling-Omni Technical Report (附多模态理解栈总结 2611.04916)

- **论文**: Kling-Omni Technical Report
- **作者**: Kling Team, Jialu Chen, Yuanzheng Ci, Xiangyu Du 等（共 68 位）
- **机构**: 快手
- **发表**: arXiv 预印本 / 技术报告（2025-12-18；附 `2611.04916` 于 2026-11-03）
- **arXiv / DOI**: [arXiv:2512.16776](https://arxiv.org/abs/2512.16776)
- **代码**: 暂未在 arXiv 摘要披露代码链接（附系统洞察报告 [arXiv:2611.04916](https://arxiv.org/abs/2611.04916)）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2512.16776`，见 [zotero/README.md](../../../../zotero/README.md)）

快手可灵团队发布的端到端多模态视频生成、编辑与推理统一底座 `Kling-Omni`，以及 2026-11 姊妹总结报告 *Behind Video Generation*（`2611.04916`）：打破生成/编辑/理解割裂，支持文本、多图参考与视频上下文统一编码；更关键的是 `2611.04916` 直指视频生成的瓶颈已从像素渲染转移到**语义控制**：提出用共用 `Kling-MLLM` 统一数据标注（Reference-Grounded Captioning 明确参考绑定）、Prompt 增强（Basic/Agentic PE + 生成器闭环 RL）、基于**感知训练（而非纯语言强弱）**构造文本编码器，以及用可解释 Critique + 快速决策双奖励模型抑制刷分捷径。

**与主题的关系**: 国内一线商用视频生成底座另一极（对标字节 [Seedance 2.0](../%5BArxiv%202604.14148%20TR%5D%20Seedance-2.0%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)）；其姊妹篇对「数据-条件化-奖励模型防刷分」全栈经验的复盘极具工程含金量。

## 对我们的用处

- **视频生成瓶颈在语义控制而非渲染**：`Reference-Grounded Captioning` + 生成器闭环 PE-RL + 双奖励防作弊，做可控视频或具身合成数据时可直接复用整条理解栈思路。

## BibTeX

```bibtex
@article{kling2025omni,
  title={Kling-Omni Technical Report},
  author={{Kling Team}},
  journal={arXiv preprint arXiv:2512.16776},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
