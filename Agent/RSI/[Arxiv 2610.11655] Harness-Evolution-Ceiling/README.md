# Harness Evolution Hits a Ceiling: When Weight Training Should Begin

| 元信息 | |
|---|---|
| **标题** | Harness Evolution Hits a Ceiling: When Weight Training Should Begin |
| **作者** | Yuan Tian, Bing Hu, Hao Wang, Binghang Lu, Fang Wu |
| **机构** | **UC Berkeley** 等 |
| **发表** | arXiv 预印本（2026-10-08） |
| **arXiv** | [arXiv:2610.11655](https://arxiv.org/abs/2610.11655) |
| **代码 / 资源** | 原文摘要未列代码仓 |
| **类型** | Harness 与权重协同边界诊断（Process vs Content） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-03 基于 arXiv 官方元数据与完整摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

系统拆解「什么时候该改 Harness、什么时候必须训权重」：按首个触发信号把失败轨迹分为 **Process Failures（调用受阻、死循环、步数耗尽）** 与 **Content Failures（交了方案但内容质量差）**。在 DeepPlanning 上，Harness 演化将 `Qwen3.5-4B` 留出分从 `0.16→0.30`（交付率 `55%→90%`）、`9B` 从 `0.32→0.44`，主要修的是流程错；用演化后轨迹训 LoRA 可在原 Harness 下各再加 `+0.13`（9B 单靠 LoRA 即追平全演化线并将内容错从 1/4 压至 1/20；打乱答案的安慰剂 LoRA 低于基座）。在 WebArena-Lite（`+0.09`）上收益留在环境观测侧、LoRA 不叠加。提出两次「先诊断再干预」法则。

## 对我们的用处

- **判断 Harness 天花板的直接尺子**：先看失败构成决定动 Harness 还是动权重，再看被采纳的编辑改了什么决定哪些增益能靠 LoRA 内化。

## BibTeX

```bibtex
@article{tian2026harness_ceiling,
  title={Harness Evolution Hits a Ceiling: When Weight Training Should Begin},
  author={Yuan Tian and Bing Hu and Hao Wang and Binghang Lu and Fang Wu},
  journal={arXiv preprint arXiv:2610.11655},
  year={2026},
  url={https://arxiv.org/abs/2610.11655}
}
```
