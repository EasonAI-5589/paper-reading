# MaD-RSI: Model-as-Data for Recursive Self-Improvement of Agent Harnesses

| 元信息 | |
|---|---|
| **标题** | MaD-RSI: Model-as-Data for Recursive Self-Improvement of Agent Harnesses |
| **作者** | Yu Cui, Hong He, Ruiqing Yue, Sicheng Pan, Zhuoyu Sun, Yifei Liu, Ting Li, Wenzhuo Zhu, Baohan Huang, Haibin Zhang, Cong Zuo |
| **机构** | BIT · Tsinghua University · CAS 等 |
| **发表** | arXiv 预印本（2026-10-20） |
| **arXiv** | [arXiv:2610.28201](https://arxiv.org/abs/2610.28201) |
| **代码 / 资源** | 原文摘要未列代码仓 |
| **类型** | 跨模型共享 Harness RSI（Model-as-Data） |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-03 基于 arXiv 官方元数据与完整摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

指出传统 Harness RSI 针对单一模型优化会产生严重过拟合耦合、换模型即失效且重训昂贵。**MaD-RSI** 提出 **Model-as-Data** 视角：不再把多模型差异留到测试期做泛化检查，而是直接把**多个异构 LLM 的差异化失败轨迹当作训练证据**共同优化一套共享 Harness，并提出两项跨模型互补评测指标，在多数据集与多模型上同时提升跨模型泛化并降低优化成本。

## 对我们的用处

- **治 Harness 过拟合单模型**：如果我们做通用或跨模型基准/Harness 演化，直接把多家族模型的互补失败轨迹混入优化输入，比单模型搜完再测迁移稳得多。

## BibTeX

```bibtex
@article{cui2026mad_rsi,
  title={MaD-RSI: Model-as-Data for Recursive Self-Improvement of Agent Harnesses},
  author={Yu Cui and Hong He and Ruiqing Yue and Sicheng Pan and Zhuoyu Sun and Yifei Liu and Ting Li and Wenzhuo Zhu and Baohan Huang and Haibin Zhang and Cong Zuo},
  journal={arXiv preprint arXiv:2610.28201},
  year={2026},
  url={https://arxiv.org/abs/2610.28201}
}
```
