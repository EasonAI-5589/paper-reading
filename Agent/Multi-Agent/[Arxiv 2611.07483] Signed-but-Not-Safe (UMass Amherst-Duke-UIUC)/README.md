# Signed but Not Safe: Requirement Integrity in Multi-Agent LLM Handoffs

- **作者**　Xiaobo Chen, Genliang Zhu, Ziyuan Wang, Chu Wang
- **主要机构**　UMass Amherst、Duke、UIUC
- **版本**　arXiv 预印本
- **原文**　[arXiv 2611.07483v2](https://arxiv.org/abs/2611.07483v2) · [PDF](https://arxiv.org/pdf/2611.07483v2)
- **资料**　[代码与数据](https://github.com/xiaobo-coder/signed-but-not-safe)

作者在合成、可精确判分的任务中比较自由文本、结构化字段与签名要求清单。清单记录原始引文和可检查的谓词，合并时做确定性核对。原文同时说明抽取出错与传递阶段改写是两种不同的错误。

**与主题的关系**　[Multi-Agent](../README.md) · 将用户要求转换成可核对的清单，再验证合并结果。

## 对我们的用处

验证时逐条回查原始要求，记录抽取覆盖率与最终可行性。格式完整的清单仍可能漏掉一开始就没抽出的条件。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。
