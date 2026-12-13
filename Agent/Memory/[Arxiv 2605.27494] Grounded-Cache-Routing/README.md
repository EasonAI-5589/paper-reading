# Grounded Cache Routing for Retrieval-Augmented Generation: When Is It Safe to Reuse an Answer?

- **作者**　Syed Huma Shah
- **版本**　arXiv 预印本
- **原文**　[arXiv 2605.27494v1](https://arxiv.org/abs/2605.27494v1) · [预印本 PDF](https://arxiv.org/pdf/2605.27494v1)
- **资料**　[作者提供的实现](https://github.com/syedhumarahim/grounded-cache-router)

预印本第 3.3 节依次考虑查询相似度、证据重叠、版本一致以及当前证据能否支持旧答案。第 5 节比较各项检查的边际作用。仅按语义近似判断复用会忽略证据变化，保守的版本检查也会损失命中机会。

**与主题的关系**　[Memory](../README.md) · 在检索问答中用当前证据判断旧答案是否仍适用。

## 对我们的用处

分别报告旧答案仍正确且命中、错误地复用和本可复用却重新生成。证据检查本身使用的检索、模型与时间都要计入。

> 基础收录。结论来自所列论文及公开材料，未独立重跑模型。
