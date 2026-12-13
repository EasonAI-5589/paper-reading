# When Agent Context Goes Stale: Incoherence in Volatile Agent Context

- **作者**　Yingying Liu, Junzhou Fang, Chenxiong Qian
- **主要机构**　香港大学
- **版本**　arXiv 预印本
- **原文**　[arXiv 2610.05281v2](https://arxiv.org/abs/2610.05281v2) · [PDF](https://arxiv.org/pdf/2610.05281v2)

Concord 在工具观察和可变数据源之间维护关联。作者构造了由 HotpotQA 衍生的 40 项文件变动任务，三种受测模型均恢复 40/40（表 1）。该计数只适用于构造出的文件变动与恢复条件。

**与主题的关系**　[Memory](../README.md) · 把上下文中的工具观察与随后会变化的文件来源连接起来。

## 对我们的用处

将文件内容是否改变、旧观察是否失效、答案是否需要改写分开判定。真实仓库里还要覆盖依赖文件、无关改动和仅更新注释等负例。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。
