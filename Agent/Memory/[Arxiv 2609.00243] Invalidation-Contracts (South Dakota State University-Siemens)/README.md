# Invalidation Contracts for Cross-Episode Agent Memory

- **作者**　Michael Wu, Arquimedes Canedo
- **主要机构**　South Dakota State University、Siemens
- **版本**　arXiv 预印本
- **原文**　[arXiv 2609.00243v1](https://arxiv.org/abs/2609.00243v1) · [PDF](https://arxiv.org/pdf/2609.00243v1)

API 返回的修复建议可以缓存。作者比较逐次重新推断、按表失效和按行失效。细粒度规则能保留同表内无关条目。第 4.1 节按行定义的参照标准与服务端提供的精确依赖是理解其结果的前提。

**与主题的关系**　[Memory](../README.md) · 用服务端版本与依赖范围决定跨轮缓存的修复建议何时失效。

## 对我们的用处

先列出环境确实暴露的版本信号。若真实应用没有逐行依赖标签，把能看到这些标签的方法单列为理想参照，并比较只用文件版本的规则。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。
