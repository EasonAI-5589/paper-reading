# The Memory Trust Gap: Reliance on Stale Evidence Across Model Scales in LLM Agents

- **作者**　Jundong Hu, Shekar Ramachandran
- **主要机构**　PayPal AI
- **版本**　arXiv 预印本
- **原文**　[arXiv 2609.01852v2](https://arxiv.org/abs/2609.01852v2) · [PDF](https://arxiv.org/pdf/2609.01852v2)

研究在 Qwen3 的四种规模上比较两个受控任务集。一个需要历史信息，另一个把与旧记忆冲突的当前证据直接提供给代理。评测观察动作是否采用过时的值，进一步比较提示和预先消解冲突等条件。

**与主题的关系**　[Memory](../README.md) · 在确需记忆与旧记忆冲突两种条件下区分有益使用和盲目信任。

## 对我们的用处

用仍有效和已失效的旧记录构成成对测试，同时惩罚盲从和一律忽略。静态提供当前证据与由系统自行发现状态变化有不同的信息条件。

> 当前仅完成基础收录。文中数据来自论文或公开制品，未独立复现实验。
