# EconGym: A Scalable AI Testbed with Diverse Economic Tasks

- **论文**: EconGym: A Scalable AI Testbed with Diverse Economic Tasks
- **作者**: Qirui Mi, Qipeng Yang, Zijun Fan, Wentian Fan, Heyang Ma, Chengdong Ma, Siyu Xia, Bo An, Jun Wang, Haifeng Zhang
- **机构**: 中国科学院自动化研究所、北京大学、南洋理工大学（NTU）、UCL 等
- **发表**: arXiv 预印本（2025-06-13）
- **arXiv / DOI**: [arXiv:2506.12110](https://arxiv.org/abs/2506.12110)
- **代码**: —
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2506.12110`）

构建面向 AI 经济研究的可扩展模块化测试床，在严谨经济学建模基础上实现 **11 类异质经济角色**（家庭、企业、银行、政府等）及其交互机制，覆盖 **25+ 项经济任务**（含财政、养老金与货币政策协同、人口结构变迁与多政府协调），支持灵活组合 RL、LLM 与经典经济学方法并扩展至 **1 万名主体**。实验发现，结合经典经济学先验引导的混合 AI 策略在复杂多政策协调任务上显著优于纯黑盒方法。

**与主题的关系**: 面向 EWM **L5 多政策协同与标准化评测**的核心开源风格测试床，也是同一核心作者组后续提出同名作 `Economic World Model`（`arXiv:2611.32663`）的重要前作。

## 对我们的用处

- 提供“11 类角色 × 25+ 经济任务 × 万级规模”的标准化环境接口设计参考，便于在统一基准上横向比较 RL、LLM 与混合经济智能体。
- “经典经济学方法引导 AI 策略在复杂场景最优”的实证结论，对设计混合式 EWM（结构方程 + 学习策略）很有指导意义。

## BibTeX

```bibtex
@article{mi2025econgym,
  title={EconGym: A Scalable AI Testbed with Diverse Economic Tasks},
  author={Mi, Qirui and Yang, Qipeng and Fan, Zijun and Fan, Wentian and Ma, Heyang and Ma, Chengdong and Xia, Siyu and An, Bo and Wang, Jun and Zhang, Haifeng},
  journal={arXiv preprint arXiv:2506.12110},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
