# Agentic-J: An AI Agent for Biological Microscopy Image Analysis

- **论文**: Agentic-J: An AI Agent for Biological Microscopy Image Analysis
- **作者**: Lukas Johanns, Marilin Moor, Davide Panzeri, Yu Zhou, Xinyi Chen, Nora F. K. Pauly, Zixuan Pan, Matthias Gunzer, Andreas Müller, Yiyu Shi, Hedi Peterson, Jianxu Chen（共 12 人）
- **机构**: ISAS Dortmund (AMBIOM) 等
- **发表**: arXiv 预印本，v1 2026-06-01（[arXiv:2606.02080](https://arxiv.org/abs/2606.02080)）；arXiv 注释为 Cell Biology at Scale 2026 海报
- **项目**: [mmv-lab.github.io/Agentic-J](https://mmv-lab.github.io/Agentic-J/)
- **Zotero**: 未登记（2026-12-03 Eason 定暂不用 Zotero）

Agentic-J 是装在容器里的多智能体助手，主要面向 ImageJ/Fiji。生物学家用自然语言描述分析任务，从细胞核分割、细胞追踪到多条件定量；Agent 生成可执行脚本，并按带文档的项目结构组织，每个分析决定都能追溯，整个流程可以复现或分享。子智能体分别负责插件管理、代码生成、调试、质量检查和统计报告。论文介绍了系统设计、真实显微图像分析流程和技术实现。

**与主题的关系**: 生物图像分析方向的专用 Agent，代表「把一个专业软件生态包成多智能体分工」的做法。

## 对我们的用处

- 给 ImageJ/Fiji 这类专业软件写工具或 MCP 接口时的参照：按插件管理、代码生成、调试、质检、统计拆子智能体，产出落成可复现的项目目录。
- 可与 [Biomni](../%5BScience%202026%5D%20Biomni%20%28Stanford-Harvard%29%20%E2%9C%85%E2%AD%90/) 的「通用 Agent + 大工具库」路线对照：专用软件深度集成和通用资源检索怎么取舍。

## BibTeX

```bibtex
@misc{johanns2026agenticj,
  title={Agentic-J: An AI Agent for Biological Microscopy Image Analysis},
  author={Johanns, Lukas and Moor, Marilin and Panzeri, Davide and Zhou, Yu and Chen, Xinyi and Pauly, Nora F. K. and Pan, Zixuan and Gunzer, Matthias and M{\"u}ller, Andreas and Shi, Yiyu and Peterson, Hedi and Chen, Jianxu},
  year={2026},
  eprint={2606.02080},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录：只读了摘要，全文未读。
