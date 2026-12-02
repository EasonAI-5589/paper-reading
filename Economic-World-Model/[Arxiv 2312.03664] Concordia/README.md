# Concordia: Generative Agent-Based Modeling Grounded in Physical, Social, or Digital Space

- **论文**: Generative agent-based modeling with actions grounded in physical, social, or digital space using Concordia
- **作者**: Alexander Sasha Vezhnevets, John P. Agapiou, Avia Aharon, Ron Ziv, Jayd Matyas, Edgar A. Duéñez-Guzmán, William A. Cunningham, Simon Osindero, Danny Karmon, Joel Z. Leibo
- **机构**: Google DeepMind、University of Toronto
- **发表**: arXiv 预印本（2023-12-06）
- **arXiv / DOI**: [arXiv:2312.03664](https://arxiv.org/abs/2312.03664)
- **代码**: [google-deepmind/concordia](https://github.com/google-deepmind/concordia)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2312.03664`）

Google DeepMind 提出的通用生成式基于主体建模（GABM）开源库。核心设计是将智能体行为解耦为「LLM 推理 + 联想记忆检索」的组件化架构，并借鉴桌面角色扮演游戏引入特殊环境仲裁主体 **Game Master（GM）**：各智能体以自然语言表达行动意图，由 GM 检查物理/社会/数字规则可行性、调用外部工具 API 并生成状态演化的客观结果，从而把自由语言交互稳定锚定到物理、社会或数字环境。

**与主题的关系**: 将“环境规则执行与可行性校验（Game Master）”从个体智能体中显式拆离的工程范式，直接对应 EWM 四层架构中「经济环境运行时（验证、撮合、清算）」的抽象雏形。

## 对我们的用处

- 构建经济/金融沙盒时，可借鉴 GM 模式把“自由自然语言意图”与“确定性账本/清算引擎”解耦：Agent 负责语义决策，确定性规则引擎充当硬约束 GM。
- 组件化记忆-推理接口便于在多智能体仿真中做消融实验（对比记忆、信念、规则校验的独立贡献）。

## BibTeX

```bibtex
@article{vezhnevets2023concordia,
  title={Generative agent-based modeling with actions grounded in physical, social, or digital space using Concordia},
  author={Vezhnevets, Alexander Sasha and Agapiou, John P. and Aharon, Avia and Ziv, Ron and Matyas, Jayd and Du{\'e}{\~n}ez-Guzm{\'a}n, Edgar A. and Cunningham, William A. and Osindero, Simon and Karmon, Danny and Leibo, Joel Z.},
  journal={arXiv preprint arXiv:2312.03664},
  year={2023}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
