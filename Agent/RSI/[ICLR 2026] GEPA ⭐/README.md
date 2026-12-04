# GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning

- **论文**: GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning
- **作者**: Lakshya A Agrawal, Shangyin Tan, Dilara Soylu, Noah Ziems, Rishi Khare, Krista Opsahl-Ong, Arnav Singhvi, Herumb Shandilya, Michael J Ryan, Meng Jiang, Christopher Potts, Koushik Sen, Alexandros G. Dimakis, Ion Stoica, Dan Klein, Matei Zaharia, Omar Khattab
- **机构**: **UC Berkeley** · **Stanford** · **MIT** OASYS Lab
- **发表**: ICLR 2026 (Oral)（arXiv v1 2025-07-25，v2 2026-02-14）
- **arXiv / DOI**: [arXiv:2507.19457](https://arxiv.org/abs/2507.19457)
- **代码**: [gepa-ai/gepa](https://github.com/gepa-ai/gepa)（已集成至 DSPy）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2507.19457`）

GEPA（Genetic-Pareto）论证「完整执行轨迹中的自然语言反馈」比标量 RL 奖励携带更高密度的学习信号：它在多模块 Agent 系统中收集失败轨迹，由反思模型做归因式提示词/指令变异，并用逐题非支配帕累托前沿采样 + 同源分支互补重组（Merge）维持多样性。实证显示其在多个指令遵循与复合任务上，仅用几百次 rollout 即胜过数万次 rollout 的 GRPO，同时演化出的指令更短更紧凑。

**与主题的关系**: 面向 L3（Skill / Prompt / 多模块指令层）演化最核心的高样本效率范式，与改权重 RL 形成直接对照。

## 对我们的用处

- 「轨迹自然语言反思 + 逐题帕累托采样」无需改权重、极省 rollout，非常适合优化我们日常使用的多步骤 Skill 指令与多智能体分工提示词。
- 给出了清晰的能力边界：纯指令演化能快速解决流程、格式与工具协作问题，但面对深层数学推理等基座短板仍需权重层训练。

## BibTeX

```bibtex
@inproceedings{agrawal2026gepa,
  title={GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning},
  author={Agrawal, Lakshya A and Tan, Shangyin and Soylu, Dilara and Ziems, Noah and Khare, Rishi and Opsahl-Ong, Krista and Singhvi, Arnav and Shandilya, Herumb and Ryan, Michael J and Jiang, Meng and Potts, Christopher and Sen, Koushik and Dimakis, Alexandros G. and Stoica, Ion and Klein, Dan and Zaharia, Matei and Khattab, Omar},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026},
  eprint={2507.19457},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
