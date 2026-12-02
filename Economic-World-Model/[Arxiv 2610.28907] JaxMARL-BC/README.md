# JaxMARL-BC: Multi-Agent Reinforcement Learning for Macroeconomic Modelling, in Seconds

- **论文**: JaxMARL-BC: Multi-Agent Reinforcement Learning for Macroeconomic Modelling, in Seconds
- **作者**: Daniele Montagnani, Andrea Coletta, Antonietta Mira, Aldo Glielmo
- **机构**: Banca d’Italia、USI Lugano 等（待通读核实精确署名单位）
- **发表**: arXiv 预印本（2026-10-20）
- **arXiv / DOI**: [arXiv:2610.28907](https://arxiv.org/abs/2610.28907)
- **代码**: 论文声明开源（待核实仓库链接）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.28907`）

针对多智能体强化学习（MARL）进入宏观经济学面临的两大阻力——缺乏与主流 DSGE 模型的理论衔接以及训练极慢——基于 MARL-BC 框架开发 JAX GPU 加速宏观仿真器 **JaxMARL-BC**。系统在秒级内完成商业周期 MARL 经济体训练（较参考实现提速 **75×–724×**），并可扩展至 **20 万名独立学习家庭**；作者在已知 DSGE 极限条件下验证了数值正确性，给出简洁的计算扩展律，并将原本需耗时一个多月的异质资本回报扩展模型校准压缩至两小时内完成。

**与主题的关系**: 代表 EWM **L2/L4 数值计算底座**的极致加速路线，把可微分/向量化硬件加速与正统宏观经济学 DSGE 校验严密接轨。

## 对我们的用处

- 证明“能否在极限情形下退化并精确对齐经典 DSGE/均衡解”是让经济学审稿人信任 AI 经济仿真器的黄金校验标准。
- 在混合 EWM 中，可用 JAX 向量化底层大规模常规主体（家庭/做市商），只对少数关键决策者或突发体制切换调用 LLM。

## BibTeX

```bibtex
@article{montagnani2026jaxmarlbc,
  title={JaxMARL-BC: Multi-Agent Reinforcement Learning for Macroeconomic Modelling, in Seconds},
  author={Montagnani, Daniele and Coletta, Andrea and Mira, Antonietta and Glielmo, Aldo},
  journal={arXiv preprint arXiv:2610.28907},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
