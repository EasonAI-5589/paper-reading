# SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles

- **论文**: SKILLFORGE: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles
- **作者**: Yuyao Ge, Yiwei Wang, Yuchen He, Baolong Bi, Lingrui Mei, Jiayu Yao, Lizhe Chen, Shenghua Liu\*
- **机构**: 中国科学院计算技术研究所 (ICT CAS)、UC Merced、清华大学
- **发表**: NeurIPS 2026 Poster
- **arXiv / DOI**: [arXiv:2610.09832](https://arxiv.org/abs/2610.09832)
- **代码 / 数据**: [YuyaoGe/SkillForge](https://github.com/YuyaoGe/SkillForge)（附 5k+ 标注数据集 `SkillFurnace`）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.09832`）

针对传统技能增强 RL 将技能库视为“只增不减”的追加池、导致策略变强后早期旧技能变成噪声拖后腿（**延迟过时 Delayed Obsolescence**）的问题，本文提出基于动态适应度生命周期的共演化框架 **SkillForge**：1）**预淘汰冷启动（Pre-retirement Cold-start）**：RL 之前先用基础模型自身 rollout 评估种子技能适应度，提前淘汰拖分技能后再做冷启动 SFT；2）**四态技能生命周期机**：RL 迭代中技能按使用次数与滑动适应度在 `Trial → Active → Stable ↔ Retired` 间流转（含稳定降级迟滞防抖阈值 $\delta_{\text{demote}}$、按代数调节的使用门槛与容量上限剪枝）；3）**跨家族教师逆适应度变异**：按 $P(s_i)\propto 1-f_i$ 挑出处于中间灰区的活跃技能，用异家族教师模型结合失败轨迹定向变异出 `Trial` 子技能。在 **ALFWorld**、**WebShop** 与 **Search-Augmented QA** 上，SkillForge 分别取得 **92.4%**（相对 `SkillRL` 提升 `+2.8%`，`Look` 子任务相对涨 `+21.3%`）、**78.4%**（相对 `SkillRL` 提升 `+7.8%`）与 **48.7%**，且技能库体积保持紧凑可控（ALFWorld 终局非淘汰技能 100 条 vs `w/o retirement` 132 条反降 1.0 pp）；同步开源含 5,000+ 条冷启动轨迹与人工失败标注的 **SkillFurnace** 数据集。

**与主题的关系**: 归属 [Agent/Skills](../) 的「RL 协同演化」路线，直接针对 [SkillRL](../%5BNeurIPS%202026%5D%20SkillRL%20%28UNC%29/) 技能库膨胀与旧规则过时痛点给出软件生命周期级治理方案，与线上运维体系 [SKILLTIDE](../%5BArxiv%202612.04441%5D%20SKILLTIDE%20%28%E6%AD%A6%E5%A4%A7-%E8%85%BE%E8%AE%AF%29%20%E2%AD%90/) 形成学术与工业对照。

## 对我们的用处

- **预淘汰机制贡献最大**：消融（Table 3）证明去掉 `Pre-retirement` 在 WebShop 上直接掉 **-3.5 pp**（大于去掉循环淘汰 `-2.5` 和去掉变异 `-1.6`），说明“上冷启动/上线前先用目标模型裸跑滤掉负增益旧 Skill”是最立竿见影的防负迁移手段。
- **带迟滞阈值的状态机设计**：用 `Trial → Active → Stable / Retired` 四态和最低使用次数约束防止波动期误杀好 Skill，非常适合写进多轮 Skill 库治理模块的算法设计节。

## BibTeX

```bibtex
@inproceedings{ge2026skillforge,
  title     = {{SKILLFORGE}: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles},
  author    = {Ge, Yuyao and Wang, Yiwei and He, Yuchen and Bi, Baolong and Mei, Lingrui and Yao, Jiayu and Chen, Lizhe and Liu, Shenghua},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  eprint    = {2610.09832},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2610.09832}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
