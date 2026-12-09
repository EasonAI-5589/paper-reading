# SkillMaster: Toward Autonomous Skill Mastery in LLM Agents

- **论文**: SKILLMASTER: Toward Autonomous Skill Mastery in LLM Agents
- **作者**: Min Yang, Jinghua Piao\*, Xu Xia, Xiaochong Lan, Jiaju Chen, Yongshun Gong\*, Yong Li\*
- **机构**: Shandong University (SDU)、Zhongguancun Academy、Tsinghua University、Southeast University、USTC
- **发表**: NeurIPS 2026 Poster
- **arXiv / DOI**: [arXiv:2605.08693](https://arxiv.org/abs/2605.08693)
- **代码**: [sduyangmin/Skill-Master](https://github.com/sduyangmin/Skill-Master)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2605.08693`）

针对 `SkillRL` 等方案仍依赖外部教师大模型定时改写技能库、Agent 本体只会检索调用而无法内化技能管理能力的问题，本文提出 **SkillMaster** 框架，使单个 Agent 策略能在 RL 训练内自主完成技能的创造、更新与保留：1）**轨迹知情技能复盘（Trajectory-Informed Skill Review）**：每局任务结束后切换至技能整理阶段，由 Agent 自主调用 `propose_skill`、`update_skill`、`keep_skill` 工具编辑技能库；2）**反事实技能效用奖励（Counterfactual Skill Utility Reward）**：将每次候选修改放到关联探针任务（Probe Tasks）上前后对照评测，直接奖励能把失败题翻盘或缩减冗余步数的有效改写；3）**DualAdv-GRPO**：针对“做题动作”和“改技能决策”两类目标冲突的分布分别估计并归一化优势函数，稳定联合训练。在 `Qwen2.5-7B-Instruct`（沿用冷启动 SFT 后接 `verl` `8×A100` GRPO）上的三轮独立运行均值显示：在 **ALFWorld** 上总成功率达 **98.7%**（较 `SkillRL` `89.9%` 提升 **+8.8 个百分点**）、**WebShop** 成功率达 **82.0%**（Score `95.0`，较 `SkillRL` `72.7%` 提升 **+9.3 个百分点**），在 **7 个 Search-Augmented QA** 任务总体达 **48.0%**（`SkillRL` `47.1%`），并仅凭少数精准改写即可迁移至未见任务。

**与主题的关系**: 归属 [Agent/Skills](../) 的「RL 协同演化」路线，直接继承并改进自 [SkillRL](../%5BNeurIPS%202026%5D%20SkillRL%20%28UNC%29/)（把外部教师内化为策略自身工具调用，并用 Probe 反事实效用解决稀疏回报）。

## 对我们的用处

- **解决稀疏改库归因的 `Counterfactual Probe` 设计**：当技能修改信号太稀疏（只看终局奖励学不会怎么改好 `SKILL.md`）时，挑一组关联探针题测“改前 vs 改后是否翻盘或缩减步数”，是最直接的密集奖励构造方式。
- **多角色动作空间的解耦归一化（DualAdv-GRPO）**：如果同一条轨迹同时包含“执行环境动作”与“反思/修改技能库动作”，强行共用同一个 GRPO baseline 会导致梯度互相干扰；分动作类型单独估计优势值得直接复用。

## BibTeX

```bibtex
@inproceedings{yang2026skillmaster,
  title     = {{SKILLMASTER}: Toward Autonomous Skill Mastery in {LLM} Agents},
  author    = {Yang, Min and Piao, Jinghua and Xia, Xu and Lan, Xiaochong and Chen, Jiaju and Gong, Yongshun and Li, Yong},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  eprint    = {2605.08693},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2605.08693}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
