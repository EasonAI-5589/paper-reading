# SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning

- **论文**: SKILLRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning
- **作者**: Peng Xia\*, Jianwen Chen\*, Hanyang Wang\*, Jiaqi Liu, Kaide Zeng, Yu Wang, Siwei Han, Yiyang Zhou, Xujiang Zhao, Haifeng Chen, Zeyu Zheng, Cihang Xie, Huaxiu Yao
- **机构**: UNC-Chapel Hill、University of Chicago、UC San Diego、NEC Labs America、UC Berkeley、UC Santa Cruz
- **发表**: NeurIPS 2026 Poster
- **arXiv / DOI**: [arXiv:2602.08234](https://arxiv.org/abs/2602.08234)
- **代码**: [aiming-lab/SkillRL](https://github.com/aiming-lab/SkillRL)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2602.08234`）

针对传统记忆增强 Agent 存储原始长轨迹造成高噪声与高 Token 开销的问题，本文提出将原始交互经验蒸馏为结构化策略抽象并和 RL 策略参数共进化的 **SkillRL** 框架：首先通过**差异化经验蒸馏**从成功轨迹提炼策略模式、从失败轨迹提炼简洁反事实教训（较原始轨迹压缩约 **10–20×** 上下文开销），构建分层技能库 **SkillBank**（包含跨域通用策略 $S_g$ 与任务类别级启发 $S_t$）；随后经冷启动 SFT 教会模型自适应检索与应用技能，再在 **GRPO** 强化学习阶段按失败经验动态扩充演化 SkillBank（如从初始 55 条演化到 100 条），实现「策略参数 $\theta$ $\leftrightarrow$ 外部技能库」的递归共进化。在 `Qwen2.5-7B-Instruct` 底座上跨越 **ALFWorld**、**WebShop** 与 **7 个 Search-Augmented QA 基准**（总计 9 项任务）评测，ALFWorld 成功率达 **89.9%**（大幅超越纯 `GRPO` 的 `77.6%` 与闭源 `GPT-4o` `48.0%`、`Gemini-2.5-Pro` `60.3%`），WebShop 成功率达 **72.7%**（`GRPO` `66.1%`，`Mem0+GRPO` `37.5%`），搜索问答总体均值 **47.1%**。消融证明冷启动 SFT（缺之掉 `20%`）与动态技能演化（贡献 `+5.5%`）均为核心关键。

**与主题的关系**: 归属 [Agent/Skills](../) 的「RL 协同演化」代表作，是将外部层次技能库注入 GRPO 训练循环的早期标杆基线，也是后续 `SkillMaster` 与 `SkillForge` 重点对标并试图超越（去除外部强教师 / 解决旧技能过时退化）的核心靶标。

## 对我们的用处

- **分层 `SkillBank`（通用 $S_g$ + 任务特异 $S_t$）压缩原轨**：用 10–20× 的结构化抽象替代整段轨迹检索，证明了在固定小模型（7B）上「抽象质量 > 原始上下文长度」。
- **对比强教师依赖与只增不删隐患**：`SkillRL` 依赖强教师蒸馏失败教训且技能库基本只增不减（55→100），这正是后面 `SkillMaster`（去外部教师自进化）与 `SkillForge`（动态淘汰过时技能）抓住的明确审稿突破口——做类似 RL×Skill 工作时，务必交代是否依赖闭源教师以及库膨胀后的表现。

## BibTeX

```bibtex
@inproceedings{xia2026skillrl,
  title     = {{SKILLRL}: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning},
  author    = {Xia, Peng and Chen, Jianwen and Wang, Hanyang and Liu, Jiaqi and Zeng, Kaide and Wang, Yu and Han, Siwei and Zhou, Yiyang and Zhao, Xujiang and Chen, Haifeng and Zheng, Zeyu and Xie, Cihang and Yao, Huaxiu},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  eprint    = {2602.08234},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2602.08234}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
