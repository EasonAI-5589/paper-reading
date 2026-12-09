# GoSkills: Group-Structured Skill Retrieval for Agent Skill Libraries

- **论文**: Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries
- **作者**: Kun Zeng\*, Yu Huo\*, Siyu Zhang, Haoyue Liu, Yuecheng Zhuo, Zi Ye, Yuquan Lu, Junhao Wen, Xiaoying Tang†
- **机构**: The Chinese University of Hong Kong, Shenzhen (CUHK-SZ)、Sun Yat-sen University、UC San Diego、Taiyuan University of Technology
- **发表**: NeurIPS 2026 Poster
- **arXiv / DOI**: [arXiv:2605.06978](https://arxiv.org/abs/2605.06978)
- **代码 / 数据**: [yuhuo03/Group-of-Skills](https://github.com/yuhuo03/Group-of-Skills) · [HF Dataset](https://huggingface.co/datasets/yuhuo03/group-of-skills-data)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2605.06978`）

针对“搜到相关技能不等于模型知道怎么用”的问题——现有扁平向量检索或依赖图检索虽提高了召回率，却把每个 Skill 在当前任务中的执行角色留给 Agent 现猜——本文提出纯推理时检索上下文组织方法 **GoSkills**（不改模型权重、不改原 Skill 文件、不改环境）：离线阶段基于类型化技能图以核心 **Anchor Skill** 为中心构建局部技能组并关联扩展支持组；在线阶段先通过组图检索选中组计划，再做瓶颈裁剪并计算**覆盖缺口（Coverage Debt $D(q, B)$）**补全显式约束（框架名、后缀、API、输出格式），最终渲染成固定四段式**确定性执行契约**：**`START`（入口） / `SUPPORT`（辅佐） / `CHECK`（可见校验要求） / `AVOID`（负向避坑）**。在 **SkillsBench**、**ALFWorld**、**Terminal-Bench 2** × **6 大模型底座**（`GPT-5.4`、`Gemini 3 Pro`、`Claude Sonnet 4.5`、`Kimi K2.5`、`Qwen 3.5`、`MiniMax M2.7`）全部 18 个格子上均拿到最高均值回报/准确率——例如 `GPT-5.4` 在 SkillsBench 从 `No Skills 25.3% / Vanilla 28.9% / Graph of Skills 35.7%` 升至 **39.4%**，ALFWorld 达 **95.5%**（`Claude 4.5` 达 **97.0%**），Terminal-Bench 2 达 **60.7%**（`No Skills 52.8%`，`Vanilla` 仅 `44.9%` 且耗时翻倍），对比仅做依赖图或事后贴角色标签显著更省交互轮数。

**与主题的关系**: 归属 [Agent/Skills](../) 的「运行时检索与结构化编排」路线，在 [SkillsBench](../../Evaluation-Benchmark/%5BNeurIPS%202026%5D%20SkillsBench%20%28Berkeley-Stanford-CMU%29%20%E2%AD%90/) 上正面验证了“把扁平检索改造成带角色的分组执行契约”对转化率的直接拉升。

## 对我们的用处

- **只改检索返回接口的 `START / SUPPORT / CHECK / AVOID` 契约**：不改动下游 `SKILL.md` 正文就能在 TB2 上把 `Vanilla Skills` 的负增益（`52.8% → 44.9%`）逆转为正增益（`60.7%`），说明技能“挂载方式与角色标注”本身就是极强的研究杠杆。
- **Coverage Debt（约束防丢失）机制**：很多 Skill 检索裁完预算后把题干里的格式、后缀或检查要求挤丢了，显式追踪 `High-confidence Query Facets` 并做受预算约束的补全非常实用。

## BibTeX

```bibtex
@inproceedings{zeng2026goskills,
  title     = {Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries},
  author    = {Zeng, Kun and Huo, Yu and Zhang, Siyu and Liu, Haoyue and Zhuo, Yuecheng and Ye, Zi and Lu, Yuquan and Wen, Junhao and Tang, Xiaoying},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  eprint    = {2605.06978},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2605.06978}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
