# SkillOS: Learning Skill Curation for Self-Evolving Agents

- **论文**: SkillOS: Learning Skill Curation for Self-Evolving Agents
- **作者**: Siru Ouyang\*, Jun Yan†, Yanfei Chen, Rujun Han, Zifeng Wang, Bhavana Dalvi Mishra, Rui Meng, Chun-Liang Li, Yizhu Jiao, Kaiwen Zha, Maohao Shen, Vishy Tirumalashetty, George Lee, Jiawei Han, Tomas Pfister, Chen-Yu Lee†
- **机构**: University of Illinois Urbana-Champaign (UIUC)、Google Cloud AI Research、MIT
- **发表**: NeurIPS 2026 Poster
- **arXiv / DOI**: [arXiv:2605.06614](https://arxiv.org/abs/2605.06614)
- **代码**: 原文摘要与首页暂未披露官方仓库链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2605.06614`）

针对现有自演化 Skill 方法要么靠人工规则维护、要么仅训练短时域局部操作而难以从延迟间接反馈中学会长程库治理的问题，Google Cloud AI Research 与 UIUC 提出经验驱动 RL 馆长训练方案 **SkillOS**：将系统解耦为**冻结执行器（Agent Executor $\pi_L$）**与**可训练技能馆长（Skill Curator $\pi_S$）**，二者围绕外部 Markdown 技能库 `SkillRepo`（遵循 YAML frontmatter + Workflow / When NOT to Use / Prerequisite Constraints 结构）协同运行。训练时按技能依赖关系构造**分组任务流（Grouped Task Streams）**——流中前序任务的轨迹促使 $\pi_S$ 调用 `Insert / Update / Delete` 编辑 `SkillRepo`，后续关联任务在同一库上执行并给出复合奖励（融合结果成败、馆长操作格式与库精简成本），以此用 GRPO（`16×H100`、`verl`）专训 `Qwen3-8B` 馆长。在 **ALFWorld**、**WebShop** 与单轮推理基准（**AIME24 / AIME25 / GPQA-Diamond**）上，仅用训练好的 **8B 馆长**即可直接超越以 **Gemini-2.5-Pro** 充当馆长的 `SkillOS-gemini`（ALFWorld `Qwen3-8B` 达 **61.2%** vs `ReasoningBank 55.7%` / `SkillOS-gemini 50.7%`，跨迁移至 `Gemini-2.5-Pro` 执行器达 **80.2%** 并缩减步数 `-2.9`；`WebShop` 在 `Qwen3-32B` 上得分从 `41.5 → 49.2`，推理均值达 `79.7%`），且 `SkillRepo` 会随演化自发沉淀出高层元技能章节。

**与主题的关系**: 归属 [Agent/Skills](../) 的「RL 协同演化」路线代表作（此前已在 [Agent/RSI 时间线](../../Harness-RSI/TIMELINE.md) 登记）；它把“改模型”严格限定在 **Skill Curator** 而冻结主力执行模型，让小模型馆长赋能强闭源执行器，与完全微调执行器的 `SkillRL`/`SkillMaster` 形成鲜明对照。

## 对我们的用处

- **“小模型馆长 + 冻结强模型执行器”的低成本解耦范式**：当主力模型是闭源 API 无法微调时，可以用强化学习专训一个 8B 级 `Skill Curator` 在分组关联任务流上学会何时插入、局部修改或删除过时 `SKILL.md` 条目，比直接用前沿大模型零样本写库更准且步数更省。
- **分组任务流训练设计（Grouped Task Streams）**：评价“第 $t$ 步修改某个 Skill 是否真的好”不能只看单题回报，必须把关联任务串成流，让第 $t+1\dots T$ 题承担“延迟归因验证器”角色；注意文中 ALFWorld 训练期部分信号采用执行器自判 LLM-as-a-judge，复现或对标时需区分真值验证器与自判噪声。

## BibTeX

```bibtex
@inproceedings{ouyang2026skillos,
  title     = {SkillOS: Learning Skill Curation for Self-Evolving Agents},
  author    = {Ouyang, Siru and Yan, Jun and Chen, Yanfei and Han, Rujun and Wang, Zifeng and Mishra, Bhavana Dalvi and Meng, Rui and Li, Chun-Liang and Jiao, Yizhu and Zha, Kaiwen and Shen, Maohao and Tirumalashetty, Vishy and Lee, George and Han, Jiawei and Pfister, Tomas and Lee, Chen-Yu},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  eprint    = {2605.06614},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2605.06614}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
