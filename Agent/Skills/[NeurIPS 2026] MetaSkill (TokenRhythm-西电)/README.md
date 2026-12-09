# MetaSkill: Where Natural Language Ends in Agents: Executable Skill Composition with MetaSkill

- **论文**: Where Natural Language Ends in Agents: Executable Skill Composition with MetaSkill
- **作者**: Meng Shu, Wei He, Hang Zhou, Runke Liu, Kai Han\*, Yunhe Wang\*
- **机构**: TokenRhythm Technologies、西安电子科技大学 (Xidian University)、北京理工大学 (BIT)
- **发表**: NeurIPS 2026 Poster
- **arXiv / DOI**: [arXiv:2610.24723](https://arxiv.org/abs/2610.24723)
- **代码**: [TokenRhythm/opensquilla (paper/metaskill-lp4fm-2026)](https://github.com/TokenRhythm/opensquilla/tree/paper/metaskill-lp4fm-2026)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.24723`）

针对多 Skill 组合任务中纯自然语言 SOP（NL-SOP）或提示词内嵌图（Prompt Graph）容易被模型漏步、乱序或丢掉上游中间文本输出的问题，本文提出「**Skill 内部留给自然语言，Skill 边界做选择性形式化**」的混合表示与编排运行时 **MetaSkill**：每个节点保留完整的 `SKILL.md` 包与局部自然语言指令 $L_i$，而节点间的调用依赖（`depends_on`）和显式前驱文本绑定（`{{ outputs.v2 }}`）被形式化为可校验的 **有向无环图（DAG）运行时** $\Gamma_i$，由调度器校验无环性、按就绪集合派发并发节点并落盘交接文本与共享工作区文件。在 **20 个多 Skill 复杂产物生成任务**（含长文档、教案动画/幻灯片等，每个 3 次重复 × 盲评对照 `Claude-Opus-4.5` 裁判）上，MetaSkill 在相同冻结计划与相同 Skill 包下胜过 `NL-SOP` 与 `Prompt Graph`（`DeepSeek-V4-Flash` 下胜 Prompt Graph 偏好度 **0.658**, 95% CI `[0.575, 0.742]`），并在 `GLM-5.2` 上超越 `AgentSkillOS`（`0.542`）及完整 Agent 栈 `OpenClaw`（**0.625**, `[0.525, 0.725]`）；`GLM-5.2` 轨迹审计实现 **264/264 节点全完成、0/282 依赖违规、270/270 前驱文本绑定非空**。

**与主题的关系**: 归属 [Agent/Skills](../) 的「结构化检索、子代理隔离与组合编排」路线，与 [When-Skills-Fail-to-Compose](../%5BArxiv%202611.34398%5D%20When-Skills-Fail-to-Compose/)（证明单步隐式叠加多技能暴跌、显式分步接口达 88–100%）以及 [Subagents-vs-Agent-Skills](../%5BNeurIPS%202026%5D%20Subagents-vs-Agent-Skills%20%28Microsoft-Cornell%29%20%E2%9C%85/) 构成黄金三角。

## 对我们的用处

- **“边界形式化 + 内部自然语言”的分界哲学**：把多 Skill 的顺序依赖与上游输入绑定抽离成运行时硬执行的 DAG，既不剥夺单个 `SKILL.md` 面对开放任务的语义弹性，又从架构上杜绝了模型“看漏前置要求或忘传上下文”的静默失效。
- **编排对比实验设计要注意盲评与确定性审计分离**：除了开放产物任务的盲评，作者用“节点完成率 / 依赖违规率 / 绑定非空率”做白盒轨迹审计，可作为评估多 Skill 组合器可靠性的标准过程指标。

## BibTeX

```bibtex
@inproceedings{shu2026metaskill,
  title     = {Where Natural Language Ends in Agents: Executable Skill Composition with {MetaSkill}},
  author    = {Shu, Meng and He, Wei and Zhou, Hang and Liu, Runke and Han, Kai and Wang, Yunhe},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  eprint    = {2610.24723},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2610.24723}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
