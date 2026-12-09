# AutoMem: Automated Learning of Memory as a Cognitive Skill

- **论文**: AutoMem: Automated Learning of Memory as a Cognitive Skill
- **作者**: Shengguang Wu, Hao Zhu, Yuhui Zhang, Xiaohan Wang, Serena Yeung-Levy
- **机构**: Stanford University
- **发表**: NeurIPS 2026 Poster
- **arXiv / DOI**: [arXiv:2607.01224](https://arxiv.org/abs/2607.01224)
- **项目 / 代码**: [autolearnmem.github.io](https://autolearnmem.github.io/) · [autoLearnMem/AutoMem](https://github.com/autoLearnMem/AutoMem)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.01224`）

借鉴认知科学中的**元记忆（Metamemory）**视角，本文不把 Agent 记忆做成写死的外部模块，而是把文件系统操作（`read / write / search / append / create`）升格为与环境动作平权的一等原语（`LOG` 与 `PLAN` 例程），通过**双自动化外环**训练记忆技能本身（保持玩法/任务动作权重全程冻结）：1）**Outer Loop 1 — Scaffold Optimization**：强 Meta-LLM 直接审阅上千步完整轨迹与生成的记忆文件，像代码审阅者一样迭代重构记忆文件 Schema、提示和专有原子指令（例如在 NetHack 上将无限追加的坐标文本改为坐标去重原语 `<|UPSERT_MAP|>`），留出同种子验证涨分才保留（2–5 轮收敛），使冗余写降低 `68–83%`、空检索降 `13–50%`、单步输入省 `25–30%` tokens；2）**Outer Loop 2 — Memory Proficiency Training**：从海量回合中筛选优质记忆决策，用 LoRA 专训**记忆专家**（推理时与冻结主模型拆分调用）。在 **BALROG** 基准的三款超长程（可达 $10^4–10^5$ 步）程序化生成游戏（**Crafter / MiniHack / NetHack**）上，仅靠优化记忆就让 `Qwen2.5-32B-Instruct` 的推进率提升 **~2×–4×**（Crafter `25.00% → 47.27% → 51.36%`；MiniHack `7.50% → 27.50% → 30.00%`；NetHack `0.42% → 1.57% → 1.85%`），反超 `Qwen2.5-72B` 并追平 `Claude Opus 4.5`（`49.5 / 27.5 / 2.0`）与 `Gemini 3.1 Pro Thinking`（`55.0 / 27.5 / 2.6`）。

**与主题的关系**: 归属 [Agent/Memory](../) 外置/认知技能路线，与本目录同为 NeurIPS 2026 的 [MemSkill](../%5BNeurIPS%202026%5D%20MemSkill%20%28NTU%29%20%E2%9C%85/)（Controller PPO + Designer 演化记忆原语）以及 [Agent/Skills](../../Skills/) 形成“记忆技能化”的强呼应。

## 对我们的用处

- **把文件读写升格为一等动作并由 Meta-LLM 审阅重构文件 Schema**：在超长程任务里，人工设计 JSON/Markdown 记忆结构往往会在跑了几百步后暴露重复堆砌、检索空命中等瓶颈；让强模型读长轨并演化专用文件原语（如 `<|UPSERT_MAP|>`）可带来 2×–4× 的纯粹记忆杠杆。
- **冻结任务策略 + LoRA 专训记忆操作**：拆分 `Memory Specialist` 的做法说明“怎么记和什么时候查”本身是可独立于任务能力的通用技能模块。

## BibTeX

```bibtex
@inproceedings{wu2026automem,
  title     = {{AutoMem}: Automated Learning of Memory as a Cognitive Skill},
  author    = {Wu, Shengguang and Zhu, Hao and Zhang, Yuhui and Wang, Xiaohan and Yeung-Levy, Serena},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  eprint    = {2607.01224},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2607.01224}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
