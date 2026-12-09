# SkillLens: From Raw Experience to Skill Consumption: A Systematic Study of Model-Generated Agent Skills

- **论文**: From Raw Experience to Skill Consumption: A Systematic Study of Model-Generated Agent Skills
- **作者**: Zisu Huang\*, Jingwen Xu\*, Yifan Yang‡, Ziyang Gong, Qihao Yang, Muzhao Tian, Xiaohua Wang, Changze Lv, Xuemei Gao, Qi Dai, Bei Liu, Kai Qiu, Xue Yang, Dongdong Chen, Xiaoqing Zheng‡, Chong Luo
- **机构**: Fudan University、Microsoft Research (MSRA)、Shanghai Jiao Tong University (`AgentOpt` 系列)
- **发表**: NeurIPS 2026 Poster
- **arXiv / DOI**: [arXiv:2605.23899](https://arxiv.org/abs/2605.23899)
- **项目 / 代码**: [aka.ms/SkillLens](https://aka.ms/SkillLens)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2605.23899`）

围绕模型自动生成的域级技能（符合 `SKILL.md` 开放标准），首次在 **Experience Generation → Skill Extraction → Skill Consumption** 完整三阶段闭环上构建了效用导向的交叉评测框架（6 模型家族 × 5 大基准：**ALFWorld**、**SpreadsheetBench**、**SWE-bench-Verified**、**SEAL-0**、**BFCL-v4**）。主要实证发现包括：1）模型生成 Skill 总体有益，但存在普遍的**负迁移**与跨模型高度异质性——**强提取器 $\neq$ 强消费者**（如 ALFWorld 上弱模型消费普遍负增益，而 `Gemini-3.1-Flash-Lite` 作为 Extractor 在 SpreadsheetBench 上提取效用 `EE = +5.86 pp` 反超更大模型）；2）无引导 LLM 裁判按清晰度/流畅度等**表观质量打分极不可靠**，在 151 对高分差（$\delta \ge 5$ pp）Skill 对上正确挑出高效用技能的准确率仅 **46.4%**（硬对仅 **15.8%**）；3）从真实高分差配对中自动化归纳并验证出三个真正决定下游效用的准则——**失败机理编码（Failure Mechanism Encoding）、可执行具体性（Actionable Specificity）、高危动作黑名单（High-Risk Action Blacklist）**，不仅把裁判准确率从 `46.4%` 拉升至 **73.8%**，将其写成 **Meta-Skill 先验**注入抽取器系统提示后，**9/9 实验格全部正提升（均值 `+1.55 pp`，SpreadsheetBench `+2.3~+3.7 pp`）**，而塞入通用“流畅度/格式”准则反而导致 6/9 格倒扣（均值 `-0.59 pp`）。

**与主题的关系**: 归属 [Agent/Skills](../) 的「全生命周期实证与治理」核心基石（Microsoft `AgentOpt` 系列与 [SkillOpt](../%5BNeurIPS%202026%20Spotlight%5D%20SkillOpt%20%28Microsoft-%E4%B8%8A%E4%BA%A4%29%20%E2%9C%85/) 姊妹篇），与 [SkillsBench](../../Evaluation-Benchmark/%5BNeurIPS%202026%5D%20SkillsBench%20%28Berkeley-Stanford-CMU%29%20%E2%AD%90/)、[SkillsBench-Audit](../../Evaluation-Benchmark/%5BArxiv%202611.33943%5D%20SkillsBench-Audit%20%28NUS%29%20%E2%9C%85/) 及 [Skill-Uptake-Audit](../../Evaluation-Benchmark/%5BArxiv%202612.01715%5D%20Skill-Uptake-Audit%20%E2%9C%85/) 形成完整实证体系。

## 对我们的用处

- **写论文与做工程必戒“表观质量幻觉”**：看似行文工整、结构漂亮的 `SKILL.md` 准则会让下游掉 `-0.59 pp`；真正决定技能有效的是**失败机理、可执行具体性与高危避坑黑名单**，这三条可直接用作撰写和自动审查 `SKILL.md` 的核心 Rubric。
- **Extractor × Target 解耦矩阵协议**：设计跨模型 Skill 实验时，必须分开报告 `Extraction Efficacy (EE)` 与 `Target Evolvability (TE)`，因为强消费模型未必擅长抽取经验，反之亦然。

## BibTeX

```bibtex
@inproceedings{huang2026skilllens,
  title     = {From Raw Experience to Skill Consumption: A Systematic Study of Model-Generated Agent Skills},
  author    = {Huang, Zisu and Xu, Jingwen and Yang, Yifan and Gong, Ziyang and Yang, Qihao and Tian, Muzhao and Wang, Xiaohua and Lv, Changze and Gao, Xuemei and Dai, Qi and Liu, Bei and Qiu, Kai and Yang, Xue and Chen, Dongdong and Zheng, Xiaoqing and Luo, Chong},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  eprint    = {2605.23899},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2605.23899}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
