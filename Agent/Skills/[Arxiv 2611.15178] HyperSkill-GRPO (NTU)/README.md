# HyperSkill-GRPO: Training-Free Omnimodal GRPO via Hypergraph-Indexed Skill-Library Evolution

- **论文**: HyperSkill: Training-Free Omnimodal GRPO via Hypergraph-Indexed Skill-Library Evolution
- **作者**: Haoran Luo†, Shangkai Lin, Jinyang Wu, Xinliang Zhou\*, Luu Anh Tuan\*
- **机构**: Nanyang Technological University (NTU)、Tsinghua University、Stanford University、VinUniversity
- **发表**: arXiv 预印本（2026-11-11）
- **arXiv / DOI**: [arXiv:2611.15178](https://arxiv.org/abs/2611.15178)
- **代码**: [LHRLAB/HyperSkill](https://github.com/LHRLAB/HyperSkill)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.15178`）

针对现有免训练技能库（如 Training-Free GRPO、SkillCraft、AutoSkill、EvoSkill 等）普遍存在“整条轨迹粗粒度对比、仅凭成功共现准入导致伪规则混入、扁平列表无法建模多技能联合效应”三大缺陷，本文提出免训练全模态 GRPO 框架 **HyperSkill**（固定冻结底座 `gemini-2.5-flash-lite`）：将梯度参数更新替换为对**超图索引技能库（Hypergraph-Indexed Skill-Library）**的可审计演化（技能为带优势值 $u_i$ 的节点，协同组合为超边）。核心含三大组件：**C1 训时蒸馏与反事实准入**（聚焦成败分叉步提炼原子技能卡，且仅当失败题验证“注入该技能能翻盘”时才准入，同时从失败集中提炼执行协议技能）；**C2 门控超图检索**（按数据集相似度门槛 $\tau$ 过滤并按优势值排序注入至多 $N_{\max}$ 条协同技能，无命中时回退零技能）；**C3 强制交付执行协议**。在自建跨文本/图文网页/多模态文档/全模态 4 域 11 数据集的 **HyperSkill-Bench**（`636` 题，token-level F1）上，HyperSkill 11 项全部夺冠或并列第一，均值达 **42.0%**（Zero-shot `27.4%`、最强基线 `XSkill` `29.0%`，净胜 **`+13.0` F1**），其中 `AIME2024` 达 `40.0%`（`+26.7` over best baseline）、`AIME2025` `53.3%`（`+20.0`）、`OmniVideoBench` `31.5%`（`+14.3`）；消融显示拿掉 C3 掉 `-10.4`、拿掉 C2 掉 `-4.2`、拿掉 C1 掉 `-2.5`。

**与主题的关系**: 归属 [Agent/Skills](../) 文本与反事实技能优化路线。**同名消歧**：请勿与同库 NeurIPS 2026 论文 [HyperSkill (Northwestern-USC)](../%5BNeurIPS%202026%5D%20HyperSkill%20%28Northwestern-USC%29%20%E2%9C%85/)（`arXiv:2608.16114`，面向 GAIA/WebWalkerQA/xBench 的子任务+技能超图经验记忆）混淆，亦区别于 NeurIPS 2026 机器人连续控制论文 *HyperSkill: Multi-Modal Skill Learning on the Unit Hypersphere*。

## 对我们的用处

- **反事实准入比共现过滤更干净**：做免训练技能库演化时，单看“成功轨迹出现过”极易混入伪相关规则；在失败样本上做单票或双票反事实翻盘检验（Counterfactual Probe）再入库，能显著压缩技能库体积并抬高净收益。
- **跨模态与文本推理的统一协议卡**：如果研究跨模态任务上的 Skill 注入，需把“门控回退（达不到门槛宁可 Zero-Skill Fallback）”和“强制结论提交协议（C3 贡献了 `+10.4` F1）”与知识型 Skill 拆开评估，避免把输出格式/交付协议增益误算成技能推理增益。

## BibTeX

```bibtex
@article{luo2026hyperskillgrpo,
  title   = {HyperSkill: Training-Free Omnimodal GRPO via Hypergraph-Indexed Skill-Library Evolution},
  author  = {Luo, Haoran and Lin, Shangkai and Wu, Jinyang and Zhou, Xinliang and Luu, Anh Tuan},
  journal = {arXiv preprint arXiv:2611.15178},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.15178}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
