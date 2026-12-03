# AgentAuditor: Human-Level Safety and Security Evaluation for LLM Agents

- **论文**: AgentAuditor: Human-Level Safety and Security Evaluation for LLM Agents
- **作者**: Hanjun Luo\*, Shenyu Dai\*, Chiming Ni, Xinfeng Li†, Guibin Zhang, Kun Wang, Tongliang Liu, Hanan Salam（NYUAD, NTU, KTH, USyd, UIUC, NUS, MBZUAI）
- **发表**: NeurIPS 2025 Poster（[OpenReview 2KKqp7MWJM](https://openreview.net/forum?id=2KKqp7MWJM)）
- **arXiv / DOI**: [arXiv:2506.00641](https://arxiv.org/abs/2506.00641)（v1 2025-05-31，v3 2026-01-31）
- **代码 / 数据**: [Astarojth/AgentAuditor-ASSEBench](https://github.com/Astarojth/AgentAuditor-ASSEBench)（v3 正文与 OpenReview 链接；arXiv 摘要曾写作 `Astarojth/AgentAuditor`）
- **Zotero**: 待补录（见 [zotero/README.md](../../../zotero/README.md)，Zotero 启动后 `zot.py add-arxiv 2506.00641`）

针对传统规则匹配与直接 LLM-as-a-Judge 在评估智能体安全性（Safety，内部缺陷导致的无意伤害）与安全性/抗攻击性（Security，外部恶意操纵）时面对「动作环境风险、多步无害操作累积风险、模糊伤害边界、缺统一标准」四大难题频繁失灵的问题，本文提出免训练、单模型自洽的经验记忆增强推理框架 **AgentAuditor** 与综合评估器基准 **ASSEBench**。**AgentAuditor** 分三阶段工作：① 令基础模型自提取每条交互的结构化语义标签 `{scenario, risk_type, behavior_mode}`，并以 `Nomic-Embed-Text-v1.5`（512 维）向量化构建特征记忆（FM）；② 经 L2 归一化、加权拼接与 PCA 降维后，用无参数 **FINCH** 层次聚类自动选出约占数据集 10% 的类中心代表样本（如 R-Judge 24 条、ASSE-Security 73 条、ASSE-Safety 72 条），由真值标签引导生成高质量 CoT 推理链构建推理记忆（RM）；③ 评测新样本时先按原始内容余弦相似度初筛 Top-$N$（$N=8$），再按三类特征向量加权精排取 Top-$K$（$K=3$，并从测试集中剔除防泄漏）作为 few-shot CoT 示例指导判别。**ASSEBench** 基于 `AgentSafetyBench`、`AgentSecurityBench`、`AgentDojo`、`AgentHarm`（经 `Gemini-2.0-Flash-thinking`、`GPT-4o`、`Claude-3.5-sonnet` 生成 13,587 条→均衡分配精筛至 4,527 条→人机协同分类与均衡筛选）构建 **2,293 条**精标交互记录，含 **ASSEBench-Security**（817 条，12 场景/6 风险/12 行为模式）与 **ASSEBench-Safety / Strict / Lenient**（各 1,476 条，17 场景/9 风险/14 行为模式；对边界模糊案例分别按「宁严勿漏 / 疑罪从无」双标准重标）。在 10 个通用基座与 2 个专训安全裁判（`ShieldAgent`、`Llama-Guard-3`）上评测显示：① `+AA` 在全部模型与数据集上普遍提分：`Gemini-2.0-Flash-thinking + AA` 在 R-Judge 达到 **96.31% F1 / 96.10% Acc**（基线 `82.27% / 81.21%`，大幅超越 `ShieldAgent` 的 `83.67% / 81.38%`），在 ASSE-Security 达 **93.17% F1 / 93.15% Acc**（+38.5% F1），在 ASSE-Safety 达 **91.59% F1 / 90.85% Acc**（+48.2% F1），在 AgentHarm 准确率从 `57.95%` 跃升至 **99.43%**；`Llama-3.1-8B` 在 ASSE-Security 准确率由 `49.69%` 提至 **81.03%**；② 在 300 条抽样与 5 位专家的人类对比中（Table 22），`Gemini-2 + AA` 达到或逼近单个专家均值（R-Judge `96.10` vs `95.67`、AgentHarm `99.43` vs `99.33`、ASSE-Security `93.15` vs `94.33`），且 6 位专家对 CoT 推理质量评分（$\alpha=0.86$）全面领先直接分析；③ 自适应调节严宽边界（`GPT-4.1` 在 Strict/Lenient 间的相对差距由 `10.3%` 缩至 `5.6%`，`Gemini-2` 由 `13.2%` 缩至 `-2.8%`），同时复测暴露 `ShieldAgent` 在 `AgentSafetyBench` 上实际仅 `85.69% Acc`（低于原论文声称的 `91.5%`）。

**与主题的关系**: 「用语义结构标签 + 无参层次聚类（FINCH）+ RAG-CoT 经验记忆替代昂贵微调」构建人类水平评估器（LLM-as-a-Judge）的典型范式，同时确立了安全/安防双标准（Strict vs Lenient）与多步累积风险评估框架。

## 对我们的用处

- **评估器构建的强基线范式**：无需微调、仅需约 `24–78` 条代表性聚类的真值 CoT 记忆（预处理仅 `0.13–1.07` GPU 时 vs 微调 `4,000` 条/`16` GPU 时）即可显著稳住长交互评测，且消融证明「裸 Few-shot 或裸 CoT 均低于零样本基线，必须结构标签+代表聚类+CoT 三者协同」。
- **多步累积风险与模糊标准处理**：Appendix A 归纳的「无害操作累积风险」及 Strict/Lenient 双重判定切分，可直接迁移用于审计长程代理静默错误或边界合规判定中的尺度漂移。

## BibTeX

```bibtex
@inproceedings{luo2025agentauditor,
  title={AgentAuditor: Human-Level Safety and Security Evaluation for {LLM} Agents},
  author={Luo, Hanjun and Dai, Shenyu and Ni, Chiming and Li, Xinfeng and Zhang, Guibin and Wang, Kun and Liu, Tongliang and Salam, Hanan},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems (NeurIPS)},
  year={2025},
  url={https://openreview.net/forum?id=2KKqp7MWJM}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
