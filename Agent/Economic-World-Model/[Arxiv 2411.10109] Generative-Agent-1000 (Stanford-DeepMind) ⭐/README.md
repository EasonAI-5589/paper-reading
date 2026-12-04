# Generative Agent Simulations of 1,000 People (Rich Self-Reports)

- **论文**: AI Simulations Grounded in Rich Self-Reports Increase Accuracy and Reduce Distortion
- **作者**: Joon Sung Park, Carolyn Q. Zou, Jonne Kamphorst, Niles Egan, Aaron Shaw, Benjamin Mako Hill, Carrie Cai, Meredith Ringel Morris, Percy Liang, Robb Willer, Michael S. Bernstein
- **机构**: Stanford University、Google DeepMind、Northwestern University、University of Washington 等
- **发表**: arXiv 预印本（2024-11-15，原题 Generative Agent Simulations of 1,000 People）
- **arXiv / DOI**: [arXiv:2411.10109](https://arxiv.org/abs/2411.10109)
- **代码**: 未公开完整访谈数据（商业化衍生为 Simile）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2411.10109`）

系统检验用人口统计学 Prompt 构造 AI 分身时出现的八类群体统计失真（均值偏置、方差压缩、分布畸变、维度坍缩、超理性等），并用 AI 语音访谈器按 American Voices Project 协议对 **1,052 名美国成年人**做两小时深度访谈及问卷/行为实验。在 General Social Survey（GSS）留出题上，仅人口统计提示准确率 60.4%，访谈或问卷提升至 69.4% / 69.3%，两者结合达 **72.8%**（对照真人两周复测一致性 79.5%），中位数收窄 53.5% 的分布失真差距；经他人数据微调的开源权重模型进一步达 75.2% 并收窄 69.3% 失真。但论文同时揭示关键边界：**访谈与问卷并未改善带真实激励的经济博弈选择预测，也未消除经济博弈中的「超理性（hyper-rationality）」**。

**与主题的关系**: 从“Prompt 写死人设”迈向“真人微数据驱动分身校准”的里程碑工作，同时直接暴露纯文本自陈数据在**经济激励决策**上的根本盲区。

## 对我们的用处

- 论文提出的八项群体统计失真指标（尤其是方差压缩与超理性）可直接迁移为 EWM 微观主体保真度审计清单。
- 其负面发现（“深度访谈仍修不好经济博弈超理性”）是论证 EWM 必须结合真实行为/交易微数据与市场约束训练的极强文献证据。

## BibTeX

```bibtex
@article{park2024simulations1000,
  title={AI Simulations Grounded in Rich Self-Reports Increase Accuracy and Reduce Distortion},
  author={Park, Joon Sung and Zou, Carolyn Q. and Kamphorst, Jonne and Egan, Niles and Shaw, Aaron and Hill, Benjamin Mako and Cai, Carrie and Morris, Meredith Ringel and Liang, Percy and Willer, Robb and Bernstein, Michael S.},
  journal={arXiv preprint arXiv:2411.10109},
  year={2024}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
