# Economic World Model

- **论文**: Economic World Model
- **作者**: Qirui Mi, Yujia Ming, Bo Li, Haifeng Zhang
- **机构**: 中国科学院自动化研究所等（`EconGym` 同源核心作者组）
- **发表**: arXiv 预印本（2026-11-24）
- **arXiv / DOI**: [arXiv:2611.32663](https://arxiv.org/abs/2611.32663)
- **代码**: —
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.32663`）

将 **Economic World Model（EWM）** 定义为智能体内部关于经济系统运转机制的表征，用于资源约束下的反事实推演与决策，提出串联「主体行为模拟—经济状态转移学习—微宏观系统评测」的统一框架。首个实证实现利用微观经济数据学习家庭消费/劳动策略，并用宏观数据校准结构经济转移模型：模拟与观测家庭消费分布重合度达 **94.9%**，宏观预测紧贴真实 GDP；在政府举债反事实中复现基准生命周期模型的短期传导，在疫情冲击事前规划中帮助 LLM 智能体将模拟 GDP 较直接 LLM 决策提升 **10.29%**。

**与主题的关系**: 2026 年 11 月刚发布的**同名直接前沿作**，率先把“微观数据学主体策略 + 宏观结构模型校准状态转移 + LLM 事前反事实规划”跑通成端到端闭环（逼近 L5/L6）。

## 对我们的用处

- 直接关系到 EWM 新论文的创新定位与防撞车边界：其“微观消费分布重合 + 宏观 GDP 拟合 + 政策/冲击反事实”三段评测协议是强基线。
- 也凸显了仍可突破的方向：该作聚焦宏观家庭消费与政府举债，尚未覆盖高频金融市场撮合、链上协议清算或内生制度共演化。

## BibTeX

```bibtex
@article{mi2026ewm,
  title={Economic World Model},
  author={Mi, Qirui and Ming, Yujia and Li, Bo and Zhang, Haifeng},
  journal={arXiv preprint arXiv:2611.32663},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
