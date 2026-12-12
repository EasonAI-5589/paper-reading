# SKILLTIDE: Managing the Tencent Machine Learning Platform Agent with Evolving Skills

- **论文**: SKILLTIDE: Managing the Tencent Machine Learning Platform Agent with Evolving Skills
- **作者**: Xiaokai Zhou, Qihang He, Keyao Ding, Zhongtao He, Yiwu Ren, Xirui Li, Yang Li, Peng Chen, James Cheng, Xiao Yan, Jiawei Jiang
- **机构**: Wuhan University、Tencent TEG、CCNU、CUHK
- **发表**: arXiv 预印本（2026-12-02）
- **arXiv / DOI**: [arXiv:2612.04441](https://arxiv.org/abs/2612.04441)
- **代码**: 暂未在 arXiv 摘要披露官方仓库链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2612.04441`，见 [zotero/README.md](../../../zotero/README.md)）

在腾讯企业级机器学习平台上，LLM Agent 自动化承担训练、评测与部署等复杂工作流，其可复用任务流程固化在 Skill 库中，必须随线上工具、算力资源与用户需求不断演化。然而现有 Skill 优化方法普遍假设「干净的任务用例、可直接使用的反馈标签与固定不变的评测集」——三者在真实生产环境中均不成立。腾讯 TEG 与合作高校提出生产环境 Skill 持续演化系统 **SkillTide**：1）**基于证据的用例构建（Evidence-Based Case Construction）**：从多轮真实会话自动切分任务边界，并依据最终系统执行确认记录客观判定是否达成目标，解决碎片化无标注难题；2）**受控技能演化（Governed Skill Evolution）**：统一 Skill 规范化结构，把每次行为偏差严格归因至对应原因，并对 Skill 说明与底层代码实施局部可控修正，杜绝无边界乱改；3）**持续回归评测（Continual Evaluation）**：针对无法直接重放的线上变迁评测集，将只读任务在刷新后的真实线上资源重放、将写状态任务基于执行历史仿真、并与历史行为校验回归，再把线上新执行反哺为下一轮演化样本形成飞轮。在覆盖 **30 个团队、1,277 名月活用户** 的 **6 个月生产部署** 中，Skill 相关缺陷任务占比在最近三个月由 **15.29% 降至 3.05%**；无任何缺陷一次完成的任务比例在 6 周内从 **68.75% 跃升至 89.19%** 并稳定维持在 **87% 以上**；在 10 名工程师参与的一周对照中，SkillTide 使平均修复人力消耗减少 **89.8%**、生产实证修复成功率超 **97%**。

**与主题的关系**: 归属 [Agent/RSI](../../Harness-RSI/) 方向 3 中罕见经过大规模工业生产（千级月活、半年度部署）实证的 Skill 演化闭环，与 [Self-Regression-Test](../../Harness-RSI/%5BArxiv%202611.36802%5D%20Self-Regression-Test%20%28%E4%B8%9C%E5%8D%97-%E5%A4%8D%E6%97%A6%29/)（契约回归门控）及 [Skill-Uptake-Audit](../../Evaluation-Benchmark/%5BArxiv%202612.01715%5D%20Skill-Uptake-Audit%20%E2%9C%85/)（真实可用性与契约错配）在「生产运维可信度」维度形成强呼应。

## 对我们的用处

- **只读实跑 + 写操作历史仿真 + 行为回归校验**：面对动态变动的工具/集群运维环境，无法维护静止不变的标注集，可借鉴 `SkillTide` 对读写用例分类回放与回归核验的持续评测设计。
- **把对话切分与「实际执行回执」作为无标注监督信号**：收集内部平台/技能生态的演化飞轮数据时，不依赖用户事后手动打赞踩，而是直接依据工具执行落盘回执判定任务闭环是否成功。

## BibTeX

```bibtex
@article{zhou2026skilltide,
  title={SKILLTIDE: Managing the Tencent Machine Learning Platform Agent with Evolving Skills},
  author={Zhou, Xiaokai and He, Qihang and Ding, Keyao and He, Zhongtao and Ren, Yiwu and Li, Xirui and Li, Yang and Chen, Peng and Cheng, James and Yan, Xiao and Jiang, Jiawei},
  journal={arXiv preprint arXiv:2612.04441},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
