# When, Where, and How Experience Becomes Structure: Mechanisms for Recursive Self-Improvement in LLM Agents

| 元信息 | |
|---|---|
| **标题** | When, Where, and How Experience Becomes Structure: Mechanisms for Recursive Self-Improvement in LLM Agents |
| **作者** | Siqi Dai\*, Jingqing Ruan\*†, Bin Zhang†‡, Zhiwei Xu, Lin Cheng, Ke Zeng, Zhongda Su, Feng Hong, Nan Jia, Wenxuan Shi, Dapeng Li, Chuanchen Luo, Yiqun Chen, Zongyang Ma, Xue Yan, Yang Li, Mingzhe Xing, Hangyu Mao, Bowei Dai, Zhizhao Zeng, Guoliang Fan（\* 共一，† Project Lead，‡ 通讯） |
| **机构** | 中科院自动化所 · 美团 · 山东大学 · 人民大学 · 中科院微电子所 · 上海交大 · NTU · 理想汽车 · 华科 · 中科院计算所 · 清华 |
| **发表** | OpenReview Archive Direct Upload（2026-11-04 公开，非会议录用；截至 2026-12-05 arXiv 未检索到） |
| **链接** | [OpenReview X8epsNeCZk](https://openreview.net/forum?id=X8epsNeCZk)（42 页，CC BY 4.0） |
| **代码 / 资源** | 原文未列代码仓 |
| **类型** | RSI 综述（冻结权重下 Prompt / Memory / Skill / Harness 四组件的经验沉淀机制） |
| **来源** | 小红书笔记《全新RSI综述》（作者团队自荐，2026-12-05） |
| **Zotero** | 待补录（Zotero 未开；无 arXiv/DOI，需 `add-json` 手建条目） |

> 当前仅完成基础收录（2026-12-05 基于 OpenReview 官方元数据、摘要与 PDF 第 1–4、10、32 页核验整理，尚未逐节批读）。

## 一句话与核心机制

问的是「Agent 跑完一次任务，那段经验去了哪里」：在**任务执行模型权重冻结**的前提下，把 Prompt 优化、Memory 进化、Skill 自进化、Harness RSI 四条线放进同一个框架比较。

- **Where（落到哪个组件）**：按「留下来的东西怎样影响后续执行」区分四组件——Prompt＝指令/示例，直接条件化上下文；Memory＝可寻址经验记录，选择性召回；Skill＝可被调用组合的过程；Harness＝运行时结构、接口与配置，负责编排、观测、验证与治理（Table 1）。
- **How（七阶段生命周期）**：Collect → Evaluate → Diagnose → Abstract → Update → Verify → Consolidate。特别区分 **Evaluate（评已有执行，给改动找证据）** 与 **Verify（测候选改动本身）**：触发修改的反馈 ≠ 支持保留的证据。
- **When（何时改、何时退役）**：§9 讨论触发后续更新的条件、多组件需联动更新的情形、保留/修订/退役，以及改进过程本身被改写（Harness²、VERSE、SePO 属于「留下的东西参与生成下一次改动」）。
- **开放问题**：跨组件归因、长期有效性、独立验证；建议做「同任务前后对比 + 有/无某组件对比 + 等信息/等模型/等预算」的受控与纵向评测（Table 7）。

## 与库内其他 RSI 综述的区别

| 综述 | 切分轴 |
|---|---|
| [Two Perspectives](../%5BArxiv%202610.14625%5D%20Survey-RSI-Two-Perspectives%20%28%E5%8C%97%E5%A4%A7%29%20%E2%AD%90/) | 4 组 9 维设计空间 + 深度学习/演化计算映射 |
| [What Improves, Who Drives It](../%5BArxiv%202611.37168%5D%20Survey-RSI-Roadmap%20%E2%AD%90/) | 改什么 × 谁驱动 双轴 |
| [Trustworthy RSI](../%5BArxiv%202610.35193%5D%20Survey-Trustworthy-RSI%20%28%E4%BA%BA%E5%A4%A7%29/) | 可信性风险与约束保持 |
| **本篇** | 冻结权重下 **四组件 × 七阶段**，聚焦「经验→结构」的落点与保留证据 |

## 对我们的用处

- **Skill / Harness 自进化实验设计**：七阶段可直接当消融拆解的坐标（哪一步合并了、哪一步缺 Verify），Table 7 的三类对照（前后、有无组件、等预算）可当实验与写作自检清单。
- **技能库维护**：Evaluate vs Verify、保留/修订/退役的区分，对应我们「被纠正 → 回流技能 → 定期淘汰」的流程门禁。

## BibTeX

```bibtex
@misc{dai2026experience_structure_rsi,
  title={When, Where, and How Experience Becomes Structure: Mechanisms for Recursive Self-Improvement in {LLM} Agents},
  author={Siqi Dai and Jingqing Ruan and Bin Zhang and Zhiwei Xu and Lin Cheng and Ke Zeng and Zhongda Su and Feng Hong and Nan Jia and Wenxuan Shi and Dapeng Li and Chuanchen Luo and Yiqun Chen and Zongyang Ma and Xue Yan and Yang Li and Mingzhe Xing and Hangyu Mao and Bowei Dai and Zhizhao Zeng and Guoliang Fan},
  year={2026},
  howpublished={OpenReview Archive},
  url={https://openreview.net/forum?id=X8epsNeCZk}
}
```
