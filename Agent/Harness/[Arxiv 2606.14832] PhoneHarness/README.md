# PhoneHarness: Harnessing Phone-Use Agents through Mixed GUI, CLI, and Tool Actions

- **论文**: PhoneHarness: Harnessing Phone-Use Agents through Mixed GUI, CLI, and Tool Actions
- **作者**: Chenxin Li, Zhengyao Fang, Zhengyang Tang, Pengyuan Lyu, Xingran Zhou, Xin Lai, Fei Tang, Liang Wu, Yiduo Guo, Weinong Wang, Junyi Li, Yi Zhang, Yang Ding, Huawen Shen, Sunqi Fan, Shangpin Peng, Zheng Ruan, Anran Zhang, Benyou Wang, Chengquan Zhang, Han Hu（共 21 人）
- **机构**: Tencent Hunyuan 等
- **发表**: arXiv 预印本（2026-06-12）
- **arXiv / DOI**: [arXiv:2606.14832](https://arxiv.org/abs/2606.14832)
- **代码**: [PhoneHarness/PhoneHarness](https://github.com/PhoneHarness/PhoneHarness) · [项目主页](https://phoneharness.github.io/)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.14832`，见 [zotero/README.md](../../../zotero/README.md)）

现有手机端 Agent 研究大多把代理视作“看屏幕截图 → 输出点击/滑动”的纯 GUI 控制器，并仅按目标 App 终态页面打分；然而真实手机工作流往往需要在 **App 图形界面（GUI）、设备端命令行（CLI）与宿主机结构化工具** 之间按代价和可靠性灵活切换，且必须留下实际副作用发生的确凿证据。腾讯混元团队提出混合动作执行框架 **PhoneHarness** 与配套评测基准 **PhoneHarness Bench**：前者在设备侧 Agent 循环中统一调度 GUI、CLI 与宿主机工具动作，融合**确定性动作面路由（deterministic action routing）**、**有界 GUI 委派（bounded GUI delegation）**以及**可审计执行轨迹**；后者直接检验可观测的真实副作用是否发生，而非仅检查模型最后是否给出了看似合理的文本答复。在人工标注评测划分上，PhoneHarness 达到 **75.0%** 通过率，超越最强非 PhoneHarness 设置 **+12.9 个百分点**，表明可靠移动自动化的关键不在单纯提升视觉 GUI 点击，而在动作面路由与可验证执行闭环。

**与主题的关系**: 在 [Agent/Harness](../) 中把 Harness 设计从纯命令行/代码环境拓展至「GUI + CLI + Tool」混合动作空间与真实副作用审计，亦是与 [Evaluation-Benchmark](../../Evaluation-Benchmark/) 强交叉的代表基准。

## 对我们的用处

- **混合动作面路由优先于强压单一 GUI 路径**：做移动端或桌面设备自动化 Harness 时，能用 CLI / 结构化工具完成的状态读写应走确定性接口，仅在无 API 界面时把子步骤有界委派给 GUI 视觉循环，可大幅压低操作误差与步数。
- **按可观测副作用验收任务完成**：评测或回放端到端设备工作流时，验证器必须检查真实系统副作用和可审计轨迹，杜绝 Agent 口头汇报完成却未落盘的假阳性。

## BibTeX

```bibtex
@article{li2026phoneharness,
  title={PhoneHarness: Harnessing Phone-Use Agents through Mixed GUI, CLI, and Tool Actions},
  author={Li, Chenxin and Fang, Zhengyao and Tang, Zhengyang and Lyu, Pengyuan and Zhou, Xingran and Lai, Xin and Tang, Fei and Wu, Liang and Guo, Yiduo and Wang, Weinong and Li, Junyi and Zhang, Yi and Ding, Yang and Shen, Huawen and Fan, Sunqi and Peng, Shangpin and Ruan, Zheng and Zhang, Anran and Wang, Benyou and Zhang, Chengquan and Hu, Han},
  journal={arXiv preprint arXiv:2606.14832},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
