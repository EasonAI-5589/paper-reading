# PyRUA-DataFarm: LLM Agent as a Cost-Efficient Teleoperator for Real-Ready Robot Data

- **论文**: PyRUA-DataFarm: LLM Agent as a Cost-Efficient Teleoperator for Real-Ready Robot Data
- **作者**: Kewei Zhang、Juncheng Ma、Guodong Lv、Duomin Wang 等
- **机构**: PKU DAGroup（周大权组）等
- **发表**: arXiv 预印本（2026-11-03）
- **arXiv / DOI**: [arXiv:2611.05320](https://arxiv.org/abs/2611.05320)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.05320`，见 [zotero/README.md](../../../zotero/README.md)）

PyRUA 系列的造数分支：让编码 Agent 接替遥操作员。Agent 拿到一份数据需求和目标场景下的**一条标定 episode**，在仿真中重建任务——写场景、专家控制器和成功判定器；仿真提供精确动作，再由**以真实图像为条件的视频模型**把每条 rollout 渲染成多视角一致的照片级视频，产出带动作标签、可直接训练并部署到真机的「real-ready」数据；入库前由独立裁判认证专家和每一条渲染 episode。5 个真机任务上，只用农场数据训练的策略与用同量遥操作数据训练的策略相当（100 次试验中 93 vs 84 次成功），在未见过的桌布和彩色光照下仍有 87 次成功，而遥操作数据训练的策略跌到 46 次。每个任务的适配平均 API 花费约 21 美元，之后每条 episode 约 0.8 美元，不需要机器人和操作员。

**与主题的关系**: 系列入口见 [PyRUA-Lean](../%5BArxiv%202610.01939%5D%20PyRUA-Lean%20%28%E5%8C%97%E5%A4%A7-NUS-NVIDIA%29%20%E2%AD%90/)；与 [VLA-WM](../../VLA-WM/) 中用世界模型造数的路线互补。

## 对我们的用处

- **Agent 写仿真 + 视频模型渲染真实感 + 独立裁判把关**：对视频世界模型方向「用生成视频补训练数据」是最直接的成本与效果对照。

## BibTeX

```bibtex
@article{zhang2026pyruadatafarm,
  title={PyRUA-DataFarm: LLM Agent as a Cost-Efficient Teleoperator for Real-Ready Robot Data},
  author={Zhang, Kewei and Ma, Juncheng and Lv, Guodong and others},
  journal={arXiv preprint arXiv:2611.05320},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
