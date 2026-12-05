# OmniBrain-0: A Unified Agentic Model for Embodied Intelligence

- **论文**: OmniBrain-0: A Unified Agentic Model for Embodied Intelligence
- **作者**: Xiaomi Embodied Intelligence Team、Yuechen Luo、Chong He、Fang Li 等
- **机构**: Xiaomi / University of Macau / Tsinghua
- **发表**: 技术报告（TR）（2026-10-26）
- **arXiv / DOI**: [arXiv:2610.36013](https://arxiv.org/abs/2610.36013)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.36013`，见 [zotero/README.md](../../../zotero/README.md)）

小米具身智能团队的轻量统一具身 Agent：用一个共享的高层决策模型统筹**操作与导航**，内含任务理解、规划、进度跟踪与基于反馈的失败恢复。训练分三步：具身预训练 → 领域专家 Agent 蒸馏 → **多教师 on-policy 蒸馏（MOPD）**，先把强教师的交互经验蒸进操作 / 导航专家，再合并进 OmniBrain-0，统一发生在学到的决策模型里，而不只停留在工具接口层。另提出 **Rubric-Guided RSI** 数据飞轮：Meta-Agent 把执行证据改写成细化的评分细则、步级提醒与已验证轨迹，更新专家后再经 MOPD 回收。评测覆盖 LIBERO-Pro / Plus、RoboCasa365、RoboTwin 2.0、R2R-CE 与多项真机操作任务。

**与主题的关系**: 把 RSI 数据飞轮直接接进具身底座训练的大厂样例，与 [ME-Brain-1.0](../%5BArxiv%202609.24271%20TR%5D%20ME-Brain-1.0%20%28%E7%90%86%E6%83%B3%E6%B1%BD%E8%BD%A6%29%20%E2%AD%90/) 的「部署即演化」对读。

## 对我们的用处

- **Meta-Agent 把执行证据改写成 rubric 与步级提醒的数据飞轮**：做具身 RSI 时把失败轨迹变成可训练信号的现成范式；其 RoboTwin 2.0 结果可与我们的闭环评测对照。

## BibTeX

```bibtex
@article{xiaomi2026omnibrain0,
  title={OmniBrain-0: A Unified Agentic Model for Embodied Intelligence},
  author={{Xiaomi Embodied Intelligence Team} and Luo, Yuechen and He, Chong and others},
  journal={arXiv preprint arXiv:2610.36013},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
