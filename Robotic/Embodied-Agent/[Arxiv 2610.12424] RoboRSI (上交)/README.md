# RoboRSI: Stable, efficient, and reusable robot self-evolution in complex real-world environments

- **论文**: RoboRSI: Stable, efficient, and reusable robot self-evolution in complex real-world environments
- **作者**: Zimo Wen、Yijin Chen、Yuxuan Cao、Wendi Chen 等
- **机构**: SJTU（卢策吾组）
- **发表**: arXiv 预印本（2026-10-08）
- **arXiv / DOI**: [arXiv:2610.12424](https://arxiv.org/abs/2610.12424)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.12424`，见 [zotero/README.md](../../../zotero/README.md)）

上海交大（卢策吾组）的机器人自我改进系统，核心是**自顶向下技能细化（TSR）**：把任务分解为复合、原子和基础三级技能，各有明确职责和输入-输出契约；每次执行结果归因到负责的分支，修订只限于该分支。在此结构上，Manager、Planner、Engineer、Reviewer 四个角色协作完成规划、执行、诊断和新技能的验证发布，人通过目标和纠正来引导；稳定的技能序列再固化为可复用的复合技能。移动操作机器人上经过 104 轮发展出多物体家务整理能力；仿真中在 LIBERO、LIBERO-Plus 和 RoboTwin 上取得最高成功率，比最强基线高 2.7–11.0 个点。

**与主题的关系**: 多角色 + 技能契约的具身 RSI，与 [ENPIRE](../%5BArxiv%202606.19980%5D%20ENPIRE%20%28NVIDIA-CMU-Berkeley%29%20%E2%AD%90/) 的四模块闭环、[SEEK](../%5BArxiv%202611.33915%5D%20SEEK%20%28NTU-Microsoft-NUS%29%20%E2%AD%90/) 的证据库对读。

## 对我们的用处

- **技能契约 + 结果归因到分支 + 只改负责的分支**：解决 Skill 演化中「改一处坏一片」的问题，可借鉴到我们的 Skill 版本管理；RoboTwin 结果可对照。

## BibTeX

```bibtex
@article{wen2026roborsi,
  title={RoboRSI: Stable, efficient, and reusable robot self-evolution in complex real-world environments},
  author={Wen, Zimo and Chen, Yijin and Cao, Yuxuan and others},
  journal={arXiv preprint arXiv:2610.12424},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
