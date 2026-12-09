# RoboMIND 2.0: A Multimodal, Bimanual Mobile Manipulation Dataset for Generalizable Embodied Intelligence

- **论文**: RoboMIND 2.0: A Multimodal, Bimanual Mobile Manipulation Dataset for Generalizable Embodied Intelligence
- **作者**: Chengkai Hou、Kun Wu、Jiaming Liu、Zhengping Che 等
- **机构**: PKU / 北京人形机器人创新中心 等
- **发表**: arXiv 预印本（2026-02-27）
- **arXiv / DOI**: [arXiv:2512.24653](https://arxiv.org/abs/2512.24653)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2512.24653`，见 [zotero/README.md](../../../zotero/README.md)）

**RoboMIND 2.0** 真实世界数据集：6 种机器人本体、739 个复杂任务上超过 31 万条双臂操作轨迹，含 1.2 万条触觉增强 episode 和 2 万条移动操作轨迹；另为真实环境构建高保真数字孪生，发布 2 万条仿真轨迹支持 sim-to-real。配套提出 **MIND-2** 分层双系统框架，用离线 RL 优化：高层语义规划器 `MIND-2-VLM` 把抽象自然语言指令分解为落地子目标，低层 VLA 执行器 `MIND-2-VLA` 负责执行。

**与主题的关系**: 刘卓洋所在团队的数据底座；双系统框架与 [VLAs-as-Tools](../../Embodied-Agent/%5BArxiv%202605.13119%5D%20VLAs-as-Tools%20%28%E4%B8%8A%E4%BA%A4%29/) 等「规划器 + VLA」路线同构。

## 对我们的用处

- **31 万双臂轨迹 + 触觉 + 移动操作 + 数字孪生**：做双臂 VLA 预训练或评测时可选的大规模真实数据源。

## BibTeX

```bibtex
@article{hou2025robomind20,
  title={RoboMIND 2.0: A Multimodal, Bimanual Mobile Manipulation Dataset for Generalizable Embodied Intelligence},
  author={Hou, Chengkai and Wu, Kun and Liu, Jiaming and others},
  journal={arXiv preprint arXiv:2512.24653},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
