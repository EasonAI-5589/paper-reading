# TwinRL-VLA: Digital Twin-Driven Reinforcement Learning for Real-World Robotic Manipulation

- **论文**: TwinRL-VLA: Digital Twin-Driven Reinforcement Learning for Real-World Robotic Manipulation
- **作者**: Qinwen Xu、Jiaming Liu、Rui Zhou、Shaojun Shi 等
- **机构**: PKU / HKUST / Tsinghua（Gao Huang）等
- **发表**: arXiv 预印本（2026-02-09）
- **arXiv / DOI**: [arXiv:2602.09023](https://arxiv.org/abs/2602.09023)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2602.09023`，见 [zotero/README.md](../../../zotero/README.md)）

**TwinRL**：数字孪生与真实世界协同的 VLA 强化学习框架。作者通过系统的真机实验发现，在线 RL 的有效探索空间与 SFT 的数据分布紧密相关。方法：先用手机拍摄的场景高效重建高保真数字孪生，实现真实与仿真环境的双向迁移；SFT 预热阶段用数字孪生扩展探索空间，拓宽轨迹数据分布的支撑；在此初始化上提出仿真到真实的引导式探索，在数字孪生中高效并行地做在线 RL，再引导真机探索，加快真实世界 RL。

**与主题的关系**: 与 [RLinf](../%5BarXiv%202509.15965%5D%20RLinf%20%28%E6%B8%85%E5%8D%8E-%E5%8C%97%E5%A4%A7-Berkeley%29%20%E2%9C%85%E2%AD%90/)、[WoVR](../%5BarXiv%202602.13977%5D%20WoVR%20World%20Models%20as%20Reliable%20Simulators%20for%20VLA%20RL%20%28%E6%B8%85%E5%8D%8E-%E4%B8%AD%E7%A7%91%E9%99%A2%29%20%E2%9C%85/) 同属 VLA RL 训练线；这里的「世界模型」是手机重建的数字孪生而非视频模型。

## 对我们的用处

- **在线 RL 的探索空间由 SFT 分布决定，先用孪生扩分布再 RL**：给 VLA 真机 RL 规划数据与探索预算时的直接经验。

## BibTeX

```bibtex
@article{xu2026twinrl,
  title={TwinRL-VLA: Digital Twin-Driven Reinforcement Learning for Real-World Robotic Manipulation},
  author={Xu, Qinwen and Liu, Jiaming and Zhou, Rui and others},
  journal={arXiv preprint arXiv:2602.09023},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
