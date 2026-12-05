# Fast-RUA: Post-Training a Real-Time Robot-Use Agent

- **论文**: Fast-RUA: Post-Training a Real-Time Robot-Use Agent
- **作者**: Yanjiang Guo、Haodong Yan、Zhide Zhong、Tun Ban 等
- **机构**: RobotEra（星动纪元）RUA Team
- **发表**: 技术报告（TR）（2026-12-03）
- **arXiv / DOI**: [arXiv:2612.06021](https://arxiv.org/abs/2612.06021)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2612.06021`，见 [zotero/README.md](../../../zotero/README.md)）

星动纪元提出面向本地部署、实时运行的开源模型 RUA。两点设计：① 观察到前沿模型会花大量推理做相机内外参与几何计算，于是让模型**直接调用专门的 3D 感知工具**分担这部分负担；② 推理很重要，但长推理链带来大延迟，于是先用简洁推理的专家轨迹对 Qwen 模型做 SFT，再在仿真环境中做 RL。工具 Harness 和简洁的专家轨迹缩短了 rollout，加快 RL 训练，让 Agent 的单次工具调用不到 1 秒。LIBERO 上学习曲线约 10 小时、30 次 RL 更新后达 `88.76%`，超过 GPT-6 Astra 的 80.6% 参考值；在留出的 RoboLab 上基础模型 20.0%，LIBERO RL 把配对零样本成功率从 SFT 后的 42.1% 提到 50.8%。真机上也能零样本实时完成长程任务。

**与主题的关系**: 开源小模型 RUA 的训练配方，与 [uni-robot-agent](../%5BArxiv%202611.01560%5D%20uni-robot-agent%20%28%E6%B8%85%E5%8D%8E-Berkeley%29%20%E2%AD%90/)、[PyRUA-Lean](../%5BArxiv%202610.01939%5D%20PyRUA-Lean%20%28%E5%8C%97%E5%A4%A7-NUS-NVIDIA%29%20%E2%AD%90/) 的 4B Coder 对读。

## 对我们的用处

- **SFT 简洁推理 + 仿真 RL + 3D 工具外包几何计算**：如果要把具身 Agent 蒸到本地小模型上，这是最直接的延迟优化配方。

## BibTeX

```bibtex
@article{robotera2026fastrua,
  title={Fast-RUA: Post-Training a Real-Time Robot-Use Agent},
  author={{RobotEra RUA Team} and Guo, Yanjiang and Yan, Haodong and others},
  journal={arXiv preprint arXiv:2612.06021},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
