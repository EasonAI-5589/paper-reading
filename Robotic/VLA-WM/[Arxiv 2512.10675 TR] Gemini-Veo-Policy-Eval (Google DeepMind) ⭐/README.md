# Gemini-Veo-Policy-Eval: Evaluating Gemini Robotics Policies in a Veo World Simulator

- **论文**: Evaluating Gemini Robotics Policies in a Veo World Simulator
- **作者**: Gemini Robotics Team、Coline Devin、Yilun Du、Debidatta Dwibedi 等
- **机构**: Google DeepMind（Gemini Robotics Team）
- **发表**: 技术报告（TR）（2025-12-11）
- **arXiv / DOI**: [arXiv:2512.10675](https://arxiv.org/abs/2512.10675)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2512.10675`，见 [zotero/README.md](../../../zotero/README.md)）

Google DeepMind 用前沿视频基础模型 **Veo** 搭建生成式策略评测系统，证明视频模型可以覆盖机器人策略评测的全谱：从常规性能、分布外（OOD）泛化，到物理与语义安全探测。系统针对机器人动作条件化和多视角一致性做了优化，并结合生成式图像编辑与多视角补全，沿多个泛化轴合成真实场景的变体（新的交互物体、新背景、新干扰物）。保真度足以准确预测不同策略在常规和 OOD 条件下的相对表现、判断各泛化轴对策略表现的相对影响，并对策略做红队测试，暴露违反物理或语义安全约束的行为。用 8 个 Gemini Robotics 策略检查点、5 个双臂操作任务的 1,600 多次真机评测验证。

**与主题的关系**: 世界模型当策略评测器的大厂样例，与 [VLAW](../%5BarXiv%202602.12063%5D%20Iterative%20Co-Improvement%20of%20VLA%20Policy%20and%20World%20Model%20%28Stanford-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85%E2%AD%90/)、[Ctrl-World](../%5BICLR%202026%5D%20Ctrl-World%20%28Stanford-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85%E2%AD%90/) 对读；具身 Agent 侧见 [Gemini-Robotics-1.5](../../Embodied-Agent/%5BArxiv%202510.03342%20TR%5D%20Gemini-Robotics-1.5%20%28Google%20DeepMind%29%20%E2%AD%90/)。

## 对我们的用处

- **用动作条件视频模型做策略排序、OOD 轴分析与安全红队，并用 1,600+ 次真机评测校验**：正对我们动作条件视频评测方向，可作为「世界模型评测是否可信」的验证协议范本。

## BibTeX

```bibtex
@article{gemini2025geminiveopolicye,
  title={Evaluating Gemini Robotics Policies in a Veo World Simulator},
  author={{Gemini Robotics Team}},
  journal={arXiv preprint arXiv:2512.10675},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
