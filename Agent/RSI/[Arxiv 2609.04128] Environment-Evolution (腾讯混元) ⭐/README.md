# Environment Evolution for Terminal Agents

- **论文**: Environment Evolution for Terminal Agents
- **作者**: Zhiyuan Fan, Tinghao Yu, Yuanjun Cai, Jiang Zhou, Jiangtao Guan, Jincheng Liu, Yun Yang, Dingxin Hu, Zhuo Han, Xing Wu, Feng Zhang, Lilin Wang
- **机构**: Tencent Hunyuan Team
- **发表**: arXiv 预印本（2026-09-03）
- **arXiv / DOI**: [arXiv:2609.04128](https://arxiv.org/abs/2609.04128)
- **代码**: 暂未在 arXiv 摘要披露官方仓库链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.04128`，见 [zotero/README.md](../../../zotero/README.md)）

扩展可验证的交互式终端环境是训练长程终端 Agent 的基石；但随着前沿模型能力快速攀升，静态或从头合成的环境很快变得过于简单而丧失训练梯度。近期部分共演化方案依据模型在线（on-policy）rollout 暴露出的弱点合成难题，但过度绑定当前在线采样策略既限制泛化性，也制约模型持续升级时的教学信号供给。腾讯混元团队提出 **Environment Evolution（环境演化）**：首先从多轮强化学习目标公式出发，推导出直接决定环境难度的**三个正交演化方向**，随后通过「循环工程化的多智能体 Harness（loop-engineered multi-agent harness）」沿这三维方向以**离策略（off-policy）**方式逐代递增环境难度，并在训练过程中按代调度演进环境供给策略学习。在 `Hy4 preview`、`Claude Opus 5` 与 `GPT-5.6 Sol` 上的定量 rollout 验证表明该方法能持续生成更高难度的有效终端环境；在 `Qwen3.6-27B` 与 `Qwen3.6-35B-A3B` 上结合简洁的长程强化学习训练，分别在 Terminal-Bench 2.1 上取得 **+14.4 个百分点** 与 **+18.0 个百分点**的大幅提升。

**与主题的关系**: 归属 [Agent/RSI](../) 方向 4「Harness × 模型权重协同演化」，将演化主体从“Agent 自身 Harness”扩展至“喂给 RL 训练器的交互环境 Harness”，与腾讯混元前沿组的 [Terminal-RSI](../%5BArxiv%202610.22192%5D%20Terminal-RSI%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-NUS%29%20%E2%9C%85%E2%AD%90/)、[Recursive-Self-Rewrite](../%5BArxiv%202610.02826%5D%20Recursive-Self-Rewrite%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) 共同构成混元系终端智能体演化的两大支柱。

## 对我们的用处

- **用外部多智能体 Harness 离策略演化训练环境**：在长程 Agent RL 中，当现有题目接近饱和且 on-policy 合成易过拟合当前策略弱点时，可改用多智能体 Harness 离线逐代推升任务环境复杂度，作为课程调度供给。
- **直接复用多轮学习目标推导的难度维度**：设计合成任务课程表时，应先界定清晰的多轮交互难度正交轴（而非笼统提示「变难一点」），再由多智能体生成+验证环逐代扩增。

## BibTeX

```bibtex
@article{fan2026environment,
  title={Environment Evolution for Terminal Agents},
  author={Fan, Zhiyuan and Yu, Tinghao and Cai, Yuanjun and Zhou, Jiang and Guan, Jiangtao and Liu, Jincheng and Yang, Yun and Hu, Dingxin and Han, Zhuo and Wu, Xing and Zhang, Feng and Wang, Lilin},
  journal={arXiv preprint arXiv:2609.04128},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
