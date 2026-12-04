# HarnessX: A Composable, Adaptive, and Evolvable Agent Harness Foundry

- **论文**: HarnessX: A Composable, Adaptive, and Evolvable Agent Harness Foundry
- **作者**: Tingyang Chen, Shuo Lu, Kang Zhao, Weicheng Meng, Hanlin Teng, Tianhao Li, Chao Li, Xule Liu, Jian Liang, Zhizhong Zhang, Yuan Xie, Heng Qu, Kun Shao, Jian Luan
- **机构**: Darwin Agent Team
- **发表**: arXiv 预印本（2026-06-12；v3 更新于 2026-07-23）
- **arXiv / DOI**: [arXiv:2606.14249](https://arxiv.org/abs/2606.14249)
- **代码**: [项目主页 darwin-agent.github.io/HarnessX](https://darwin-agent.github.io/HarnessX/)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.14249`，见 [zotero/README.md](../../../zotero/README.md)）

针对主流 Agent Harness 高度定制化、静态固化、换模型或换任务便需重新手搓，且大量执行轨迹未能系统反哺自身改进的现状，本文提出可组合、自适应且可演化的 Harness 铸造厂 **HarnessX**：通过**替换代数（substitution algebra）**模块化装配类型化的 Harness 原语；内置轨迹驱动的多智能体演化引擎 **AEGIS**，依托符号适应与强化学习之间的操作对偶映射（operational mirror）实现定向自我改进；进一步闭合「Harness–模型协同环路」，把收集到的执行轨迹同时回流为 Harness 更新信号与底座模型训练信号。在 ALFWorld、GAIA、WebShop、$\tau^3$-Bench 与 SWE-bench Verified 五个基准上，HarnessX 取得平均 **+14.5%**（最高 **+44.0%**）提升，且在基线最低的场景收获最大幅度增幅。

**与主题的关系**: 归属 [Agent/RSI](../) 方向 3（兼及与模型协同训练思路），作为 [RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/) 对比评估的四个核心先驱演化框架基线之一。

## 对我们的用处

- **原语代数抽象模块化 Harness 设计**：把提示词、工具接口、记忆与控制流拆解为类型化原语和合法替换规则，有助于避免演化过程写出破坏执行契约的非法胶水代码。
- **同轨双用途回流思路**：运行演化期收集的高质量轨迹既可用于符号级 Harness 迭代，也可留存作为后续底座模型微调的候选经验池。

## BibTeX

```bibtex
@article{chen2026harnessx,
  title={HarnessX: A Composable, Adaptive, and Evolvable Agent Harness Foundry},
  author={Chen, Tingyang and Lu, Shuo and Zhao, Kang and Meng, Weicheng and Teng, Hanlin and Li, Tianhao and Li, Chao and Liu, Xule and Liang, Jian and Zhang, Zhizhong and Xie, Yuan and Qu, Heng and Shao, Kun and Luan, Jian},
  journal={arXiv preprint arXiv:2606.14249},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
