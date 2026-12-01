# Darwin Gödel Machine (DGM): Open-Ended Evolution of Self-Improving Agents

- **论文**: Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents
- **作者**: Jenny Zhang, Shengran Hu, Cong Lu, Robert Lange, Jeff Clune
- **发表**: arXiv 预印本 (v1 2025-05-29，v3 2026-03-12)
- **arXiv / DOI**: [arXiv:2505.22954](https://arxiv.org/abs/2505.22954)
- **代码**: [jennyzzt/dgm](https://github.com/jennyzzt/dgm)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2505.22954`）

Darwin Gödel Machine（DGM）将演化对象从「外部待解函数」推进到「Agent 自身的完整源码」：受哥德尔机与达尔文开放式演化启发，DGM 维护一个不断扩张的编码 Agent 归档池，让 Agent 读取自身失败日志并直接修改自己的工具、补丁验证器、搜索策略与工作流代码，在沙盒编码基准（SWE-bench、Polyglot）上用实证评测驱动迭代。消融表明「开放式踏脚石归档」至关重要——去掉归档只做贪心单线迭代会导致得分大幅坍塌。

**与主题的关系**: 代码级 Agent 递归自改进（RSI）的代表作，也是后续 `Hyperagents (DGM-H)` 与各类自修改 Harness 研究的直接源头。

## 对我们的用处

- 实证了**开放式踏脚石归档（保留低分但有新机制的中间分支）**对避免 Agent 自进化早熟陷入局部最优的决定性作用。
- 提醒我们做代码级 Agent 演化时必须将评测脚本与安全沙盒物理冻结在可编辑范围之外，防自修改越界或破坏验证器。

## BibTeX

```bibtex
@article{zhang2025dgm,
  title={Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents},
  author={Zhang, Jenny and Hu, Shengran and Lu, Cong and Lange, Robert and Clune, Jeff},
  journal={arXiv preprint arXiv:2505.22954},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
