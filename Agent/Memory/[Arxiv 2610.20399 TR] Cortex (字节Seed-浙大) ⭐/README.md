# Cortex: Consolidating Context into Parametric Memory

- **论文**: Cortex: Consolidating Context into Parametric Memory
- **作者**: Jintian Zhang, Feng He, Xinnian Liang, Ziwen Xu, Haoming Xu, Haojing Huang, Shuangzhi Wu, Ningyu Zhang
- **机构**: ByteDance Seed × Zhejiang University
- **发表**: arXiv 预印本（2026-10-14，Technical report）
- **arXiv / DOI**: [arXiv:2610.20399](https://arxiv.org/abs/2610.20399)
- **代码**: 暂未在 arXiv 摘要披露官方仓库链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.20399`，见 [zotero/README.md](../../../zotero/README.md)）

上下文中蕴含的新事实、技能规范或行为偏好可以立竿见影提升模型表现，但只要把上下文移出窗口，这部分能力增益就会瞬间消失。受生物神经科学「系统记忆巩固（Systems Consolidation）」启发，ByteDance Seed 与浙大团队将 **Memory Consolidation（MC，记忆巩固）** 正式定义为：**在严格保持模型原有非目标通用能力不退化的前提下，把上下文带来的增益持久内化到模型权重参数中**，从而将上下文知识编辑、技能学习与行为引导统一在同一优化目标下；同时构建覆盖单次、批量与连续序列化更新的五类任务测试床，联合测量「巩固程度」与「原能力保持率」。所提 **Cortex** 框架先面向待巩固上下文生成一批**前瞻性查询（prospective queries）**去主动预判未来可能的使用方式，再将上下文条件化输出蒸馏为可合并的低秩更新或**结构化前馈网络（FFN）权重更新**。跨越 **4B 至 120B 稠密及 MoE 架构**（含纯文本与多模态大模型），Cortex 在绝大部分设置下均稳居「巩固—保持」帕累托前沿；在 14B 模型经历 **50 次连续序列化事实编辑** 后，`Cortex-Structural` 仍能恢复 **88.9%** 的上下文诱导增益，同时保留高达 **99.8%** 的原始非目标能力。

**与主题的关系**: 归属 [Agent/Memory](../) 第 2 节「参数化记忆与 TTT」，在「把上下文内化成可合并权重而非仅仅存外部文本/LoRA 补丁」方向上，与反思 LoRA 记忆 [ParamMem](../%5BArxiv%202602.23320%5D%20ParamMem%20%28CMU%29%20%E2%9C%85%E2%AD%90/)、测试时免反传内化 [In-Place TTT](../%5BICLR%202026%5D%20In-Place%20TTT%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) 及权×框架协同路线中的 [BaseRSI](../../Harness-RSI/%5BArxiv%202611.24578%5D%20BaseRSI%20%28%E6%B8%AF%E4%B8%AD%E6%B7%B1-NUS%29%20%E2%9C%85/) 紧密衔接。

## 对我们的用处

- **用「前瞻性查询蒸馏 + 结构化 FFN 更新」防连续内化灾难遗忘**：当需要将多轮会话学到的业务知识/用户技能周期性沉入本地模型参数（而非无限拉长系统提示词）时，直接对原始文本做 SFT 极易冲垮通用能力；先合成覆盖未来检索情景的 prospective queries 做蒸馏，再合并结构化 FFN 增量，可将连续 50 轮更新后的原能力保持在 `99.8%`。
- **补齐「单次/批量/序列」三模巩固基准**：评估任何权重级自进化（Weight-Level RSI）或参数记忆方案时，不能只看单题巩固分数，必须强制并测连续多轮写入后的非目标能力保持曲线。

## BibTeX

```bibtex
@article{zhang2026cortex,
  title={Cortex: Consolidating Context into Parametric Memory},
  author={Zhang, Jintian and He, Feng and Liang, Xinnian and Xu, Ziwen and Xu, Haoming and Huang, Haojing and Wu, Shuangzhi and Zhang, Ningyu},
  journal={arXiv preprint arXiv:2610.20399},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
