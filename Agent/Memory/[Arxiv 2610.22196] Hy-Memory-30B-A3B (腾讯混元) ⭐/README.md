# Hy-Memory-30B-A3B: Attributed Reinforcement Learning for Long-Term Memory Writing

- **论文**: Hy-Memory-30B-A3B: Attributed Reinforcement Learning for Long-Term Memory Writing
- **作者**: Tianxiang Fei, Jiazheng Kang, Mao Zheng, Xingyan He, Xiang Yu
- **机构**: Tencent Hunyuan
- **发表**: arXiv 预印本（2026-10-15）
- **arXiv / DOI**: [arXiv:2610.22196](https://arxiv.org/abs/2610.22196)
- **代码 / 权重**: [Tencent-Hunyuan/Hy-Memory](https://github.com/Tencent-Hunyuan/Hy-Memory) · [模型权重 tencent/Hy-Memory-30B-A3B](https://huggingface.co/tencent/Hy-Memory-30B-A3B)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.22196`，见 [zotero/README.md](../../../zotero/README.md)）

外部记忆系统突破大模型上下文窗限制的能力高度依赖**写入路径（Write Path）模型**的表现——由它决定什么值得存、如何精确表征、新证据到来时如何更新已有持久状态。现有外置记忆方案普遍让超大规模通用模型配合框架专属提示词硬扛写入，既导致部署成本居高不下，又让为单套协议特化的写入器无法跨框架复用。腾讯混元推出专为跨协议长程记忆写入训练的紧凑 MoE 模型 **Hy-Memory-30B-A3B**，同时跨越 **`Mem0`、`MemOS` 与 `Hy-Memory`** 三套主流记忆框架联合训练：1）**Memory On-Policy Distillation（内存同策略蒸馏）**：直接在学生自己生成的记忆库状态上对齐不同框架的写入协议；2）**Memory RL**：以密集每块探针（dense per-chunk probes）、跨块归因奖励（attributed cross-chunk rewards）、防过度写入控制与 chunk 级 GRPO，直接端到端优化下游可回答性；3）训练窗口间持续滚动携带策略自写的真实记忆库，使训练分布严格对齐部署期多窗口累积形态。在固定 20% 基准子样本评测中，Hy-Memory-30B-A3B 在**全部四套记忆框架（含完全未见过的留出框架 `EverMemOS`）均拿下第一**，以 **55.49%** 宏平均分超越 **Claude Opus 5（54.62%）**。

**与主题的关系**: 归属 [Agent/Memory](../) 第 1 节「外置与架构记忆」，把外置记忆从「用大模型套 Prompt 硬写库」推进到「用小尺寸 MoE + 跨协议 OPD + 跨块归因 RL 训练专用 Memory Writer」，与同样用 RL 训练记忆工具使用的 [AgeMem](../%5BArxiv%202601.01885%5D%20AgeMem%20%28%E9%98%BF%E9%87%8C-%E6%AD%A6%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/)、[MemSkill](../%5BNeurIPS%202026%5D%20MemSkill%20%28NTU%29%20%E2%9C%85/) 及腾讯系的 [More-Memory-Worse-Agents](../../Harness-RSI/%5BArxiv%202610.27406%5D%20More-Memory-Worse-Agents%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)（警示写入抽象误差传播）构成正反互补谱系。

## 对我们的用处

- **专用小型记忆写入器 + 跨块归因 RL（Attributed RL）+ 过存惩罚**：做多会话长程记忆系统时，可用 30B-A3B 量级专训模型取代昂贵旗舰担任后台异步 Write Path；训练奖励不能只看单轮抽取格式，而要绑定跨窗口滚动后下游问答可答性与过存抑制。
- **跨框架同策略蒸馏（OPD）避免协议锁定**：在学生自身产生的不完美记忆库上做多种外置框架协议对齐，能显著提升应对未见外部记忆引擎的零样本兼容率。

## BibTeX

```bibtex
@article{fei2026hymemory,
  title={Hy-Memory-30B-A3B: Attributed Reinforcement Learning for Long-Term Memory Writing},
  author={Fei, Tianxiang and Kang, Jiazheng and Zheng, Mao and He, Xingyan and Yu, Xiang},
  journal={arXiv preprint arXiv:2610.22196},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
