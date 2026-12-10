# Prorsa: Unleashing the Potential of Prefill-Decode Disaggregation in Agentic Reinforcement Learning

- **论文地址**: https://arxiv.org/abs/2610.16592
- **代码 / 项目主页**: 暂未在论文首页披露代码链接（基于 `Verl` + `SGLang` 实现约 6.4K 行改进）
- **发布日期 / 机构**: 2026-10，Peking University / LLM-Core Xiaomi
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Training-RL-Infra](../README.md) 中**针对多轮 Agentic RL Rollout 阶段特性专门优化的动态 PD 角色切换调度引擎**。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

利用多轮环境交互反复注入 Prefill 的特征（Rollout 可占整轮迭代高达 70%），把动态可切换角色的 PD 分离引入 `VeRL + SGLang` 的 Agentic RL 采样端，基于轨迹生命周期短视预测实现最高 **4.05×** Rollout 整体加速（通用 Agent 最快提速 **7.3×**）。

## 核心机制与主要结论

- **Agentic Rollout 的动态混合特征**：传统单轮推理 RL 只有初始短 Prefill，而多轮工具调用 Agent 在整个 Rollout 期间持续插入长前缀重 Prefill，与长 Decode 严重互相干扰且 PD 比例随轮次实时漂移。
- **轨迹生命周期信号预测 + 动态 PD 角色切换**：实时监测正在运行的每条轨迹所处阶段（LLM 生成 vs 沙盒工具执行残余时间）预测未来短窗口 PD 算力需求，按需触发引擎角色热切换。
- **16×8-GPU 集群大模型实测**：在 `Qwen3-235B`、`DeepSeek-V3.2 (671B)` 与 `MiMo-V2.5-Pro (1T)` 跨同步与异步（staleness=2/8）设置下，端到端 Rollout 加速 **1.11×–4.05×**（其中 DeepSeek-V3.2 在通用 Agent 轨迹耗时从 713–939s 锐减至 **119–128s**，提速 **5.9×–7.3×**）。

## 对我们的用处

- 精准补上了「为什么线上 Serving 的静态 PD 分离直接搬进 Agentic RL 采样还不够」的一课，与本组 `DSec`（沙盒平台）、`TideSand`（沙盒超分保真）共同组成完整的多轮 Agentic RL 基建链条。

## BibTeX

```bibtex
@article{lou2026prorsa,
  title={Prorsa: Unleashing the Potential of Prefill-Decode Disaggregation in Agentic Reinforcement Learning},
  author={Lou, Chiheng and Deng, Xiangwei and Xiao, Bangjun and Ji, Xiaodong and Zhao, Yikai and Jin, Xin and Zhang, Hailin},
  journal={arXiv preprint arXiv:2610.16592},
  year={2026}
}
```
