# HybridFlow: A Flexible and Efficient RLHF Framework

- **论文地址**: https://arxiv.org/abs/2409.19256
- **代码 / 项目主页**: [GitHub (`volcengine/verl`)](https://github.com/volcengine/verl)
- **发布日期 / 机构**: 2024-09（EuroSys 2025），The University of Hong Kong / ByteDance
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Training-RL-Infra](../README.md) 中最具影响力的开源大模型 RL 训练底座之一（即 **`verl`** 论文），定义了「单控制器编排数据流 + 多控制器并发算子」的混合编程模型。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

统一 RL 数据流调度表达灵活性与分布式训推转换零冗余内存重构（`3D-HybridEngine`），成为后续开源社区及异步 RL 系统（如 AReaL、Laminar、Prorsa 等）的核心基准框架。

## 核心机制与主要结论

- **单/多控制器混合编程模型（HybridFlow）**：顶层用极简 Python 单控制器串联 Actor/Critic/Ref/Reward 阶段及 PPO/GRPO/ReMax/Safe-RLHF 算法图，底层各个模型节点各自作为多控制器封装 Megatron/FSDP/vLLM 并行执行。
- **3D-HybridEngine 零冗余重分片**：同一 GPU 上支持 Actor 训练 3D 并行组与 rollout 生成平行策略间的就地参数重分区，将参数重分通信压缩至零显存冗余。
- **128×A100-80GB 集群评测**：覆盖 7B/13B/34B/70B 模型对比 NeMo-Aligner、DeepSpeed-Chat 与 OpenRLHF，PPO 端到端吞吐实现 **1.53×–20.57×** 加速。

## 对我们的用处

- 理解开源大模型 RL/RLHF 训推一体与混合控制器的「教科书级母本」，也是对比后续异步与 Agentic RL 基础设施时必须明确的基础基线。

## BibTeX

```bibtex
@inproceedings{sheng2025hybridflow,
  title={HybridFlow: A Flexible and Efficient RLHF Framework},
  author={Sheng, Guangming and Zhang, Chi and Ye, Zilingfeng and Wu, Xibin and Zhang, Wang and Zhang, Ru and Peng, Yanghua and Lin, Haibin and Wu, Chuan},
  booktitle={Proceedings of the European Conference on Computer Systems (EuroSys)},
  year={2025},
  eprint={2409.19256},
  archivePrefix={arXiv}
}
```
