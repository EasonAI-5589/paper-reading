# AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning

- **论文地址**: https://arxiv.org/abs/2505.24298
- **代码 / 项目主页**: [GitHub (`inclusionAI/AReaL`)](https://github.com/inclusionAI/AReaL/)
- **发布日期 / 机构**: 2025-05（NeurIPS 2025），IIIS Tsinghua University / Ant Group / HKUST
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Training-RL-Infra](../README.md) 中**全异步大推理模型强化学习系统**的开山之作，与同组 [Laminar](../%5BArxiv%202510.12633%5D%20Laminar%20%28%E6%B8%AF%E5%A4%A7-%E5%AD%97%E8%8A%82Seed%29/) 分别从陈旧度控制 PPO 与轨迹级无锁异步突破同步 RL 的长尾木桶效应。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

彻底将 Rollout 生成端与 Trainer 更新端解耦，让生成工作节点流式持续产出而不必苦等全批最长思维链结束，配合陈旧度控制机制与解耦 PPO 目标最高提速 **2.77×** 且精度持平反超。

## 核心机制与主要结论

- **全异步生成—训练解耦（Fully Asynchronous RL）**：消除传统同步 RL 中「等同一批最慢长 CoT 结束再整体反向更新」导致的严重 GPU 气泡。
- **陈旧度均衡与 Decoupled PPO Objective**：依据设定最大陈旧上限（如代码 $\eta=4$、数学 $\eta=8$）调控 rollout 与 trainer 吞吐配比，并对异步多版本策略采样的样本采用解耦裁剪目标保证训练不崩。
- **512×H800 聚类规模（64 节点）数学/代码基准评测**：基于 `R1-Distilled-Qwen`（1.5B–32B）在数学竞赛与 LiveCodeBench 上最高获得相比同等卡数同步系统的 **2.77×** 训练墙钟加速，最终推理准确率持平乃至超越。

## 对我们的用处

- 开源可复现的全异步 RL 系统标杆，对于理解长 CoT / 多步推理训练的算法—系统耦合稳定性控制（陈旧度限制 vs 训练塌缩）极其重要。

## BibTeX

```bibtex
@inproceedings{fu2025areal,
  title={AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning},
  author={Fu, Wei and Gao, Jiaxuan and Shen, Xujie and Zhu, Chen and Mei, Zhiyu and He, Chuyi and Xu, Shusheng and Wei, Guo and Mei, Jun and Wang, Jiashu and Yang, Tongkai and Yuan, Binhang and Wu, Yi},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2025},
  eprint={2505.24298},
  archivePrefix={arXiv}
}
```
