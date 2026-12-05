# Seedance 1.5 pro: A Native Audio-Visual Joint Generation Foundation Model

- **论文**: Seedance 1.5 pro: A Native Audio-Visual Joint Generation Foundation Model
- **作者**: Team Seedance, Heyi Chen, Siyan Chen, Xin Chen 等（共 197 位）
- **机构**: ByteDance Seed
- **发表**: arXiv 预印本 / 技术报告（2025-12-15）
- **arXiv / DOI**: [arXiv:2512.13507](https://arxiv.org/abs/2512.13507)
- **代码**: 在线体验：[火山方舟 Seedance 1.5 pro](https://console.volcengine.com/ark/region:ark+cn-beijing/experience/vision?type=GenVideo)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2512.13507`，见 [zotero/README.md](../../../../zotero/README.md)）

字节跳动 Seed 团队于 `2025-12` 发布的原生音视频联合生成基础模型技术报告（从前代纯视觉 `Seedance 1.0` 迈向音画原生同生的关键代际）。模型采用**双分支扩散 Transformer（dual-branch DiT）**，通过**跨模态联合模块（cross-modal joint module）**与专门的多阶段数据管道实现原生音画同步；后训练结合高质量数据集上的 **SFT** 与**多维度奖励模型驱动的 RLHF**，并引入一套实现 **10× 以上推理加速**的推理框架，在多语种/方言精准口型同步（lip-sync）、电影级动态运镜控制及长程叙事连贯性上达到工业级可用水准。

**与主题的关系**: 相比仅公布能力规格的 [Seedance 2.0](../%5BArxiv%202604.14148%20TR%5D%20Seedance-2.0%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) Model Card，`1.5 Pro` 披露了**双分支 DiT + 跨模态联合块 + 多维奖励 RLHF + >10× 加速框架**等更多底层架构与后训练方法细节，读 Seedance 原理时建议从这篇配合 2.0 一起读。

## 对我们的用处

- **双分支 DiT 跨模态耦合 + 多维 RLHF**：适合直接拆解大厂如何在扩散世界模型上把音画对齐、运镜物理连贯与多维人类偏好奖励接入同一套后训练流程。

## BibTeX

```bibtex
@article{seedance2025v15pro,
  title={Seedance 1.5 pro: A Native Audio-Visual Joint Generation Foundation Model},
  author={{Team Seedance}},
  journal={arXiv preprint arXiv:2512.13507},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
