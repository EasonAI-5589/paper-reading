# Seedance 2.0: Advancing Video Generation for World Complexity

- **论文**: Seedance 2.0: Advancing Video Generation for World Complexity
- **作者**: Team Seedance, De Chen, Liyang Chen, Xin Chen 等（共 171 位）
- **机构**: ByteDance Seed
- **发表**: arXiv 预印本 / Model Card（2026-04-15）
- **arXiv / DOI**: [arXiv:2604.14148](https://arxiv.org/abs/2604.14148)
- **代码**: 暂未在 arXiv 摘要披露代码链接（官方 Model Card，已在开放平台提供）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2604.14148`，见 [zotero/README.md](../../../../zotero/README.md)）

字节跳动 Seed 团队于 2026 年 2 月初正式推出、4 月公布 Model Card 的旗舰原生多模态音视频联合生成底座 `Seedance 2.0`（含低延迟加速版 `Seedance 2.0 Fast`）。相比前代 `Seedance 1.0` 与 `1.5 Pro`，`Seedance 2.0` 采用**统一大规模原生音视频联合生成架构**，同时支持**文本、图像、音频、视频四模态输入**，集成业内极为全面的多模态参考（Multi-modal Reference）与编辑能力（开放平台当前单次支持最多 3 段视频 + 9 张图像 + 3 段音频联合作为条件参考），可直接端到端输出 **4–15 秒、原生 480p / 720p** 的音画同步视频内容，在真实世界复杂物理与多角色交互表现上全面提升。

**与主题的关系**: ByteDance Seed 世界生成主线最新旗舰：前接同门原生音画架构探索 [Seedance 1.5 pro](../%5BArxiv%202512.13507%20TR%5D%20Seedance-1.5-Pro%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/)，在全模态生成能力上可与 [Qwen3.8-Omni](../../LLM/%5BArxiv%202609.25611%20TR%5D%20Qwen3.8-Omni%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 对照，并与 [Robotic/VLA-WM](../../../../Robotic/VLA-WM/) 中的视频物理世界模型（如 `Cosmos Policy`、`Ctrl-World`）形成跨部门技术互参。

## 对我们的用处

- **四模态联合参考范式（Video+Image+Audio+Text → 音画同出）**：打破传统 T2V/I2V 单一条件限制，多段视音频同时约束视角、运动与声学一致性，是视频世界模型迈向可控交互叙事的重要基准。
- **与 Seed 语言/Agent 底座对照（Seed2.0 × Seedance 2.0）**：看清字节 Seed 在「真实世界复杂性」这一共同命题下，语言推理端与视频物理世界生成端两条技术报告线的对齐方式。

## BibTeX

```bibtex
@article{seedance2026v2,
  title={Seedance 2.0: Advancing Video Generation for World Complexity},
  author={{Team Seedance}},
  journal={arXiv preprint arXiv:2604.14148},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
