# Qwen3.8-Omni: Towards Native Omni-Modal Agents

- **论文**: Qwen3.8-Omni: Towards Native Omni-Modal Agents
- **作者**: Qwen Team
- **机构**: Alibaba Qwen
- **发表**: arXiv 预印本 / 技术报告（2026-09-22）
- **arXiv / DOI**: [arXiv:2609.25611](https://arxiv.org/abs/2609.25611)
- **代码**: 暂未在 arXiv 摘要披露 URL（摘要说明已开源 Qwen-MM-Plugins 与 Qwen-Live-Harness）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.25611`，见 [zotero/README.md](../../../zotero/README.md)）

阿里 Qwen 团队于 `2026-09` 发布的原生全模态 Agent 底座 `Qwen3.8-Omni-Flash` 技术报告。模型继承 `Qwen3.8-Next` 的稀疏 MoE 架构并将上下文扩展至 **1M token**，通过原生多模态联合训练在稳住纯文本能力的同时把长程 Agentic 能力直接迁移到音频与视频任务上。能力侧覆盖复杂音视频理解推理、长程规划、视频剪辑、长音视频翻译及音乐驱动 MV/影片生成等；针对现有 Agent 框架缺乏原生音视频工具支持的痛点，阿里同步把系统层补齐，开源轻量插件框架 **Qwen-MM-Plugins** 与实时全模态交互运行框架 **Qwen-Live-Harness**。

**与主题的关系**: 底座架构直接承接同期 [Qwen3.8-Next Architecture](../%5BArxiv%202608.30320%5D%20Qwen3.8-Next-Arch%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/)；系统端开源的 `Qwen-Live-Harness` 把原生模型与实时上下文/记忆/子代理编排打通，可直接与 [Agent/Harness](../../../Agent/Harness-RSI/) 目录中的运行时框架论文对读。

## 对我们的用处

- **文本 Agency 向音视频迁移 + 原生 Harness 配套开源**：提供目前少见的「百万窗全模态底座 × 实时交互 Harness（`Qwen-Live-Harness`）」端到端开源参照系。

## BibTeX

```bibtex
@article{qwen2026omni38,
  title={Qwen3.8-Omni: Towards Native Omni-Modal Agents},
  author={{Qwen Team}},
  journal={arXiv preprint arXiv:2609.25611},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
