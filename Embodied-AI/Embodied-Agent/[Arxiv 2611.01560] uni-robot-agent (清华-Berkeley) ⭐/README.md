# uni-robot-agent: Democratizing Robot-Use Agents: A Unified Harness with Open Models

- **论文**: Democratizing Robot-Use Agents: A Unified Harness with Open Models
- **作者**: Jiarui Yuan、Yuxin Zuo、Xiaoyu Huang、Wenbo Zhang 等
- **机构**: Tsinghua（刘知远、丁宁）/ UC Berkeley（Pieter Abbeel）
- **发表**: arXiv 预印本（2026-11-01）
- **arXiv / DOI**: [arXiv:2611.01560](https://arxiv.org/abs/2611.01560)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.01560`，见 [zotero/README.md](../../../zotero/README.md)）

清华与 UC Berkeley 等提出统一的开放权重 RUA Harness `uni-robot-agent`，支持后续训练，降低对闭源前沿模型的依赖。不用特权输入，开箱即用的 `Qwen3.8-Flash-Next` 在 RoboDojo 拿到 31.39 Score，超过已发表的 GPT-6 Astra-RoboProbe 结果（28.97）和许多 VLA / WAM 基线，并在 19 个真机任务上表现有竞争力。跨模型代际、家族与尺寸的分析把有效的 robot use 归结为**四项通用能力**，建议今后的 RUA 训练同时培养这四项。

**与主题的关系**: 开源模型版 RUA 基线；与 [PyRUA-Lean](../%5BArxiv%202610.01939%5D%20PyRUA-Lean%20%28%E5%8C%97%E5%A4%A7-NUS-NVIDIA%29%20%E2%AD%90/) 的 4B Coder 同为「把 RUA 能力训进开源模型」的起点。

## 对我们的用处

- **开放权重 RUA Harness + 四项能力归因**：如果要在自有 GPU 上训练具身 Agent，这是最直接的开源起点。

## BibTeX

```bibtex
@article{yuan2026unirobotagent,
  title={Democratizing Robot-Use Agents: A Unified Harness with Open Models},
  author={Yuan, Jiarui and Zuo, Yuxin and Huang, Xiaoyu and others},
  journal={arXiv preprint arXiv:2611.01560},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
