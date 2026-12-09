# Qwen-CUA: Native Computer Use for (almost) Everything

- **论文**: Qwen-CUA: Native Computer Use for (almost) Everything
- **作者**: Dunjie Lu, Shuai Bai, Tianyi Bai, Sicheng Fan 等（Alibaba Qwen，共 46 位）
- **机构**: 阿里Qwen
- **发表**: arXiv 预印本 / 技术报告（2026-08-03）
- **arXiv / DOI**: [arXiv:2608.02352](https://arxiv.org/abs/2608.02352)
- **代码**: 暂未在 arXiv 摘要披露代码仓库（阿里 Qwen-CUA 技术报告）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2608.02352`，见 [zotero/README.md](../../../zotero/README.md)）

阿里 Qwen 团队（白帅等）于 `2026-08` 发布的原生桌面通用 Computer-Use 底座技术报告（主干 **397B-A17B MoE** + 超万亿参数 `Qwen-CUA-Max`）。模型不依赖 DOM 树或无障碍树、纯靠屏幕截图 + 键鼠完成几乎一切通用软件操作；在脚手架上保留最多 20 张近期截图并**按固定块折叠更早视觉历史以保住 Prompt Prefix KV 缓存**。训练侧搭设近 **10 万 vCPU 并发云端调度集群**、构建约 **40,000 个可验证真实任务**并做整轨可验证 RL + 轨迹切片，在 `OSWorld-Verified` 达 **`86.2%`（Max `87.6%`）**、`OSWorld 2.0` 部分完成 **`53.3%`**，且使 `RedTeamCUA` 攻击成功率从 `36.6` 降至 **`16.4`**。

**与主题的关系**: 代表纯像素端到端 RL 训出来的 CUA 模型上限，与 [GUI vs. CLI](../%5BArxiv%202606.24551%5D%20GUI-vs-CLI%20%28Yale%29%20%E2%AD%90/)、[CUAWright](../%5BArxiv%202610.04116%5D%20CUAWright%20%28Microsoft%29%20%E2%AD%90/)（纯 CLI 终端流派）以及 [Qwen3.8-Omni](../../../Foundation-Models/LLM/%5BArxiv%202609.25611%20TR%5D%20Qwen3.8-Omni%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 共同划清开源原生视觉接地与接口抽象的边界。

## 对我们的用处

- **视觉历史按固定块折叠保 Prompt Prefix 缓存**：任何多模态长程 GUI Agent 都需要解决老截图撑爆上下文同时又不破坏前缀缓存的问题，固定块折叠是很干净的工程解法。

## BibTeX

```bibtex
@article{lu2026qwencua,
  title={Qwen-CUA: Native Computer Use for (almost) Everything},
  author={Lu, Dunjie and Bai, Shuai and Bai, Tianyi and others},
  journal={arXiv preprint arXiv:2608.02352},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
