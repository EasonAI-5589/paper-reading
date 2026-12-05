# CUAnything: Turning Programmatic Workflows into Computer-Use Environments

- **论文**: CUAnything: Turning Programmatic Workflows into Computer-Use Environments
- **作者**: Yuchen Wang, Xiaoying Xing, Tianyu Liu, Kunyu Shi
- **机构**: 北大
- **发表**: arXiv 预印本（2026-12-02）
- **arXiv / DOI**: [arXiv:2612.02927](https://arxiv.org/abs/2612.02927)
- **代码**: 暂未在 arXiv 摘要披露代码链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2612.02927`，见 [zotero/README.md](../../../zotero/README.md)）

解决「已有可编程/API 基准丰富，但对齐同题同校验器的纯 GUI 环境极少」难题的工作流逆转渲染管线 `CUAnything`（`2026-12`）：依据语义契约从源码状态与操作元数据自动生成可复用图形工作台并保持原有确定性验证器不变（已落地为 600 个 `AutomationBench` 工作流 + 246 个 `OfficeQA` 问题）。最震撼的同源配对实证：**同一个 `DeepSeek-V4.1-Flash` 在 600 个 `AutomationBench` 工作流上，走 API 完成率高达 `56.17%`，换成纯截图键鼠 GUI 直接腰斩暴跌至 `9.17%`**（相差 **6×** 以上）。

**与主题的关系**: 与 [GUI vs. CLI](../%5BArxiv%202606.24551%5D%20GUI-vs-CLI%20%28Yale%29%20%E2%AD%90/)、[Unbrowse](../%5BArxiv%202604.00694%5D%20Unbrowse-Shadow-APIs%20%28NUS%29%20%E2%AD%90/) 一起把「能用 API/CLI 就绝不用像素硬点」铁律钉死，同时也为 [Harness Tax for GUI Agents](../../Evaluation-Benchmark/%5BArxiv%202611.36377%5D%20GUI-Harness-Tax%20%28%E4%B8%8A%E6%B5%B7AI%20Lab%29%20%E2%AD%90/) 提供跨接口对照环境。

## 对我们的用处

- **API 56.17% vs GUI 9.17% 的硬核配对证据**：研究/论文引用界面选型依据时的第一手定量锚点，说明 GUI 仅应对齐“必须看视觉或没有 API 的最后一公里”。

## BibTeX

```bibtex
@article{wang2026cuanything,
  title={CUAnything: Turning Programmatic Workflows into Computer-Use Environments},
  author={Wang, Yuchen and Xing, Xiaoying and Liu, Tianyu and Shi, Kunyu},
  journal={arXiv preprint arXiv:2612.02927},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
