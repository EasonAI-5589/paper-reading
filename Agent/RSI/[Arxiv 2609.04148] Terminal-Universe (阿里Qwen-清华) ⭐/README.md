# Terminal-Universe: Turning Agent Trajectories into Scalable Terminal Environments

- **论文**: Terminal-Universe: Turning Agent Trajectories into Scalable Terminal Environments
- **作者**: Jie Wu, Zhenru Zhang, Beichen Zhang, Xuwu Wang 等（含 Yujiu Yang, Dayiheng Liu）
- **机构**: 阿里Qwen-清华
- **发表**: arXiv 预印本（2026-09-03，Alibaba Qwen × Tsinghua）
- **arXiv / DOI**: [arXiv:2609.04148](https://arxiv.org/abs/2609.04148)
- **代码**: 暂未在 arXiv 摘要披露代码链接（阿里 Qwen × 清华）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.04148`，见 [zotero/README.md](../../../zotero/README.md)）

阿里 Qwen 与清华团队针对「开源终端编码轨迹泛滥、但可执行可重查环境极度稀缺」痛点提出的轨迹逆向重建环境系统 `Terminal-Universe`（`2026-09`）。团队发现历史轨迹里的文件工具调用早已暴露工作区内容与结构：**先精确回放记录中的文件修改操作复原出改前残缺工作区，再由 Completion Agent 补齐缺失文件与依赖**，从公开终端轨迹共复原出 **37,300 个可执行环境**。接着沿两轴扩增任务：**广度**（挖掘环境间有向依赖合成跨多个代码库的真实协同任务）与**深度**（引入 User Agent 演化多轮反馈改需求）。在仅 27B 参数 `Qwen3.5-27B` 上做 SFT，即在 `Terminal-Bench 2.1` 猛提 **`+11.9` 分**、多轮 `EvoCode-Bench v2 MT@4` 提 **`+13.8` 分**。

**与主题的关系**: 补足了终端自改进谱系中「从静态失败/成功轨迹大规模翻新可执行环境」的关键环节，与 [Terminal-RSI](../%5BArxiv%202610.22192%5D%20Terminal-RSI%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-NUS%29%20%E2%9C%85%E2%AD%90/) 和 [Terminal-Bench](../../Evaluation-Benchmark/%5BICLR%202026%5D%20Terminal-Bench%20%28Stanford-Anthropic%29%20%E2%9C%85%E2%AD%90/) 紧密对接。

## 对我们的用处

- **把一次性冻结轨迹盘活成可反复采样验证的沙盒 + 跨库依赖扩增**：任何积累了一堆 Agent 日志的场景都可以用这个逆向回放 + 依赖补全模式造出训练与回归评测集。

## BibTeX

```bibtex
@article{wu2026terminaluniverse,
  title={Terminal-Universe: Turning Agent Trajectories into Scalable Terminal Environments},
  author={Wu, Jie and Zhang, Zhenru and Zhang, Beichen and others},
  journal={arXiv preprint arXiv:2609.04148},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
