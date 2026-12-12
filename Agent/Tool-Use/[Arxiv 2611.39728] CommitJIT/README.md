# Screenshots Are Not State: Transactional Verification and Compilation for GUI Agents

- **论文**: Screenshots Are Not State: Transactional Verification and Compilation for GUI Agents
- **作者**: Richard Abrich
- **机构**: Independent (Richard Abrich)
- **发表**: arXiv 预印本（2026-11-29，v2 补充回放对照）
- **arXiv / DOI**: [arXiv:2611.39728](https://arxiv.org/abs/2611.39728)
- **代码**: 暂未在 arXiv 摘要披露代码链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.39728`，见 [zotero/README.md](../../../zotero/README.md)）

指出 GUI Agent 的两大结构性陷阱：一方面「截图不等于应用真实状态」（看不到后台标签页、折叠文件夹或未落盘写入），常导致表面点完了实则表单没提交的**静默错误**；另一方面若在**每一步前都加 VLM 裁判反而会因步步假阳性累积把成功率拖垮**。论文提出轻量化运行时包装器 **CommitJIT**，仅在少数**会改写外部状态或触及策略边界的提交点**触发拦截校验，组合「提交前确定性检查 + write-ahead saga 日志 + 分级写后读回（read-back）+ 校准 4B 视觉验证器 + 跨界面升级自修复重放」。在不牺牲任务完成率下，将 `ST-WebAgentBench` 静默错误率（SER）从 **`95.5%` 砍至 `27.3%`**、`OS-Harm` 从 `35.0%` 砍至 `5.0%`、`ERPBench` 从 `31.3%` 降至 **`0%`**，并在 60 次真实 Docker UI 改版中零外泄自治存活 `93.3%`。

**与主题的关系**: 运行时边界事务校验思想与数据分析运行时 [RADAR](../../Harness-RSI/%5BArxiv%202609.32528%5D%20RADAR%20%E2%9C%85/)、以及 `cua-driver`「只在 checkpoint 做 `verify_state`、不在每步盲读」原则高度共振。

## 对我们的用处

- **只在状态提交边界做确定性核验 + 写后读回，不在每一步瞎加 VLM 裁判**：解释了多步长程任务里为什么过度检查不如精准事务边界卡点。

## BibTeX

```bibtex
@article{abrich2026commitjit,
  title={Screenshots Are Not State: Transactional Verification and Compilation for GUI Agents},
  author={Abrich, Richard},
  journal={arXiv preprint arXiv:2611.39728},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
