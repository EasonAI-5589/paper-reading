# MetaExp: Learning to Self-Improve through Experience via Verifiable Cross-Task Environment Scaling

- **论文**: MetaExp: Learning to Self-Improve through Experience via Verifiable Cross-Task Environment Scaling
- **作者**: Renhao Li, Xinjie Shen, Yang Su, Jianhong Tu 等（含 Dayiheng Liu, Min Yang）
- **机构**: 阿里Qwen-中科院
- **发表**: arXiv 预印本（2026-10-15，Alibaba Qwen × CAS）
- **arXiv / DOI**: [arXiv:2610.21492](https://arxiv.org/abs/2610.21492)
- **代码**: 暂未在 arXiv 摘要披露代码链接（阿里 Qwen × CAS）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.21492`，见 [zotero/README.md](../../../zotero/README.md)）

阿里 Qwen（刘大一恒组）于 `2026-10` 探讨「如何把非参数化经验学习能力内化成可跨任务迁移的模型原语」工作 `MetaExp`。团队指出只在单题内监督会教出题内凑合解法，却教不会“什么经验能带到下一题复用”；为此构建携带可控跨任务复用因子的两类可验证任务族：**Shared-Tool 族**（固定黑盒工具、变换任务实现，逼出工具操作经验）与 **Shared-Workflow 族**（固定隐含流程、变换实体载体，逼出程序性工作流经验）。从 1,000 个任务族筛选 4,956 条序列化交互轨迹微调 `Qwen3.5-122B-A10B` 后**彻底冻结参数**在下游做测试时进化：`AutomationBench` 暴涨 **`+14.8`**、`SpreadsheetBench` **`+8.5`**、`APEX-Agents` **`+2.3`**，且剔除同域训练后增益依然保持。

**与主题的关系**: 从训练侧直接回应了 `Agent/RSI` 中如 [ReasoningBank](../%5BICLR%202026%5D%20ReasoningBank%20%28Google%20Cloud%29%20%E2%AD%90/)、[RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/)、[HarnessRL](../%5BArxiv%202610.26426%5D%20HarnessRL%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) 等非参数经验演化机制对底座“总结/复用经验元能力”的依赖。

## 对我们的用处

- **Shared-Tool / Shared-Workflow 任务族隔离训练**：训练阶段专门喂同家族异载体序列轨迹来内化「提炼经验」元能力，测试时哪怕冻结权重非参数进化上限也会显著拔高。

## BibTeX

```bibtex
@article{li2026metaexp,
  title={MetaExp: Learning to Self-Improve through Experience via Verifiable Cross-Task Environment Scaling},
  author={Li, Renhao and Shen, Xinjie and Su, Yang and others},
  journal={arXiv preprint arXiv:2610.21492},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
