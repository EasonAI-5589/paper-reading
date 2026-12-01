# Hyperagents (DGM-H): Self-Referential Metacognitive Self-Modification

- **论文**: Hyperagents
- **作者**: Jenny Zhang, Bingchen Zhao, Wannan Yang, Jakob Foerster, Jeff Clune, Minqi Jiang, Sam Devlin, Tatiana Shavrina
- **机构**: Meta、University of British Columbia 等
- **发表**: arXiv 预印本（v1 2026-03-19，v2 2026-11-01）
- **arXiv / DOI**: [arXiv:2603.19461](https://arxiv.org/abs/2603.19461)
- **代码**: [facebookresearch/Hyperagents](https://github.com/facebookresearch/Hyperagents)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2603.19461`）

DGM 依赖「任务本身也是编程，因此改写源码就能顺带提升自我修改能力」的对齐假设，难以直接推广到非编程领域。Hyperagents 将任务 Agent（解目标任务）与元 Agent（修改任务 Agent 及元修改程序自身）合一为单一可编辑程序，使「如何产生下一次改进的元过程」本身也可被演化优化（元认知自修改）。作者据此把 DGM 扩展为 DGM-Hyperagents（DGM-H），证明其在编程之外的多样化领域同样能随时间持续涨分，并自发演化出持久记忆、性能追踪等可跨领域迁移、跨轮次累积的元级机制。

**与主题的关系**: 从 `ADAS` → `DGM` 延续到元程序自指演化的核心里程碑，打通跨领域（非纯编程）的元级 RSI。

## 对我们的用处

- 明确区分了「改任务求解器」与「改如何提出改进的元过程（meta-level modification procedure）」两层可编辑面，并给出 `facebookresearch/Hyperagents` 开源参考实现。
- 提醒我们在设计自进化架构时，持久记忆和性能追踪等机制可以作为跨任务迁移的元级组件沉淀下来（注意其开源协议含非商用限制）。

## BibTeX

```bibtex
@article{zhang2026hyperagents,
  title={Hyperagents},
  author={Zhang, Jenny and Zhao, Bingchen and Yang, Wannan and Foerster, Jakob and Clune, Jeff and Jiang, Minqi and Devlin, Sam and Shavrina, Tatiana},
  journal={arXiv preprint arXiv:2603.19461},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
