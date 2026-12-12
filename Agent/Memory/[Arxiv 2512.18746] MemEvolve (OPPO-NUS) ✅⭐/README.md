# MemEvolve: Meta-Evolution of Agent Memory Systems

| 元信息 | |
|---|---|
| **标题** | MemEvolve: Meta-Evolution of Agent Memory Systems |
| **作者** | Guibin Zhang, Haotian Ren, Chong Zhan, Junhao Wang, He Zhu, Wangchunshu Zhou†, Shuicheng Yan†（arXiv v1 另列 Zhenhong Zhou） |
| **机构** | OPPO AI Agent Team, LV-NUS lab |
| **发表** | **ICML 2026**（PMLR Vol. 306, pp. 158215–158234）；arXiv 预印本 2025-12-23 |
| **链接** | [PMLR (ICML 2026)](https://proceedings.mlr.press/v306/zhang26fa.html) \| [arXiv 2512.18746](https://arxiv.org/abs/2512.18746) \| [GitHub](https://github.com/bingreeky/MemEvolve) |
| **Zotero** | `W6I2YGK5`（已标 `read`；2026-12-02 补录 ICML 2026 与 Appendix 批读时 Zotero 本地接口未响应，笔记待同步） |

> 当前深度：完整逐节批读（`00`–`07` 含 Appendix A–C 全量原文、红框架构图、Table 1–3 与 Listing 1 原图）。

## 一句话总结

将 12 种主流自进化记忆系统抽象为 `(Encode, Store, Retrieve, Manage)` 四组件统一接口（**EvolveLab**），并提出双层元进化框架 **MemEvolve**——内层积累经验、外层基于轨迹回放做 **Diagnose-and-Design** 自动改写记忆架构代码；在 4 个深度研究/Agent 基准上最高将 Flash-Searcher 提升 **+17.06 pp**（Kimi K2 on WebWalkerQA），且在 TaskCraft 上演化出的架构可跨任务、跨基座模型、跨多智能体框架直接迁移。

## 核心贡献

1. **EvolveLab 统一代码库（§3, Table 1, Appendix A）**：将 12 套主流自进化记忆系统分解到 `(Encode, Store, Retrieve, Manage)` 模块化设计空间，以统一基类 `BaseMemoryProvider` 和标准化数据载体（`MemoryItem` / `TrajectoryData` / `MemoryRequest/Response`）支持在线与离线公平评测。
2. **MemEvolve 双层元进化框架（§4, Figure 3）**：内层从空库出发在线积累经验并汇总 `(Perf, -Cost, -Delay)` 三维反馈；外层通过 Pareto 排序筛选父代，再经 **Diagnosis（轨迹回放生成缺陷画像）→ Design（约束在四组件接口内定向改写代码）** 演化下一代记忆架构。
3. **跨任务 / 跨模型 / 跨框架泛化验证（§5, Table 2–3, Figure 4–7）**：Flash-Searcher + GPT-5-mini 在 xBench 达 **74.0%**、WebWalkerQA 达 **74.71%**、GAIA pass@1 达 **73.33%**（pass@3 达 **80.61%**）；TaskCraft 演化出的架构迁移至 Kimi K2、DeepSeek V3.2 及未见多智能体 OWL-Workforce / CK-Pro 均取得一致正增益。

## 对我们的用处

- **Agent 记忆与防污染设计（Agent/Memory 方向）**：自动演化出的优胜架构（Riva / Cerebra）不约而同收敛到「只摄入成功轨迹 + 检索侧阈值/LLM Guardrail 门控 + 周期性图剪枝整合」，证实长程 Agent 记忆应优先控噪音、宁缺毋滥，再谈增量写入。
- **代码级自进化与 Harness 搜索（Agent/RSI 与 Harness 方向）**：「窄抽象基类契约（`BaseMemoryProvider`）+ 三维 Pareto 筛选 + 失败轨迹回放诊断 → 契约内定向代码改写」的 Diagnose-and-Design 范式，可直接用于模块化 Harness 与技能演化，兼顾可执行性与跨框架可插拔性。

## 核心架构与接口（Figure 3、Table 1、Listing 1）

![Figure 3 编号红框标注](images/annotated/1af20d64cdbcdc45be860047638aecc702bea06d89aceb80791ac3e2be31aaeb-boxes.png)
*Figure 3（原文 p.6，红框标注版）：`[1]` EvolveLab 四组件搜索空间；`[2]` 双层演化迭代（每轮空库起步累积经验并汇总三维反馈）；`[3]` 按 `(Perf, -Cost, -Delay)` 做 Pareto 排序选父代；`[4]` Meta Evolver 回放 PASS/FAIL 轨迹产出 Diagnosis Report 并在四组件契约内改写代码生成后代。*

![Table 1](images/6ca46fa0abfd9009660e6a061daf6d526ad3192d6d7c01586da475a751e41571.jpg)
*Table 1（原文 p.5）：EvolveLab 收录的 12 套记忆系统分类——仅 3 套支持多智能体，早期 7 套（I–VII）均缺少 `Manage` 模块。*

![Listing 1](images/listing1-base-memory-provider.png)
*Listing 1（原文 Appendix A.1, p.18–19）：`BaseMemoryProvider(ABC)` 统一抽象基类（`provide_memory` / `take_in_memory` / `initialize`）。*

## 关键结果（Table 2 & Table 3）

![Table 2](images/297ba0ebb22070ff06038c54bf7d23956220b82e921f2a3a6e1fe2621ccc8b81.jpg)
*Table 2（原文 p.8）：四大基准 Pass@1–3 主结果表。MemEvolve + Flash-Searcher (GPT-5-mini) 在 GAIA pass@3 达 **80.61%**；跨模型迁移至 Kimi K2 在 WebWalkerQA 提升 **+17.06 pp**（52.35→69.41）。*

![Table 3](images/f61f21b8515e455950203a8589493a8d0c90bfd5ef5cf482fa38f5e1f5c211df.jpg)
*Table 3（原文 p.9）：Flash-Searcher + GPT-5-mini 接入 7 种人工记忆与 MemEvolve 的准确率、每题 API 成本、延迟与步数对比。MemEvolve 唯一三库全正增益且 API 成本持平 No-Memory（GAIA `$0.085` vs `$0.086`），但延迟上升（GAIA 693.33s vs 505.46s）。*

| 核心指标速查 | 数值 |
|---|---|
| EvolveLab 覆盖系统 | 12 种（Voyager, ExpeL, AWM, G-Memory, Agent-KB, Memp, EvolveR 等） |
| 模块化基因型 | 4 组件（Encode, Store, Retrieve, Manage） |
| 演化预算 | $K_{\max}=3$ 轮，$K=1$ 父代，$S=3$ 后代，每轮 60 轨迹（40 新 + 20 复用） |
| 最大单库提升 | **+17.06 pp**（Kimi K2 + Flash-Searcher on WebWalkerQA） |
| 跨框架相对增益（Fig. 4） | OWL-Workforce **+2.7% ~ +11.9%**；CK-Pro **+4.2% ~ +16.1%** |

## 📖 批读导航

| Section | 内容 |
|---|---|
| [00 - Abstract](sections/00-abstract.md) | 摘要 + Figure 1 & 2 |
| [01 - Introduction](sections/01-introduction.md) | 动机：静态记忆架构的局限 + 自适应学习者类比 |
| [02 - Related Work](sections/02-related-work.md) | LLM Agent 系统 + Agent Memory 架构综述 |
| [03 - EvolveLab](sections/03-evolvelab.md) | 形式化 + 四组件模块化设计空间 + Table 1 + 统一代码库 |
| [04 - MemEvolve](sections/04-memevolve.md) | 双层进化 + Figure 3 红框精讲 + Diagnose-and-Design 进化算子 |
| [05 - Experiments](sections/05-experiments.md) | 四大基准主表（Table 2–3）+ 跨域迁移（Fig. 4）+ 演化动态（Fig. 5–7） |
| [06 - Conclusion](sections/06-conclusion.md) | 总结 + 贡献者 |
| [07 - Appendix](sections/07-appendix.md) | EvolveLab 接口与数据载体（Listing 1 / A.2）+ 数据集口径 + Lightweight/Riva/Cerebra 流程图（Fig. 8–10） |

## 局限与读者批判

- **作者写明的边界（§5.3 末）**：TaskCraft 演化出的架构适用于相近的深度搜索/工具使用任务族，难以直接迁移至具身操作等环境与动作空间截然不同的任务族，仍需借助 MemEvolve 做领域重演化。
- **阅读分析（非原文主张）**：
  1. **GAIA 演化/评测边界重叠**：Appendix B.1 注明 GAIA 所用架构在 **GAIA Level-1（53 题）+ 67 道 TaskCraft** 上演化，但 Table 2 直接在完整 GAIA 165 题（含 L1）上汇报成绩；WebWalkerQA 与 xBench 严格仅用 TaskCraft 演化，迁移证据更干净。
  2. **外层搜索成本未入 Table 3 账单**：Table 3 仅统计推理期每题 API 费用，未核算 3 轮 × 3 候选 × 60 轨迹（~540 次完整运行 + Meta-Evolver 诊断生成）的搜索成本，且 GAIA 推理延迟上升 +37%（505.46s → 693.33s）。
  3. **搜索深度较浅且对比表不完整**：$K_{\max}=3, K=1, S=3$ 实为贪心 beam=1 的 3 步搜索，缺少「无诊断纯变异」消融；且 EvolveLab 实现 12 套系统，但 Table 3 仅对比了 7 套，2025 下半年带 `Manage` 的 5 套强基线（G-Memory、SkillWeaver、Agent-KB、Memp、EvolveR）均未放进 Table 3。

## 与相关工作及 Agent 主线的关系

| 论文 | 关系 |
|---|---|
| **[G-Memory](../%5BNeurIPS%202025%20Spotlight%5D%20G-Memory%20%28NUS-%E5%90%8C%E6%B5%8E-NTU%29%20%E2%9C%85/)**（同作者） | EvolveLab 中 12 套基线之一；三层图记忆 |
| **[MemGen](../%5BICLR%202026%5D%20MemGen%20%28NUS%29%20%E2%9C%85/)**（同作者） | 生成式隐式记忆；MemEvolve 面向显式记忆系统的上层架构搜索 |
| **[MemSkill](../%5BNeurIPS%202026%5D%20MemSkill%20%28NTU%29%20%E2%9C%85/)** | 将记忆操作本身变成可学习可进化 skill，与 MemEvolve 在「元层改写记忆机制」上高度互补 |
| **[AlphaEvolve](../../Harness-RSI/%5BArxiv%202506.13131%5D%20AlphaEvolve%20%28DeepMind%29%20%E2%9C%85%E2%AD%90/) / [Meta-Harness](../../Harness-RSI/%5BArxiv%202603.28052%5D%20Meta-Harness%20%28Stanford%29%20%E2%AD%90/)** | 同属 `Agent/RSI` 代码级演化谱系，MemEvolve 将演化对象约束在 Memory 四组件接口内 |
| **[JIT-Agent](../../Harness-RSI/%5BArxiv%202608.25593%5D%20JIT-Agent%20%28NUS-NTU%29%20%E2%9C%85/)**（同一作） | 后续工作：从演化记忆一个模块，扩到训练模型按题现写整套 Harness |

## BibTeX

来自 PMLR ICML 2026 官方页面（[v306/zhang26fa](https://proceedings.mlr.press/v306/zhang26fa.html)，2026-12-02 核对）：

```bibtex
@InProceedings{pmlr-v306-zhang26fa,
  title     = {{M}em{E}volve: Meta-Evolution of Agent Memory Systems},
  author    = {Zhang, Guibin and Ren, Haotian and Zhan, Chong and Wang, Junhao and Zhu, He and Zhou, Wangchunshu and Yan, Shuicheng},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {158215--158234},
  year      = {2026},
  editor    = {Zhang, Tong and Dudik, Miroslav and Jaggi, Martin and Agarwal, Alekh and Li, Sharon and Schuurmans, Dale and Zhu, Jerry and Berkenkamp, Felix and Dong, Hanze and Bietti, Alberto},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  month     = {06--11 Jul},
  publisher = {PMLR},
  pdf       = {https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fa/zhang26fa.pdf},
  url       = {https://proceedings.mlr.press/v306/zhang26fa.html}
}
```
