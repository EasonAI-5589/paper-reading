# DEEPPLANNING: Benchmarking Long-Horizon Agentic Planning with Verifiable Constraints

- **论文**: DEEPPLANNING: Benchmarking Long-Horizon Agentic Planning with Verifiable Constraints
- **作者**: Yinger Zhang\*, Shutong Jiang\*, Renhao Li\*, Jianhong Tu, Yang Su, Lianghao Deng, Xudong Guo, Chenxu Lv, Junyang Lin（Qwen Team, Alibaba Group）
- **发表**: arXiv 预印本（2026-01-26）
- **arXiv / DOI**: [arXiv:2601.18137](https://arxiv.org/abs/2601.18137)
- **项目主页**: [Qwen-Agent DeepPlanning](https://qwenlm.github.io/Qwen-Agent/en/benchmarks/deepplanning/)
- **Zotero**: 待补录（见 [zotero/README.md](../../../zotero/README.md)）

针对现有工具调用基准重局部单步动作而忽视全局预算/跨子任务耦合优化、传统规划基准又架空主动环境搜寻的不足，阿里 Qwen 团队构建了带离线数据库沙盒与全代码规则校验的长程规划基准 **DeepPlanning**，系统评测 **主动信息获取（Proactive Information Acquisition）**、**局部约束推理（Local Constrained Reasoning）** 与 **全局约束优化（Global Constrained Optimization）** 三大核心能力。基准聚焦两大真实高耦合场景（Table 1）：① **Travel Planning**：**120 道**独立任务（均提供中英双语版本 `120 ZH / 120 EN`），每题配备 7 个隔离任务子库（基于飞猪、高德及网页检索等真实城市交通、酒店、餐饮与景点数据）、`9` 个 Python API、均值 **7,708 条**记录，要求输出分钟级连续跨日行程与逐项预算汇总；② **Shopping Planning**：**120 道**英文任务，每题配 3 个子库、`15` 个 API、均值 **171 条**记录，要求从用户隐含画像（尺码、地址等）与多品属性出发，结合满减优惠券叠加规则求解全局最优总价并返回结构化 JSON 购物车。构造管线采用「数据库与分层工具设计 → 基于唯一最优解的逆向三层任务生成（基础骨架 + 个性化约束 + 仅能靠工具发现的隐式环境约束如余票不足、景点闭馆日、先贵后折券）→ 人类专家终审」，并全程以程序化规则判分（Travel 先用 `Qwen-Plus-2507` 标准化解析，再计 8 维度 21 检查点的 `Commonsense Score`、全过才得 1 的 `Personalized Score`、二者均值 `Composite Score` 与双满分 `Case Accuracy`；Shopping 计单品匹配率 `Match Score` 与整车全对 `Case Accuracy`）。在单任务最多 `400` 次工具调用、每题跑 `4` 次取均值（Travel 取中英均值）下评测 25 组推理/非推理配置（Table 2）：① **约束级局部高分掩盖端到端极度脆弱**——综合榜首 `OpenAI/GPT-5.2-high` 平均 `Case Accuracy` 仅 **44.6%**（Travel `Case Acc 35.0%` / `Composite 85.8`；Shopping `Case Acc 54.2%` / `Match 84.8`），其后依次为 `Claude-4.5-Opus (w/ thinking)` **33.9%**（Travel `22.7%` / Shopping `45.0%`）、`GPT-5-high` **31.6%**（`18.9% / 44.2%`）、`Gemini-3-Flash-Preview` **28.8%**（Travel 仅 `5.9%` 而 Shopping `51.7%`）、`Qwen3-Max (w/ thinking)` **28.7%**（`13.8% / 43.5%`）、`o3` **24.9%**（`11.3% / 38.5%`）、`Gemini-3-Pro-Preview` **23.2%**（`0.7% / 45.8%`）、`DeepSeek-V3.2 (w/ thinking)` **21.6%**（Travel 仅 `0.7%` / Shopping `42.5%`）；非推理模型最高 `Claude-4.5-Opus (w/o thinking)` 仅 **26.3%**（Travel `6.7%` / Shopping `45.8%`），`GPT-5.2-none` 仅 **4.5%**。② **显式思考与交互节奏权衡（Sec 4.3）**——开启 thinking 普遍显著提效且减少试错（如 `Claude-4.5-Opus` 开启后均分由 `26.3% → 33.9%` 且交互轮数 `16.9 → 12.5`、工具调用 `79.5 → 72.9`）；`GPT-5.2-high` 靠平均 ~`224` 次工具调用与串行精检比并行风格的 `GPT-5.1-high` 多约 `10×` 轮次换取 `+12.7%` 增益。③ **140 条 `Claude-4.5-Opus (w/ thinking)` 失败轨迹归因（80 Travel + 60 Shopping，Sec 4.5）**：误差由 **全局优化失败（Pattern C：101 例 Travel / 52 例 Shopping）**（时间重叠、跨日多样性缺失、跨商品与优惠券组合非最优）与 **隐式环境约束违背（Pattern B2：86 例 Travel / 21 例 Shopping）**（如 4 人出行预订仅剩 2 张余票的航班）主导，叠加 **信息获取失误（Pattern A）**（随景点数增加漏查城内交通耗时、参数格式错，或把工具查到的 `¥100` 在终稿篡改写成 `¥150` 的“事实替换”）。

**与主题的关系**: 将「主动工具寻源 + 局部/隐式环境约束 + 全局预算与时空组合优化」整合于离线可复现沙盒的长程规划基准代表作，定量暴露当前前沿模型在全局一致性校验与回溯上的结构性短板。

## 对我们的用处

- **“唯一最优解逆向构造 + 编译为可执行断言”的基准设计范式**：先建库并逐层注入显隐约束同时回调候选池保证唯一可行解，再将个性化约束直接转为代码校验，可有效避开开放规划任务的多解歧义与 LLM 裁判偏差。
- **局部满足率与整案通过率的双轨对比指标**：`Composite 85.8` vs `Case Acc 35.0%`（或 `Match 84.8` vs `Case Acc 54.2%`）直观刻画了“单点全能找对、全局串起来就崩”的长程规划瓶颈。
- **三层错因分类与“事实置换”隐患**：区分信息漏查/事后篡改（A）、隐式环境约束漏检（B）与全局组合回溯缺失（C），提示长程 Agent 在汇报交付前需要独立的全局可行性校验器。

## BibTeX

```bibtex
@article{zhang2026deepplanning,
  title   = {DEEPPLANNING: Benchmarking Long-Horizon Agentic Planning with Verifiable Constraints},
  author  = {Zhang, Yinger and Jiang, Shutong and Li, Renhao and Tu, Jianhong and Su, Yang and Deng, Lianghao and Guo, Xudong and Lv, Chenxu and Lin, Junyang},
  journal = {arXiv preprint arXiv:2601.18137},
  year    = {2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
