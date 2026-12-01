# 读论文学到的做法（待回流到 agent-skills）

读完一篇论文后，把它教会我们的**做法**记在这里，攒够了再用 `update-skill` 给 `EasonAI-5589/agent-skills` 开 PR。规则见 [AGENTS.md](AGENTS.md) 的「经验回流」。

只记做法，不记论文结论。一条经验要能回答「下次读、写或画的时候，具体哪一步会因此不一样」。

## 归到哪个技能

| 类别 | 记什么 | 回流到 |
|---|---|---|
| 读法 | 怎么读得更快更准：先看哪、怎么核对数字、哪类说法要追到附录 | `paper-reading` |
| 写法 | 这篇论文的写法值得学的地方：摘要和引言怎么搭、贡献怎么立、实验怎么排、怎么回应质疑 | `research-paper-writing`（段落和章节）、`ml-paper-writing`（句子和用词）、`paper-pipeline`（整篇骨架） |
| 画图 | 画法层面的规律。具体哪张图好记在 [FIGURES.md](FIGURES.md) | `figure-skills` |
| 表格 | 表格的排法、强调方式、数字组织 | `table-skills` |
| 审稿 | 读的时候发现的硬伤类型，可以变成投稿前检查项 | `ccf-a-skill` |

## 账本

状态三种：`待回流`、PR 链接（已提 PR）、`不回流`（写明原因）。

| 日期 | 论文 | 类别 | 做法（一句话）| 证据（节 / 图 / 表 / 页）| 目标技能 | 状态 |
|---|---|---|---|---|---|---|
| 2026-12-02 | Letting Models Manage Their Own Context (2611.34147) | 写法 | 评测长程 Agent 上下文策略时，用固定预算扫频（8K→512K）模拟任务压力，再按「调用率→单次压缩倍数与重开率→高压第一反应→有无时机提示的首次压缩时机」四层拆解行为差异，把总分分化归因清楚 | Sec 3–6, Fig 3–8 (p.3–8) | `research-paper-writing` | 待回流 |
| 2026-12-02 | Letting Models Manage Their Own Context (2611.34147) | 画图 | 论证「加速/省算力且不掉点」时，用左右并排双面板（左反向水平柱图给算力降幅、右 0 线点图给 reward delta，均带误差棒并用同色深浅区分策略）替代分图或堆表格 | Sec 7, Fig 13 (p.12) | `figure-skills` | 待回流 |
| 2026-12-02 | Letting Models Manage Their Own Context (2611.34147) | 读法 | 遇到「精度无显著变化」这类结论，把图里每个 delta 和它的 ± 逐条对一遍，并按实验臂分开看；同时查清对照组和实验组除了主变量还差了哪些附带条件 | Sec 3, Sec 7, Fig 13 (p.3, p.12) | `paper-reading` | 待回流 |
