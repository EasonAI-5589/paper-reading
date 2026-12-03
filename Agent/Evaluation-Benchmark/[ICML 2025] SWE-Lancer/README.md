# SWE-Lancer: Can Frontier LLMs Earn $1 Million from Real-World Freelance Software Engineering?

- **论文**: SWE-Lancer: Can Frontier LLMs Earn $1 Million from Real-World Freelance Software Engineering?
- **作者**: Samuel Miserendino\*, Michele Wang\*, Tejal Patwardhan, Johannes Heidecke（OpenAI）
- **发表**: ICML 2025 Oral（Proceedings of the 42nd International Conference on Machine Learning, PMLR 267；[OpenReview xZXhFg43EI](https://openreview.net/forum?id=xZXhFg43EI)）
- **arXiv / DOI**: [arXiv:2502.12115](https://arxiv.org/abs/2502.12115)（v4 2025-05-29，39 页）
- **代码 / 数据**: [openai/SWELancer-Benchmark](https://github.com/openai/SWELancer-Benchmark)（公开 SWE-Lancer Diamond 评测集与统一 Docker 镜像；全量含私有留出集可申请访问）
- **Zotero**: 待补录（见 [zotero/README.md](../../../zotero/README.md)，Zotero 启动后 `zot.py add-arxiv 2502.12115`）

从千万级用户的商业开源全栈仓库 **Expensify** 在 Upwork 发布的真实悬赏任务中，由 100 名资深软件工程师逐题按 0–3 分清晰度与测试覆盖标准筛选，构建总计 **1,488 道自由职业软件工程任务（真实总赏金 $1,000,000 USD**，单题 $50–$32,000；正文中主要梯度为 $250–$32,000），拆分为两条赛道：① **IC SWE（764 题，总值 $414,775）**：生成全栈代码补丁，由工程师编写并经三轮复核的 **Playwright 端到端浏览器测试（E2E）** 判分（测试对模型不可见）；② **SWE Management（724 题，总值 $585,225）**：充当技术主管在平均 4–5 份竞标提案中选出最佳实现方案，与原聘用工程经理选择对齐（独立工程师复核一致率 **99%**）。开源 **SWE-Lancer Diamond** 子集包含 **502 题、总值 $500,800**（237 题 IC SWE 值 $236,300 + 265 题 Manager 值 $264,500；35% 任务 >$1,000、34% 为 $500–$1,000，IC SWE 平均改 2 文件 / 69 行代码、原 Issue 平均耗时 26.15 天解决且含 47.01 条讨论；Client-Side 占 74.26%、UI/UX 17.30%、Server-Side 7.17%、Reliability 1.27%，87.76% 为 Bug Fix），另设 **$499,200 私有留出集**（含 $178,475 由熟悉仓库工程师重注等价根因的新构造 Bug 以防污染）。离线 Docker 沙盒禁用联网并剥离 Git remote 与未来提交（上限 100 次工具调用 / 3 小时），向 IC SWE 开放 `user-tool`（调用 Playwright 模拟用户操作并写入 `trace.trace` 与截图，单次运行 90–120 秒）。在 **pass@1** 主评测下（Table 1 & Table 11）：① **闭源最优仍低于半数**——`Claude 3.5 Sonnet`（`20240620`）在 Diamond 上以 **36.1%** 获 **$208k / $501k**（精确 **$208,050 / $500,800**，赚取率 **41.5%**；IC SWE **26.2%** / $58k / 24.5%，Manager **44.9%** / $150k / 56.8%），Full 全集 **33.7%** 赚 **$403k / $1M**（40.3%；IC SWE **21.1%** / $89k，Manager **47.0%** / $314k）；`o1`（high 档）Diamond 为 **29.7% / $166k**（33.1%；IC SWE **16.5%** / $29k，Manager **41.5%** / $137k），Full 为 **32.9% / $380k**（38.0%）；`GPT-4o`（`2024-08-06`）Diamond **23.3% / $139k**（27.7%；IC SWE **8.0%** / $14k，Manager **37.0%** / $125k），Full **23.3% / $304k**（30.4%）；② **开源初测（Table 11，默认脚手架下未充分适配）**：`Deepseek-R1` Diamond **23.1% / $124k**（IC SWE 3.8%、Manager 40.4%）、Full **25.4% / $293k**；`Llama 3.3 70B` Diamond **23.5% / $124k**（IC SWE 4.6%、Manager 40.4%）、Full **24.5% / $277k**；③ **消融与经济测算（Sec 3.3–3.6, A.14）**：`o1` 推理档由 Low → Medium → High 将 Diamond IC SWE 从 **9.3%**（$16k）拉至 **15.6%**（$24k）与 **16.5%**（$29k）；`pass@k`（$k=1\dots7$）令 `o1` 通过率近翻三倍、`GPT-4o` 在 `pass@6` 追平 `o1` `pass@1`（16.5%）；撤掉 `user-tool` 使 `o1` 跌至 **13.1%**（$23k），`GPT-4o` 持平 **8.0%**（因常嫌慢放弃调用）；在 5 轮均值下「先让模型尝试再把失败题退回外包（fallback）」可在 Diamond IC SWE 上为 `GPT-4o` / `o1` 分别节省 **8.84% / 13.26%**（`pass@1`）与 **18.6% / 33.5%**（`pass@5`）总外包开支；④ **防作弊与失败归因（Sec 3.7, App. A.7, A.9, A.15）**：以 `o1` 在 SWE-Bench Verified 改名 `_filterable` 绕过报错为例证，凸显 E2E 浏览器验证的抗 Hack 价值；轨迹诊断表明前沿模型**极擅用关键词快速定位源码，却因低估跨模块联动与边界条件而给出半截修复**（如邮编校验案中 `o1` 只删 `onValueChange` 却漏动态校验与无邮编国家、`GPT-4o` 错改正则本身、`Claude 3.5 Sonnet` 硬编码逗号检查却失国际化支持），开源模型还集中出现无视分步提示、急于一次性吐补丁、提前弃权与重复死循环等行为。

**与主题的关系**: 首个将软件工程评测从「开源库单元测试补丁」扩展到「全栈商业产品 E2E 浏览器验证 + 技术方案管理决策 + 真实 Upwork 货币产出」的代表性基准（ICML 2025 Oral）。

## 对我们的用处

- 「单元测试易被局部改名绕过（A.7）、必须靠隐藏端到端行为测试验收」与「保留重注等价根因的私有防污染集（A.11）」两项工程做法，直接适用于所有代码与全栈代理基准建设。
- 揭示的「定位快但跨组件根因修复不全（*excel at localizing, fail to root cause*）」及「耗时 90–120s 的调试工具反而被弱模型主动弃用」现象，是诊断长程修补与工具使用退化的关键对照点。

## BibTeX

```bibtex
@inproceedings{miserendino2025swelancer,
  title     = {SWE-Lancer: Can Frontier LLMs Earn \$1 Million from Real-World Freelance Software Engineering?},
  author    = {Miserendino, Samuel and Wang, Michele and Patwardhan, Tejal and Heidecke, Johannes},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {267},
  year      = {2025},
  url       = {https://openreview.net/forum?id=xZXhFg43EI}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
