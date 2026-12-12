# ASSAY: Testing Harness Edits Where the Agent Fails

- **论文**: ASSAY: Testing Harness Edits Where the Agent Fails
- **作者**: Yang Meng\*, Jiachun Li\*, Qizheng Zhang, Zhenya Liu, Zhuokai Zhao†, Yuxin Chen†
- **机构**: University of Chicago / MIT / Stanford
- **发表**: arXiv 预印本（2026-12-10，cs.LG）
- **arXiv / 链接**: [arXiv:2612.17171](https://arxiv.org/abs/2612.17171)
- **代码**: 正文未附公开代码仓链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2612.17171`，见 [zotero/README.md](../../../zotero/README.md)）

UChicago、MIT 与 Stanford 团队于 `2026-12` 提出假说驱动的冻结权重 Harness 进化框架 **ASSAY**，直指当前基于整条轨迹终态（trajectory outcomes）演化的两大统计与归因病灶：① **不定位分叉点**：在 `ScienceWorld`/`AppWorld` 上 `44%–47%` 的失败轨迹出自同 Harness 另一次运行可通过的任务，且败局早在中间状态就已分化（图 1 例：step 3 与成功路径分道、step 15 才标失败）；② **重跑噪声与路径错配**：原样重跑不变 $H_0$ 就可让 `24%–29%` 失败变通过、`18%–21%` 通过变失败，而且整题重跑即使通过，也可能走了根本未触发候选改动的另一条路径却把功劳算在改动身上。

为此，ASSAY 将每条候选改动重述为执行状态上的显式因果假说 $\delta=(c,a)$（仅读取已执行前缀的触发条件 $c$ + 注入提示/拦截或改写动作 $a$），检验 $\bar{\Delta}_\delta = \mathbb{E}_{s\sim F_\delta}[\Delta_\delta(s)] > 0$，分三阶段运行（提议器全程采用冻结执行器自身模型，不借更强外部教师）：
1. **Locate（前缀树定位分叉状态）**：每题多轮采样合并为前缀树（节点按动作 + 前 200 字符观测归并），给每节点建成功/失败 Beta 后验并用梯度提升式优先级 $\mathrm{priority}(v)=\frac{g_v^2}{h_v+\lambda}+\kappa\sigma_v$（$g_v=\mu_v-1,\ \lambda=0.25,\ \kappa=0.5$）排序；为每条高优先级失败轨迹匹配同题共享最长前缀的成功轨迹（无成功则优先级减半），将成对分叉案例喂给提议器生成必须只在失败轨迹上激活、不在对应成功轨迹激活的改动。
2. **Test（离线筛查 + 激活状态配对 ON/OFF 反事实续写）**：先在已记录轨迹上零成本离线重放触发器，直接滤除 `85%–88%` 提案，保留约 8 个高区分度候选；随后对入围候选从首个激活状态 $s$ 重放日志前缀，并发出两条配对续写（加 $\delta$ vs 不加 $\delta$），使前缀完全一致、剥离未触发路径的噪声——每对节省 **`35%–52%` 执行 token**、效应估计方差压至全轨迹对比的 **`0.07–0.54`**，经本地 Beta 后验 $P_{\text{loc}}\ge 0.9$ 且 $\bar{a}>0$ 晋级。
3. **Admit（留出状态的序贯配对检验）**：在提议器从未见过的留出任务上离线寻找激活状态，每州做一次 ON/OFF 配对，每 5 个状态检查一次 McNemar/Dirichlet 后验（$P_{\text{adm}}\ge 0.9$、早停阈值预测翻盘概率 `<1%`），最多延至 120 状态；通过则合入 $H_{t+1}=H_t\cup\{\delta\}$。

在 4 个交互式基准（`WebShop`、`ScienceWorld`、`AppWorld`、`GAIA2`，测试集 `400 / 224 / 168 / 160` 题）× 2 个冻结模型（`Qwen3.8-27B`、`DeepSeek V4.1-Flash`）× 同等 rollout 预算（`2,000` / GAIA2 `1,400`）下，对比 $H_0$、手写参考 Agent、`GEPA`、`SkillOpt`、`Meta-Harness` 与 `Best-of-N`：**ASSAY 在全部 `8/8` 设置下取得第一**，平均领先每栏最强进化基线 **`+5.6` 分**（`+3.1` 至 `+10.4`），并在 `7/8` 设置中花费更少 rollout（如 WebShop 27B 从 `15.5%→60.0%` vs Meta-Harness `51.5%`；AppWorld 27B `14.0%→78.6%` vs SkillOpt `68.2%`；GAIA2 V4.1-Flash `52.8%→62.3%` vs GEPA `57.5%`）。消融实验证实：单次运行去树直接掉回 $H_0$（`15.3%`）；改为全轨迹配对不重放掉至 `50.1%`（`-16.5%`）；改为前后整分对比掉至 `53.4%`（42 个本地通过的候选中仅放行 `12/31` 正向改动，而 ASSAY 放行 `27/31`）。作者在 Section 5 坦承两条核心局限：**① ASSAY 只检验候选而不让提案变强——当没有提案能写到人类专家会写的内容时，再可靠的检验也只能拒绝；② 不太适用于无法从已执行日志前缀无损恢复状态的复杂环境。**

**与主题的关系**: 与 [GEPA](../%5BICLR%202026%20Oral%5D%20GEPA%20%28Berkeley-Stanford-MIT%29%20%E2%AD%90/)、[Meta-Harness](../%5BArxiv%202603.28052%5D%20Meta-Harness%20%28Stanford%29%20%E2%AD%90/)、[RRSI](../%5BArxiv%202609.24972%5D%20RRSI%20%28Google%20Cloud-Stanford%29%20%E2%9C%85%E2%AD%90/)、[GUARD](../%5BArxiv%202611.23476%5D%20GUARD%20%28Google%20Cloud%29%20%E2%AD%90/)、[Self-Regression-Test](../%5BArxiv%202611.36802%5D%20Self-Regression-Test%20%28%E4%B8%9C%E5%8D%97-%E5%A4%8D%E6%97%A6%29/)、[SkillOpt](../../Skills/%5BNeurIPS%202026%20Spotlight%5D%20SkillOpt%20%28Microsoft-%E4%B8%8A%E4%BA%A4%29%20%E2%9C%85/) 及评测协议 [ReplayRCA](../../Evaluation-Benchmark/%5BArxiv%202610.41025%5D%20ReplayRCA/)、[Trace-Evolution-Bench](../../Evaluation-Benchmark/%5BArxiv%202610.15055%5D%20Trace-Evolution-Bench/) 同线，把反事实回放正式嵌进冻结权重 Harness 演化准入闭环。

## 对我们的用处

- **局部触发状态上的反事实检验范式**：若要在低成本环境演化触发器+微补丁，其「前缀树定位分叉状态 → 离线筛触发率 → 激活点配对 ON/OFF 续写 → 留出序贯 McNemar 准入」是当前统计效度最高的设计之一。
- **明确适用边界**：其两大公开局限恰好划清其与容器化专业长程分析场景的界线——真实 Docker 工作区+外部数据库/文件状态很难逐 step 无损回放前缀，且当缺失的是高门槛领域口径或方法知识时，单靠同模型自省很难提出有效提案。

## BibTeX

```bibtex
@article{meng2026assay,
  title={ASSAY: Testing Harness Edits Where the Agent Fails},
  author={Meng, Yang and Li, Jiachun and Zhang, Qizheng and Liu, Zhenya and Zhao, Zhuokai and Chen, Yuxin},
  journal={arXiv preprint arXiv:2612.17171},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
