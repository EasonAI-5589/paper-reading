# Finance Last Exam: Can Frontier Agents Survive Senior Review on Practitioner-Built Financial Work?

- **论文**: Finance Last Exam: Can Frontier Agents Survive Senior Review on Practitioner-Built Financial Work?
- **作者**: Han Wu\*, Lu Zhang\*, Jihao Gu\*, Xiaoxu He\*, Yichen Wang\*, Hanbo Song\*, Zheyou Ai, Wayne Cao, Lingxiao Han, Yihua Huo, Li Jiang, Jiawei Li, Keman Li, Elliot Liu, Gloria Liu, Shucen Liu, Zixun Liu, Mingwei Lyu, Zheng Tan, Siyu Wang, Beacon Wu, Billy Yang, Ivan Yang, Jingyi Yu, Jing Zhang, Yinuo Zhang, Guanghui Zheng, Zoey Zhou, Pengyu Zhao, Yeyi Yun（MiniMax 核心团队 + 外部资深金融从业者，共 30 位署名作者；约 40 位买方/投行/咨询/精算专家参与共建）
- **发表**: arXiv 预印本 / MiniMax Technical Report（`arXiv:2612.10511v1`，2026-12-07，38 页，v1.0）
- **arXiv / 链接**: [arXiv:2612.10511](https://arxiv.org/abs/2612.10511) · [项目主页 (EN)](https://financelastexam.ai/) · [中文主页](https://financelastexam.ai/zh/) · [GitHub (MiniMax-AI/Finance-Last-Exam)](https://github.com/MiniMax-AI/Finance-Last-Exam)（公开完整 38 页技术报告与方法论框架；完整可执行题包、原始数据室与细则保持私测闭源以防污染）

针对现有金融基准多测单点问答、干净表格或无硬性一票否决门槛的缺陷，MiniMax 联合全球约 40 位买方巨擘、投行、战略咨询与保险精算从业者构建 **Finance Last Exam (FLE) v1.0**，检验前沿 Agent 在真实机构工作流下能否产出达到董事总经理（MD）或投委会（IC）终审签字标准的交付件：

1. **任务覆盖与污染数据室**：共 **28 个长程机构金融任务**，覆盖 **5 大板块**（PE & Fundamental Research 7、IBD 3、Asset Management & Risk 6、Strategy Consulting & CDD 6、Insurance & Actuarial 6）与 **7 个全球及大中华市场**；离线污染工作区含 **1–587 个文件**（刻意保留废弃旧稿、与法定披露冲突的终端导出、含公式错误的前代工作簿及时间截断边界），单次运行容器预算 6–12 小时。
2. **双提示词 + 双轴细则 + MD 级硬红线门禁**：每题配 **Brief**（3 句话口头派活）与 **Detailed**（详尽步骤手册），共用 **1,346 条二元原子细则**（正项权重 $w_i \in \{1,3,5\}$，按 5 个机构能力维度 × Mechanical `61.3%` / Judgment `38.7%` 正交标定），内嵌 **89 条 `per_judge` 硬红线门禁**（任一门禁不通过该裁判直接判 0 分）。
3. **跨家族只读沙盒 3 裁判体系**：由 Anthropic（Claude Opus 5.5）、OpenAI（GPT-6.1 Sol；保险板块为 GPT-6.2 Astra）与 Google（Gemini-4 Carbon）三裁判在只读容器内调用 Python/`openpyxl`/`sqlite3` 与 headless LibreOffice 动态公式扰动独立打分（零 MiniMax 模型参评）。实证表明单家族裁判存在 `+1.00 ~ +2.02 pp` 同家族自偏好，三家族均分将净偏移压至 `≤ 0.41 pp`（备选配置 `±0.49 pp`）；3 套专家参考包（14 条门禁）盲评得分 `100.0 / 99.7 / 96.95`，0 误杀。
4. **主实验结果（8 前沿模型 × 2 提示词 × 3 次 = 1,344 条轨迹）**：GPT-6.2 跑在 Codex CLI v0.167，其余 6 模型跑在 Claude Code v2.1。在真实 Brief 派活下，8 模型无门禁均分 $S^-$ 为 `49.8`，一旦启用 89 条硬门禁 $S$ 暴跌 `19.8–24.8` 分至 **`27.6`（`0/8` 达到 40 分）**——Claude Opus 5.5 居首（`38.3` Brief / `62.1` Detailed / `50.2` All），其次 GPT-6.2 Astra（`36.7 / 54.2 / 45.5`）、Gemini-4 Neon（`34.9 / 53.7 / 44.3`）、GPT-6.2 Sol（`34.3 / 56.2 / 45.3`）、Gemini-4 Carbon（`30.5 / 43.4 / 37.0`）；开源/大中华梯队由 MiniMax M4 领跑（`18.4 / 39.3 / 28.9`），高于 Kimi K3.1 Pro（`15.8 / 31.9 / 23.8`）与 DeepSeek-V4.1 Flash（`12.1 / 24.3 / 18.2`）。给足 Detailed 手册可普涨 `+12.2 ~ +23.8` 分，但 **Mechanical vs. Judgment 剪刀差 $\Gamma_{\text{M-J}}$** 从 Brief 的 **`+10.5 pp`（`59.3%` vs `48.8%`）** 在 Detailed 下仍留 **`+9.5 pp`（`72.5%` vs `63.0%`）**，且 Table 5 中 5/10 代表门禁在 Detailed 下因范围暴露（scope-exposure）反而降分。
5. **失败归因与计算效率前沿**：失败聚为 5 类机制——F1 动态表格与公式工程、F2 三表配平与估值桥、F3 时间/监管/盲测红线、F4 多信源权威倒挂、F5 多轮冲击传播悬崖；效率层面揪出「过度迭代陷阱」（DeepSeek-V4.1 `212.1` 轮 / MiniMax M4 `190.4` 轮高缓存打转但每 100k 输出 token 仅得 `6.6 / 10.4` 分），且 Brief 与 Detailed 花费算力时长相近（`87%–96%`），排除因提前偷懒停摆导致的低分。

**与主题的关系**: 与 [BigFinanceBench](../%5BArxiv%202606.03829%5D%20BigFinanceBench%20%28OpenAI%29%20%E2%AD%90/)、[FrontierFinance](../%5BArxiv%202608.11683%20TR%5D%20FrontierFinance/)、[ATLAS-Finance](../%5BArxiv%202611.22085%5D%20ATLAS-Finance%20%E2%9C%85/)、[FinEvo-Bench](../%5BArxiv%202608.06144%5D%20FinEvo-Bench%20%28%E5%8C%97%E8%88%AA-%E9%98%BF%E9%87%8CQwen%29%20%E2%9C%85%E2%AD%90/) 同属高难金融长程 Agent 专家细则评测基准，突出「污染数据室 + 双提示词剥离 + MD 级硬门禁悬崖 + 跨家族沙盒裁判元评测」。

## 对我们的用处

- **经济/金融/社科长程 Agent 评测分析可借鉴范式**：可直接参考「无门禁分 $S^-$ vs 硬门禁分 $S$ + 门禁通过率 GPR」双轨展示、「Mechanical vs. Judgment」正交二分与剪刀差 $\Gamma_{\text{M-J}}$、Task-Clustered Bootstrap 95% 置信区间，以及「专家参考包盲评零误杀 + 跨家族去均值残差自偏好检验」的裁判元评测设计。
- **差异边界与研究空白**：该工作未解耦 Model vs. Harness（GPT-6.2 用 Codex CLI、其余模型用 Claude Code，作者亦说明计算效率为模型与脚手架混合效应）、仅评最终交付物而未定位轨迹内首个领域决策分叉点，且仅提出后训练路线图（Fig. 7b）而未做跨题 Harness 进化闭环验证；此外核心题库闭源且未覆盖经济学/计量/社科。

## BibTeX

```bibtex
@misc{wu2026fle,
  title         = {Finance Last Exam: Can Frontier Agents Survive Senior Review on Practitioner-Built Financial Work?},
  author        = {Han Wu and Lu Zhang and Jihao Gu and Xiaoxu He and Yichen Wang and Hanbo Song and Zheyou Ai and Wayne Cao and Lingxiao Han and Yihua Huo and Li Jiang and Jiawei Li and Keman Li and Elliot Liu and Gloria Liu and Shucen Liu and Zixun Liu and Mingwei Lyu and Zheng Tan and Siyu Wang and Beacon Wu and Billy Yang and Ivan Yang and Jingyi Yu and Jing Zhang and Yinuo Zhang and Guanghui Zheng and Zoey Zhou and Pengyu Zhao and Yeyi Yun},
  year          = {2026},
  eprint        = {2612.10511},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.10511},
  note          = {v1.0 technical report; project page: https://financelastexam.ai/}
}
```

> 当前仅完成基础收录。
