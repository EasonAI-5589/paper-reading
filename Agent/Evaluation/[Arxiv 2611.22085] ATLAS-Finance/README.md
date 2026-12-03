# ATLAS-Finance: Benchmarking AI Agents in Realistic Banking Environments

- **论文**: ATLAS-Finance: Benchmarking AI Agents in Realistic Banking Environments
- **作者**: Elaine Lau, Antoine Pangas, Alexandre Finot, Collin Schweiker, Amir Bouzidi, Hui Wen Goh, Andrew Peter Martin, Jonas Mueller（Handshake AI）
- **发表**: arXiv 预印本（2026-11-17）
- **arXiv / DOI**: [arXiv:2611.22085](https://arxiv.org/abs/2611.22085)
- **代码 / 数据**: [Handshake-AI-Research/ATLAS-Finance](https://github.com/Handshake-AI-Research/ATLAS-Finance) · [HF Dataset](https://huggingface.co/datasets/handshake-ai-research/ATLAS-Finance)
- **Zotero**: 待补录（Zotero 启动后 `zot.py add-arxiv 2611.22085`）

针对「任务指令欠指定、关键事实分散且动态冲突」的投行实务场景，作者团队与资深投资银行家（最高至 VP 职级）合作，构建了跨 **13 个模拟企业工作区**（均含 ~1,360 封 Outlook 邮件、27 个 Slack 会话、176 份 Drive 文件、14.5 个日历与 OneNote 笔记，并带执行中途邮件/消息更新）的 **100 道端到端投行财务建模长程任务**（人类需 15–30 小时），在 Docker + 5 套 MCP 服务环境（沿用 Harbor 接口）内评测交付的 Excel 模型与邮件发件合规性。全基准共设 **14,280 条专家二元 Rubric**（单题 42–300 条、中位 **124.5 条**；含 section gate 门槛与 3.7% 扣分项，全通过所有权重 >5 的关键项且零罚分才算 Pass），使用 `Gandalf` 裁判（`Gemini 3.8 Flash`，与专家复核一致性 `93.6%`，$\kappa=0.872$）。在 OpenCode 框架（`high` 推理档、每题 3 次）下测 11 个模型：**最强模型 Pass@1 均低于 11%**——Claude Opus 5 仅 **10.7%**（平均 Rubric `71.7 ± 0.6%` / Pass@3 `15.0%`）、Claude Fable 5.1 **10.3%**（`71.5%`）、GPT-6 Astra **9.7%**（`70.0%`），其余 8 个模型 ≤4.7%（DeepSeek V4 Pro 仅 `1.7%`）。受控消融与归因进一步揭示：① 把散落信息打包到初始提示里（Upfront vs Workplace）可让得分暴涨 **+7.5 至 +11.8 pp**；② 失败根因由 **金融逻辑错误（53.8%）** 与 **范围/完整性缺失（26.0%）** 主导，其次为电子表格工程（`10.1%`）与交付规范（`8.6%`）；③ 典型案例表明 Agent 会**把错误金融假设同时写进 Python 校验模型与 Excel 工作簿，从而 100% 通过自建控制表校验却触发 Rubric 关键门槛零分**。

**与主题的关系**: 当前金融专业工作流评测中“跨应用动态信息协调 + 真实电子表格交付物 + 极高专家 Rubric 分辨率”的代表性前端基准。

## 对我们的用处

- 为「专业长程任务为何仅靠最终产出或自检仍出现大量静默逻辑错误」提供了极硬的实证案例（如 Python 影子模型与 Excel 共同固化错误假设，通过 13/13 自检却实为逻辑错误）。
- 其「Upfront 打包信息 vs Workplace 分布式取证」对照与 6 类金融失败根因定义（Table 7），可作为长程专业任务失败归因体系与环境复杂度拆解的直接参考。

## BibTeX

```bibtex
@article{lau2026atlasfinance,
  title={ATLAS-Finance: Benchmarking AI Agents in Realistic Banking Environments},
  author={Lau, Elaine and Pangas, Antoine and Finot, Alexandre and Schweiker, Collin and Bouzidi, Amir and Goh, Hui Wen and Martin, Andrew Peter and Mueller, Jonas},
  journal={arXiv preprint arXiv:2611.22085},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
