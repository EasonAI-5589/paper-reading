# PyRUA-Lean: Fewer Tokens, Better Action: GPT-6 Astra Robot Agents with 14% Higher Success Rate but 65% Fewer Tokens

- **论文**: Fewer Tokens, Better Action: GPT-6 Astra Robot Agents with 14% Higher Success Rate but 65% Fewer Tokens
- **作者**: Ruiyang Si、Jianxin Bi、Shunyu Yang、Rui Ni 等
- **机构**: PKU DAGroup（周大权组）/ NUS / NVIDIA
- **发表**: arXiv 预印本（2026-10-13）
- **arXiv / DOI**: [arXiv:2610.01939](https://arxiv.org/abs/2610.01939)
- **代码 / 项目页**: [https://github.com/DAGroup-PKU/PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.01939`，见 [zotero/README.md](../../../zotero/README.md)）

北大 DAGroup PyRUA 系列的起点。提出交互式代码执行框架：Agent 把机器人原语（包括 VLA 策略）组合进 **Python cell**，在本地检查和重试，只回传自己请求的图像与状态，从而省掉反复的 LLM 调用和冗余观测。在 LIBERO-PRO、RoboTwin 2.0、RoboCasa365 共 700 个仿真任务实例上，同一 GPT-6 Astra 规划器与原语下成功率从工具调用的 `63.1%` 升到 `71.7%`，LLM 调用少 49%，输入 Token 少 65%。RoboDojo 上不用任何 VLA 和特权信息达 `51.6%` SR（Score 58.2），比当时公开榜首高 19.4 点；官方榜现列 `53.9%`（第 10）。还用 GRPO 在 45 个 LIBERO-PRO 实例上训练开源 4B 模型 `PyRUA-Lean Coder v0.1`，未见任务从 `18.8%` 升到 `44.1%`，超过 Qwen3.5-27B 底座。

**与主题的关系**: PyRUA 系列总入口：真机 RSI 见 [PyRUA-REAL](../%5BArxiv%202611.06768%5D%20PyRUA-REAL%20%28%E5%8C%97%E5%A4%A7%29/)，灵巧手见 [PyRUA-Dex](../%5BArxiv%202611.33144%5D%20PyRUA-Dex%20%28%E5%8C%97%E5%A4%A7%29/)，造数见 [PyRUA-DataFarm](../%5BArxiv%202611.05320%5D%20PyRUA-DataFarm%20%28%E5%8C%97%E5%A4%A7%29/)，评测审计见 [RSIJudge-Criteria-Exposure](../%5BArxiv%202611.08318%5D%20RSIJudge-Criteria-Exposure%20%28%E5%8C%97%E5%A4%A7%29/)。

## 对我们的用处

- **代码 cell 本地检查重试、只回传所需观测**：直接对应 Agent Harness 里「少 Token 多做事」的上下文工程；其 RoboTwin 2.0 子集结果可与我们的闭环评测横向比较。

## BibTeX

```bibtex
@article{si2026pyrualean,
  title={Fewer Tokens, Better Action: GPT-6 Astra Robot Agents with 14\% Higher Success Rate but 65\% Fewer Tokens},
  author={Si, Ruiyang and Bi, Jianxin and Yang, Shunyu and others},
  journal={arXiv preprint arXiv:2610.01939},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
