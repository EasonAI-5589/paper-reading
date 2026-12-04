# Aegis: Automated Error Generation and Attribution for Multi-Agent Systems

- **论文**: Aegis: Automated Error Generation and Attribution for Multi-Agent Systems
- **作者**: Fanqi Kong\*, Ruijie Zhang\*, Huaxiao Yin, Guibin Zhang, Xiaofei Zhang, Ziang Chen, Zhaowei Zhang, Xiaoyuan Zhang, Song-Chun Zhu, Xue Feng†（PKU, BIGAI, IIE CAS, UCAS, THU, NUS）
- **发表**: ICLR 2026 Poster（[OpenReview zqcYoxXiN3](https://openreview.net/forum?id=zqcYoxXiN3)）
- **arXiv / DOI**: [arXiv:2509.14295](https://arxiv.org/abs/2509.14295)（v1 2025-09-17，v6 2026-04-27）
- **项目 / 开源**: [项目主页](https://kfq20.github.io/Aegis-Website/)（论文声明代码、数据与模型开源）
- **Zotero**: 待补录（见 [zotero/README.md](../../../zotero/README.md)，Zotero 启动后 `zot.py add-arxiv 2509.14295`）

针对多智能体系统（MAS）失败归因数据极度稀缺的瓶颈（[Who&When](../%5BICML%202025%20Spotlight%5D%20Who-and-When%20%28UW-NTU%29/) 仅 184 条错误标注、`MAST` 仅 ~150+ 条轨迹、`TRAIL` 148 条轨迹/841 个错误），本文提出「**正确轨迹收集 → 上下文感知故障注入 → 失败结果校验**」三阶段自动化合成与学习框架 **Aegis**。基于 `MASLab` 与非侵入式 monkey-patching 封装，作者在 `GPT-4o-mini`（`temperature=0`）确定性成功轨迹上采集 **6 套 MAS 框架**（`LLM Debate` 2,404、`MacNet` 2,359、`AgentVerse` 1,995、`DyLAN` 1,845、`SmolAgents` 481、`Magentic-One` 449）与 **6 个基准**（`MATH` 2,048、`SciBench` 1,871、`GSM8K` 1,741、`HumanEval` 1,497、`MMLU-Pro` 1,446、`GAIA` 954），由自适应操纵器（`temp=0.7`）通过 **Prompt Injection** 与 **Response Corruption** 注入 `MAST` 的 **14 类错误模式**（`FM-1.1`~`FM-3.3`），仅保留翻转失败的样本，产出 **9,533 条轨迹 / 24,843 个错误实例**（平均 2.6 个/条；注入诱发失败率 `LLM-Debate` 76.5% 最高、`DyLAN` 34.1% 最低）。100 条盲评人类专家一致性达 $\kappa=0.85$（人类间）与 $\kappa=0.81$（程序标签 vs 人类），语义分布与 `MAST`/`Who&When` 高度混融（Silhouette 分数 **0.11**，质心距 Aegis↔MAST `0.521` / Aegis↔Who&When `0.398` vs MAST↔Who&When `0.490`）。在域内 **Aegis-Bench**（每基准抽 100 条；其余 80/20 训练验证）与 OOD **Who&When**（经 `Gemini-2.5-Flash` 映射至 14 类 `MAST` 模式）上的三范式评测（Pair / Agent / Error 级 Micro-F1 与 Macro-F1）表明：① **SFT** 最强：`Qwen2.5-14B-Instruct + SFT`（**Aegis-SFT**，2 epoch 防 OOD 过拟合）总均分 **26.51**（基座 `13.99`），全面超越 `o3`（**20.24**）、`Gemini-2.5-Flash`（**19.55**）、`Gemini-2.5-Pro`（**18.35**）、`Claude-Sonnet-4`（**18.16**）与 `GPT-4.1`（**15.27**），域内 Agent $\mu\text{F1}/\text{MF1}$ 达 **76.53% / 47.97%**（OOD `51.14% / 36.94%`）；② **GRPO 强化学习**（分层不可重复部分奖励 + 重复/超长/误报惩罚）泛化与结构推理更稳：`Qwen2.5-14B + GRPO`（**Aegis-GRPO**）总均 **18.41**，在 OOD Who&When Agent 级反超至 **54.43% / 40.88%**，`Qwen3-8B-Thinking + GRPO`（`13.06 → 17.58`）在 OOD Pair $\mu\text{F1}$ 取得 **8.10%**，且 GRPO 教会开源模型在不破坏 JSON 格式的前提下利用 CoT（裸 CoT 反致开源基座掉分）；③ **解耦对比学习 DCL**（`all-MiniLM-L6-V2` ~23–35M 参数 + MIL Top-3 证据轮次注意力 + 原型库 + 层次一致性正则）达 **12.61** 均分（Random `4.08`，去一致性正则掉至 `9.52`）；④ Aegis-Bench 与 Who&When 在 Error MF1（$r=0.744, p<0.001$）及 Agent $\mu\text{F1}$（$r=0.714, p<0.001$）上呈强正相关。

**与主题的关系**: 面向多智能体「哪个 Agent + 何种错因模式（`MAST` 14 类）」的规模化合成与训练基准，在数据规模、注入诱发结构韧性对比及 SFT/GRPO/对比学习三范式对照上与 [AgenTracer](../%5BICLR%202026%5D%20AgenTracer%20%28NUS-%E6%B8%AF%E4%B8%AD%E6%96%87-NTU%29/)、[Who&When Pro](../%5BNeurIPS%202026%5D%20Who-and-When-Pro/) 形成互补。

## 对我们的用处

- 验证了「对成功轨迹按明确错因分类法做受控注入」能以可审计的成本打破人工标注瓶颈，且域内 Error MF1 / Agent $\mu\text{F1}$ 与真实 OOD 基准高度正相关（$r>0.71$）。
- **方法取舍与边界参考**：① SFT（2 epoch）域内拉升最大但易对合成风格与少数系统（Magentic-One/SmolAgents）过拟合，GRPO 与多粒度奖励在 OOD 和长尾结构上更稳健；② 本文仅归因到 `(Agent, Error Mode)` 集合而未定位精确步骤 $t^*$，且未在注入前做严格前置状态缓存回滚（参见 [Who&When Pro](../%5BNeurIPS%202026%5D%20Who-and-When-Pro/) 的前缀漂移讨论）。

## BibTeX

```bibtex
@inproceedings{kong2026aegis,
  title={Aegis: Automated Error Generation and Attribution for Multi-Agent Systems},
  author={Kong, Fanqi and Zhang, Ruijie and Yin, Huaxiao and Zhang, Guibin and Zhang, Xiaofei and Chen, Ziang and Zhang, Zhaowei and Zhang, Xiaoyuan and Zhu, Song-Chun and Feng, Xue},
  booktitle={The Fourteenth International Conference on Learning Representations (ICLR)},
  year={2026},
  url={https://openreview.net/forum?id=zqcYoxXiN3}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
