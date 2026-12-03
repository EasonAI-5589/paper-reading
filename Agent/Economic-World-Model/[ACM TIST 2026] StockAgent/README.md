# StockAgent: LLM-based Stock Trading in Simulated Real-world Environments

- **论文**: When AI Meets Finance (StockAgent): Large Language Model-based Stock Trading in Simulated Real-world Environments
- **作者**: Chong Zhang, Xinyi Liu, Zhongmou Zhang, Mingyu Jin, Lingyao Li, Zhenting Wang, Wenyue Hua, Dong Shu, Suiyuan Zhu, Xiaobo Jin, Sujian Li, Mengnan Du, Yongfeng Zhang
- **机构**: Rutgers University、北京大学、NJIT 等
- **发表**: ACM TIST 2026（arXiv 2024-07-15）
- **arXiv / DOI**: [arXiv:2407.18957](https://arxiv.org/abs/2407.18957) | [DOI:10.1145/3844605](https://doi.org/10.1145/3844605)
- **代码**: [MingyuJ666/Stockagent](https://github.com/MingyuJ666/Stockagent)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2407.18957`）

设计由多个异质性 LLM 投资者构成的多智能体股票交易仿真环境，用于在受控条件下隔离评估宏观利率、政策变化、公司财报与突发新闻等外部因素对交易行为、换手率与价格波动的影响。文章特别强调**规避测试集数据泄漏（data leakage）**——通过合成股票代码与隔离真实历史记忆，观察不同大模型在“无历史走势先验”的自由交易环境中的风格分化与收益差距。

**与主题的关系**: 代表金融领域从单 Agent 回测转向 **L3 受控多智能体股票交易沙盒**的早期系统实验，重点回应了金融 LLM 评测中的记忆泄漏痛点。

## 对我们的用处

- “去标识化/合成资产 + 外生冲击注入”的防泄漏协议，是做金融 EWM 评测基准时堵死大模型背历史行情漏洞的必备设计。
- 可用于对比不同基座模型在同套外生金融事件（加息、财报、谣言）下的风险偏好差异。

## BibTeX

```bibtex
@article{zhang2026stockagent,
  title={When AI Meets Finance (StockAgent): A Benchmark for Simulating Large Language Model Behaviors in Controlled Trading Environments},
  author={Zhang, Chong and Liu, Xinyi and Zhang, Zhongmou and Jin, Mingyu and Li, Lingyao and Wang, Zhenting and Hua, Wenyue and Shu, Dong and Zhu, Suiyuan and Jin, Xiaobo and Li, Sujian and Du, Mengnan and Zhang, Yongfeng},
  journal={ACM Transactions on Intelligent Systems and Technology},
  year={2026},
  doi={10.1145/3844605}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
