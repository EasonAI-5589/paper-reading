# BankerToolBench: Evaluating AI Agents in End-to-End Investment Banking Workflows

- **论文**: BankerToolBench: Evaluating AI Agents in End-to-End Investment Banking Workflows
- **作者**: Elaine Lau, Markus Dücker, Ronak Chaudhary, Hui Wen Goh 等 27 位作者
- **机构**: Handshake AI（联合 502 名头部投行从业者）
- **发表**: arXiv 预印本（2026-04-13）
- **arXiv / 链接**: [arXiv:2604.11304](https://arxiv.org/abs/2604.11304) · [GitHub (Handshake-AI-Research/bankertoolbench)](https://github.com/Handshake-AI-Research/bankertoolbench)

**BankerToolBench (BTB)** 是 Handshake AI 在推出 [ATLAS-Finance](../%5BArxiv%202611.22085%5D%20ATLAS-Finance%20%E2%9C%85/) 之前发布的开源端到端初级投行工作流基准：联合头部投行 **502 位从业者**设计，要求 Agent 像初级 banker 一样浏览数据室、调用行情平台与 SEC 文件库等行业工具，交付包括 **Excel 财务模型、PowerPoint 路演材料与 PDF/Word 报告**在内的多文件交付件（人工单题耗时最高达 **21 小时**），每题按资深银行家定义的 **100+ 条 Rubric** 自动评估。实测 9 个前沿模型显示，最强模型 **`GPT-5.4`** 仍未通过近半数 Rubric 细则，且银行家判定其 **`0%`** 产出达到可交付客户水准（client-ready）；失败分析突出指向跨文件一致性断裂等问题。

**与主题的关系**: 与 `ATLAS-Finance` 同源的早期卖方投行多文件工作流基准，侧重多交付件（Excel/PPT/Word）工具协作与跨产物一致性。

## 对我们的用处

- 补全了投行基准从「数据室多产物交付（BTB）」演进到「散落多应用邮件/Slack 工作区长程建模（ATLAS-Finance）」的谱系脉络。
- 其对「跨产物一致性断裂」与「Rubric 得分 vs client-ready 率鸿沟」的刻画，可用于设计多文件 Agent 交付件的验收门禁。

## BibTeX

```bibtex
@article{lau2026bankertoolbench,
  title   = {BankerToolBench: Evaluating AI Agents in End-to-End Investment Banking Workflows},
  author  = {Lau, Elaine and Dücker, Markus and Chaudhary, Ronak and Goh, Hui Wen and Wei, Rosemary and Kumar, Vaibhav and Qunbar, Saed and Gogia, Guram and Liu, Yi and Millslagle, Scott and Borazjanizadeh, Nasim and Tkachenko, Ulyana and Danquah, Samuel Eshun and Schweiker, Collin and Karumathil, Vijay and Devalaraju, Asrith and Sandadi, Varsha and Nam, Haemi and Arani, Punit and Epps, Ray and Arif, Abdullah and Bhaiwala, Sahil and Northcutt, Curtis and Wang, Skyler and Athalye, Anish and Mueller, Jonas and Guzmán, Francisco},
  journal = {arXiv preprint arXiv:2604.11304},
  year    = {2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
