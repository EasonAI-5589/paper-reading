# Co-Design Bench: Multimodal Collaborative Coding Evaluation for Agentic Models

- **论文**: Co-Design Bench: Multimodal Collaborative Coding Evaluation for Agentic Models
- **作者**: Xilin Wei, Shengyuan Ding, Xinyu Fang, Tiancheng Gu 等（含 Shuai Bai, Dayiheng Liu）
- **机构**: 阿里Qwen
- **发表**: arXiv 预印本（2026-10-26，Alibaba Qwen）
- **arXiv / DOI**: [arXiv:2610.35138](https://arxiv.org/abs/2610.35138)
- **代码**: 暂未在 arXiv 摘要披露代码链接（阿里 Qwen 团队）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.35138`，见 [zotero/README.md](../../../zotero/README.md)）

阿里 Qwen 团队（白帅 & 刘大一恒）发布的真实应用修改与协同编程基准 `Co-Design Bench`（`2026-10`）。① **从真实用户版本回滚与重述追问筛选难题**：从 26,314 次真实编码会话、37,463 条去重查询中专门挑选携带历史失败信号的 **273 个应用改造任务**（配完整起始可运行代码 + **2,331 条专家隐藏验收标准**），拆成带音画/文档输入的多模态编辑（ME）与跨组件状态数据流仓库编辑（RE）双赛道；② **无参考答案的 `Judge-then-Refute` 协议**：结合源码与真实浏览器渲染/交互证据打分，并用独立验证器（Refuter）专门挑刺反驳阳性判定。十个主流模型端点最强也仅平均通过 `69.9%` 条标准、**整题全通率仅 `26.4%`**（ME `23.5%`，仓库跨组件编辑 RE 仅 **`9.5%`**）。

**与主题的关系**: 与 [NL2Repo-Bench](../%5BICML%202026%5D%20NL2Repo-Bench%20%28%E5%AD%97%E8%8A%82Seed-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/)（从零建库）、[FeatureLoop](../%5BArxiv%202610.35488%5D%20FeatureLoop%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E6%B8%AF%E4%B8%AD%E6%96%87%29%20%E2%AD%90/)（多轮演化需求）构成大厂编码评测三足鼎立；`Judge-then-Refute` 验证器思路可与 [Agent/RSI](../../Harness-RSI/) 的验证器审计直接互鉴。

## 对我们的用处

- **从回滚/追问信号抽真实失败题 + Judge-then-Refute 反驳验证**：做无标准答案的应用/前端修改评测时，不用合成假题也不用 LLM 单方面放水，可直接借用这套构造与裁判机制。

## BibTeX

```bibtex
@article{wei2026codesignbench,
  title={Co-Design Bench: Multimodal Collaborative Coding Evaluation for Agentic Models},
  author={Wei, Xilin and Ding, Shengyuan and Fang, Xinyu and others},
  journal={arXiv preprint arXiv:2610.35138},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
