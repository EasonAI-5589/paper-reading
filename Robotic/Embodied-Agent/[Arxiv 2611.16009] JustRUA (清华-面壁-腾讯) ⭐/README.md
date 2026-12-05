# JustRUA: A Controlled Study of GPT-6 Robot-Use Agents

- **论文**: JustRUA: A Controlled Study of GPT-6 Robot-Use Agents
- **作者**: Zefan Wang、Yufan Dang、Xuanwei Shi、Mingqi Gao 等
- **机构**: Tsinghua（Yuan Yao、Xin Cong）/ HUST / PKU / ModelBest（面壁智能）/ Tencent
- **发表**: arXiv 预印本（2026-11-11）
- **arXiv / DOI**: [arXiv:2611.16009](https://arxiv.org/abs/2611.16009)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.16009`，见 [zotero/README.md](../../../zotero/README.md)）

清华、面壁智能与腾讯等对 GPT-6 RUA 做的受控拆解研究。RoboDojo 上的 RUA 分数涨得很快，但各系统的 Harness 和测试子集不同，往往一次改好几处设计，看不出收益来自哪里。作者在同一框架下逐项测试四类设计：模型外的 Harness、动作接口、经验复用和提供给模型的场景几何。结论：**保留完整回合历史、让每段动作提前停的精简 Harness** 就能走很远；经验复用会改变模型行为，但不是免费午餐；**场景几何帮助最大**，即使深度只从 RGB 预测也有效。JustRUA 从官方 L3 Harness 出发只保留最关键的部分，不用学习型策略、自我改进循环或任务专属调优，就把 RoboDojo 仿真分数从 29.7 提到 50.3。

**与主题的关系**: RUA 设计空间的消融总账，适合在读 [HexaShell](../%5BArxiv%202610.23479%5D%20HexaShell%20%28HexaFuture%29%20%E2%AD%90/)、[PyRUA-Lean](../%5BArxiv%202610.01939%5D%20PyRUA-Lean%20%28%E5%8C%97%E5%A4%A7-NUS-NVIDIA%29%20%E2%AD%90/)、[SOLVE](../%5BArxiv%202611.34750%5D%20SOLVE%20%28%E6%B8%85%E5%8D%8E-NVIDIA%29%20%E2%AD%90/) 之前先读。

## 对我们的用处

- **完整历史 + 动作提前停 + 场景几何三件事贡献最大**：搭具身 Agent Harness 时可直接按这个优先级取舍。

## BibTeX

```bibtex
@article{wang2026justrua,
  title={JustRUA: A Controlled Study of GPT-6 Robot-Use Agents},
  author={Wang, Zefan and Dang, Yufan and Shi, Xuanwei and others},
  journal={arXiv preprint arXiv:2611.16009},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
