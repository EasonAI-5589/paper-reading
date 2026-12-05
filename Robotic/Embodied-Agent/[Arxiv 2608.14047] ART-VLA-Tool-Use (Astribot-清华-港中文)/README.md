# ART-VLA-Tool-Use: Evolve Vision-Language-Action Model into an Agent with On-the-fly Tool-use

- **论文**: Evolve Vision-Language-Action Model into an Agent with On-the-fly Tool-use
- **作者**: Ding Yi、Yanzhao Yu、Xili Dai、Xianbiao Qi 等
- **机构**: Astribot（星尘智能）/ Tsinghua / CUHK
- **发表**: arXiv 预印本（2026-08-14）
- **arXiv / DOI**: [arXiv:2608.14047](https://arxiv.org/abs/2608.14047)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2608.14047`，见 [zotero/README.md](../../../zotero/README.md)）

Astribot、清华与港中文提出 **ART（Agentic Robot with Tool-use）**：把端到端 VLA 与 agentic 工具调用结合起来的工具注入框架，可以微调任意 VLA 去调用现成的低层视觉、高层可供性和本体增强工具模块。用工具缩小连续动作的解空间，既提升跨任务泛化，又降低数据依赖。作者只构建了 3 万条工具调用轨迹与动作示教（远少于基线所用数据），并设计了长轨迹工具推理的训练方案；在仿真和真机任务（如黑暗中、新视角下的抓放）上，成功率比主流基线高约 20%。

**与主题的关系**: 「VLA 自己学会调工具」，与 [VLAs-as-Tools](../%5BArxiv%202605.13119%5D%20VLAs-as-Tools%20%28%E4%B8%8A%E4%BA%A4%29/)（VLA 被当成工具调用）方向相反，互为对照。

## 对我们的用处

- **用工具缩小 VLA 的动作解空间**：给 VLA 方向「外挂感知 / 可供性工具以降低数据需求」提供设计参考。

## BibTeX

```bibtex
@article{ding2026artvlatooluse,
  title={Evolve Vision-Language-Action Model into an Agent with On-the-fly Tool-use},
  author={Ding, Yi and Yu, Yanzhao and Dai, Xili and others},
  journal={arXiv preprint arXiv:2608.14047},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
