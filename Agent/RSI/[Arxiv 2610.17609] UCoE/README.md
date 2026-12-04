# Verifier-Harness Co-Evolution for Training-Free Self-Improvement on Open-Ended Tasks

| 元信息 | |
|---|---|
| **标题** | Verifier-Harness Co-Evolution for Training-Free Self-Improvement on Open-Ended Tasks |
| **作者** | Tianyi Xu, Yaolun Zhang, Yiran Wu, Joe Nguyen, Shengyu Dai, Saba Moeinizade, Zhenwen Shao, Qingyun Wu, Huazheng Wang |
| **机构** | PSU · Oregon State University (OSU) 等 |
| **发表** | arXiv 预印本（2026-10-13） |
| **arXiv** | [arXiv:2610.17609](https://arxiv.org/abs/2610.17609) |
| **代码 / 资源** | [tianyi0216/Unified-Co-Evolution](https://github.com/tianyi0216/Unified-Co-Evolution) |
| **类型** | 验证器 × Harness 免训练共演化 |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-03 基于 arXiv 官方元数据与完整摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

针对开放式任务缺乏真值测试、静态模型裁判既易出错又会随策略变强而过时的问题，提出免参数更新的 **UCoE**：同时演化**可执行验证器程序**与 **Harness 状态**。通过构造仅在单一属性上有差异、偏好明确的对比响应对（response contrasts），按验证器在**最弱对比族上的分辨力（driving capacity）**择优录取；选中的验证器负责单次诊断修复、决定交付版本、并门控经验是否允许写入 Harness。在 6 个开放式基准上相对直接生成胜率达 `59.00%`（Qwen3-8B, `+9.00 pp`）与 `57.19%`（Qwen3.8-27B, `+7.19 pp`），3 个可验证基准均值 `36.06% → 38.48%`。

## 对我们的用处

- **无真值环境下的验证器防腐化**：用“对比对最弱项分辨力”给验证器本身加硬门槛，直接对治 `AgenticRL-Bench` 等暴露的无强门控误收脏经验问题。

## BibTeX

```bibtex
@article{xu2026ucoe,
  title={Verifier-Harness Co-Evolution for Training-Free Self-Improvement on Open-Ended Tasks},
  author={Tianyi Xu and Yaolun Zhang and Yiran Wu and Joe Nguyen and Shengyu Dai and Saba Moeinizade and Zhenwen Shao and Qingyun Wu and Huazheng Wang},
  journal={arXiv preprint arXiv:2610.17609},
  year={2026},
  url={https://arxiv.org/abs/2610.17609}
}
```
