# Self-Harness: Harnesses That Improve Themselves

- **论文**: Self-Harness: Harnesses That Improve Themselves
- **作者**: Hangfan Zhang, Shao Zhang, Kangcong Li, Chen Zhang, Yang Chen, Yiqun Zhang, Lei Bai, Shuyue Hu
- **发表**: arXiv 预印本（v1 2026-06-08，v3 2026-08-20，Shanghai AI Lab）
- **arXiv / DOI**: [arXiv:2606.09498](https://arxiv.org/abs/2606.09498)
- **代码**: [qzzqzzb/Self-Harness](https://github.com/qzzqzzb/Self-Harness)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.09498`）

Self-Harness 探索「不依赖更强的外部提议模型，由做题模型自己改写管着自己的 Harness」：先在 Harness 文件中显式声明可编辑面（启动指令、验证指令、子 Agent 列表等），将失败轨迹按三字段签名聚类成「证据包」（只描述失败模式，不给修改建议），由同一模型针对单类失败逐处提出局部改动，并在两份划分上做严格回归门禁——两份通过数均不减少且至少一份增加才合并保留。在三个编程/多应用基准 × 三个模型共九组实验上全部提升 3.5–40.6 个百分点，保留改动多为交付前的做事纪律（尽早落盘、提交前自检、翻完分页）。

**与主题的关系**: 与 `Meta-Harness` 并列的「同模型自提议 + 显式可编辑面 + 回归门禁」轻量 Harness 自进化路线。

## 对我们的用处

- 「显式声明可编辑面 + 失败模式聚类证据包 + 零退步回归测试」非常贴合日常 Skill/Harness 增量修补，成本远低于整库自由重写。
- 需注意其评测缺陷：第二份划分参与了每轮去留筛选，并非真正封存的独立测试集，我们在自己实验中必须坚持三切分（evolution / validation / sealed test）。

## BibTeX

```bibtex
@article{zhang2026selfharness,
  title={Self-Harness: Harnesses That Improve Themselves},
  author={Zhang, Hangfan and Zhang, Shao and Li, Kangcong and Zhang, Chen and Chen, Yang and Zhang, Yiqun and Bai, Lei and Hu, Shuyue},
  journal={arXiv preprint arXiv:2606.09498},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
