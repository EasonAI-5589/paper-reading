# Physical Words: A Vocabulary for Structuring Latent Reasoning in Robot Manipulation

- **论文**: Physical Words: A Vocabulary for Structuring Latent Reasoning in Robot Manipulation
- **作者**: Jiaming Liu、Xinghao Zhu、Yiming Zhang、Shanghang Zhang 等
- **机构**: NVIDIA / PKU / UC Berkeley（Jiaming Liu 一作，刘卓洋、Dantong Niu 为作者）
- **发表**: arXiv 预印本（2026-10-21）
- **arXiv / DOI**: [arXiv:2610.26854](https://arxiv.org/abs/2610.26854)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.26854`，见 [zotero/README.md](../../../zotero/README.md)）

**PhysWord**：先推理再行动的机器人基础模型，核心是「**物理词**」——用原子动作动词作为共享语义锚点，承载物理动力学的连续表示。语言推理能表达任务语义却难以刻画细粒度物理动力学；隐空间推理能建模未来状态演化，却缺少把动力学组织成可复用推理原语的结构。PhysWord 预测即将到来的原子动作词，并把这些词的上下文隐状态直接对齐到由对应未来观测导出的隐空间目标；在此基础上构建时间结构化的 PhysWord 空间，每个动作词都有视觉版和可选的触觉版。跨未来时间步自回归预测物理词，能捕捉执行阶段之间的转换，为动作生成提供结构化的多模态上下文。视触觉 UniVTAC 成功率 `90.3%`、纯视觉 LIBERO-Long `99.6%`，均为 SOTA，真机双臂任务也优于对比方法。

**与主题的关系**: 把 [LaST0](../%5BarXiv%202601.05248%5D%20LaST0%20%28%E5%8C%97%E5%A4%A7-%E5%8C%97%E8%88%AA-%E6%B8%AF%E4%B8%AD%E6%96%87%29%20%E2%9C%85/) 的隐空间推理加上「动作词」结构；与 [MLA](../%5BArxiv%202509.26642%5D%20MLA%20%28%E5%8C%97%E5%A4%A7-%E5%8C%97%E4%BA%AC%E4%BA%BA%E5%BD%A2%29/) 同属预测未来表示的路线。

## 对我们的用处

- **用动作动词给隐空间未来预测加语义锚点**：给带隐空间推理的 VLA 设计中间监督时，比纯隐变量更可解释、比纯语言更细的折中方案。

## BibTeX

```bibtex
@article{liu2026physicalwords,
  title={Physical Words: A Vocabulary for Structuring Latent Reasoning in Robot Manipulation},
  author={Liu, Jiaming and Zhu, Xinghao and Zhang, Yiming and others},
  journal={arXiv preprint arXiv:2610.26854},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
