# Are Frontier VLM Agents Ready to Be Robot Generalists? An Empirical Study with the Embodied Agent Arena

- **论文**: Are Frontier VLM Agents Ready to Be Robot Generalists? An Empirical Study with the Embodied Agent Arena
- **作者**: Haojian Huang、Pukun Zhao、Zexi Li、Yehang Zhang 等
- **机构**: HKUST (GZ) / CUHK / Knowin AI
- **发表**: arXiv 预印本（2026-10-01）
- **arXiv / DOI**: [arXiv:2610.00854](https://arxiv.org/abs/2610.00854)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.00854`，见 [zotero/README.md](../../../zotero/README.md)）

港科大（广州）、港中文与 Knowin AI 的 **Embodied Agent Arena**：在几何、空间推理、可供性、任务规划和操作五个领域评测 10 个 VLM Agent，1,000 个案例融合了 32 个已有来源和自建的 168 例 `GeoProbe`（相机、运动、深度与尺度估计）。极简 Harness 把任务决策完全交给模型。闭源模型五个领域全面领先；开源 VLM 空间推理尚可，但规划和操作明显落后。细粒度分析发现：相近的几何误差背后是不同的尺度 / 形状畸变；能估出有效区域不等于能找到可用的动作点；执行中会完成早期子目标却丢失对物体的控制、把动作绑到错误的接收区域，或在物理状态尚未满足时提前停下；**代码修复能让执行继续却完不成任务，自我复查会推翻原本正确的判断**。

**与主题的关系**: 失败模式分析最细的具身 Agent 评测；同团队还有长程记忆基准 WorldLines（arXiv 2606.18847，未单独收录）。

## 对我们的用处

- **「代码修复不等于任务完成、自查会推翻正确判断」等失败分类**：可直接复用到 Agent 评测的失败归因标签体系。

## BibTeX

```bibtex
@article{huang2026embodiedagentare,
  title={Are Frontier VLM Agents Ready to Be Robot Generalists? An Empirical Study with the Embodied Agent Arena},
  author={Huang, Haojian and Zhao, Pukun and Li, Zexi and others},
  journal={arXiv preprint arXiv:2610.00854},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
