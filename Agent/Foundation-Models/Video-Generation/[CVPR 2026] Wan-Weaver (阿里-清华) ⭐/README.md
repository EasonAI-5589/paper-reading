# Wan-Weaver: Interleaved Multi-modal Generation via Decoupled Training

- **论文**: Wan-Weaver: Interleaved Multi-modal Generation via Decoupled Training
- **作者**: Jinbo Xing, Zeyinzi Jiang, Yuxiang Tuo, Chaojie Mao 等（含 Yu Liu, Yujiu Yang）
- **机构**: 阿里-清华
- **发表**: CVPR 2026 Camera-ready（`arXiv:2603.25706`, `2026-03-26`）
- **arXiv / DOI**: [arXiv:2603.25706](https://arxiv.org/abs/2603.25706)
- **代码**: 项目主页：[doubiiu.github.io/projects/WanWeaver](https://doubiiu.github.io/projects/WanWeaver)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2603.25706`，见 [zotero/README.md](../../../../zotero/README.md)）

阿里 `Wan` 团队与清华发表于 CVPR 2026 的图文交错多模态生成工作，解决统一模型能多模态输入但通常只能单模态输出的瓶颈。团队将长程交错生成拆解为 **Planner（规划器：用文本代理表示视觉内容以低成本学长程跨模态规划）** 与 **Visualizer（渲染器：由参考图像与密集文本描述合成视觉一致结果）** 两大解耦模块，在不依赖真实交错生成标注语料下涌现出长程文本连贯性与视觉主体一致性。

**与主题的关系**: 代表阿里 `Wan` 系列在「文本规划器 × 视觉生成器解耦做长程多模态内容生成」方向的探索，与快手 [Kling-Omni](../%5BArxiv%202512.16776%20TR%5D%20Kling-Omni%20%28%E5%BF%AB%E6%89%8B%29%20%E2%AD%90/) 的端到端统一路径形成清晰对照。

## 对我们的用处

- **Textual-Proxy 规划 + 参考渲染解耦**：在缺少原生多模态交错轨迹数据时，先用文本代理训规划再用参考图约束一致性，可低成本复用现有图文数据。

## BibTeX

```bibtex
@inproceedings{xing2026wanweaver,
  title={Wan-Weaver: Interleaved Multi-modal Generation via Decoupled Training},
  author={Xing, Jinbo and Jiang, Zeyinzi and Tuo, Yuxiang and others},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026},
  eprint={2603.25706},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
