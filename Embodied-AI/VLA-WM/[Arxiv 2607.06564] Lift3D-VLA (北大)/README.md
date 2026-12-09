# Lift3D-VLA: Lifting VLA Models to 3D Geometry and Dynamics-Aware Manipulation

- **论文**: Lift3D-VLA: Lifting VLA Models to 3D Geometry and Dynamics-Aware Manipulation
- **作者**: Jiaming Liu、Qingpo Wuwu、Nuowei Han、Hao Chen 等
- **机构**: PKU（张尚彤组）/ CUHK
- **发表**: arXiv 预印本（2026-07-07）
- **arXiv / DOI**: [arXiv:2607.06564](https://arxiv.org/abs/2607.06564)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.06564`，见 [zotero/README.md](../../../zotero/README.md)）

北大的 **Lift3D-VLA**：给 VLA 加上显式 3D 点云推理和时间连贯的动作生成。已有引入 3D 的 VLA 受限于数据量和 3D 编码中的几何信息损失，也没能同时刻画动态环境中的 3D 几何与时间结构化动作。方法上，① 在前作 Lift3D 的基础上改进 2D 模型提升策略，把 3D 点与预训练的 2D 位置编码几何对齐，使 VLA 的视觉编码器能直接编码点云且尽量少丢空间信息；② 提出 **几何中心掩码自编码（GC-MAE）**：双目标自监督，既重建当前点云，又**预测其未来几何演化**，让 2D 视觉编码器同时内化 3D 结构和动力学。

**与主题的关系**: 刘卓洋所在北大 HMI 组的 3D 线；「预测未来几何」与 [MLA](../%5BArxiv%202509.26642%5D%20MLA%20%28%E5%8C%97%E5%A4%A7-%E5%8C%97%E4%BA%AC%E4%BA%BA%E5%BD%A2%29/)、[Physical-Words](../%5BArxiv%202610.26854%5D%20Physical-Words%20%28NVIDIA-%E5%8C%97%E5%A4%A7-Berkeley%29%20%E2%AD%90/) 的预测式目标一致。

## 对我们的用处

- **重建当前点云 + 预测未来几何的双目标自监督**：给 VLA 视觉编码器补 3D 与动力学感知的低成本预训练任务。

## BibTeX

```bibtex
@article{liu2026lift3dvla,
  title={Lift3D-VLA: Lifting VLA Models to 3D Geometry and Dynamics-Aware Manipulation},
  author={Liu, Jiaming and Wuwu, Qingpo and Han, Nuowei and others},
  journal={arXiv preprint arXiv:2607.06564},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
