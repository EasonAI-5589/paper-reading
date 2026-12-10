# SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models

- **论文地址**: https://arxiv.org/abs/2411.05007
- **代码 / 项目主页**: [GitHub (`nunchaku`)](https://github.com/mit-han-lab/nunchaku) · [量化库 (`deepcompressor`)](https://github.com/mit-han-lab/deepcompressor) · [项目主页](https://hanlab.mit.edu/projects/svdquant)
- **发布日期 / 机构**: 2024-11（ICLR 2025 Spotlight），MIT / NVIDIA / CMU / Princeton / UC Berkeley / SJTU / Pika Labs
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Quantization](../README.md) 中**高敏扩散模型（DiT/UNet）W4A4 低秩离群点吸收与算子融合引擎（Nunchaku）**的里程碑工作。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

不同于在权重和激活间互相转移误差的 SmoothQuant，直接用高精度 16-bit 低秩 SVD 分支吸收双侧离群点并将残差送入 4-bit 量化分支，配合融合引擎 `Nunchaku` 在 RTX 4090/5090 实现 **3.5×** 省显存与 **3.0×–3.1×** 加速。

## 核心机制与主要结论

- **低秩分支吸收离群点（Low-Rank Outlier Absorption）**：先将激活侧离群点平滑迁移至权重侧，再借助高精 SVD 分解拆分 16-bit 低秩通道承接异常极值，大幅收紧剩余权重块的 W4A4 量化动态范围。
- **Nunchaku Co-Design 算子融合引擎**：把低秩分支的下投影直接融合进主 4-bit 量化分支的激活量化核内、上投影融合进反量化写回路径，消除额外全局激活读写与 kernel launch 开销。
- **多模型多硬件实测**：覆盖 `FLUX.1`、PixArt-$\Sigma$、SANA、SDXL，在保住视觉保真度同时将 `FLUX.1-dev` 显存压缩 **3.5×**（22.7 GiB 级压至单卡可装），Laptop RTX 4090 上相对 W4A16 提速 **3.0×**，RTX 5090 NVFP4 上提速 **3.1×**（整机端到端相对 16-bit 提速 **8.7×–10.1×**）。

## 对我们的用处

- 既解决视觉生成与视频/世界模型 DiT 底座的高效部署瓶颈，其「极小高精伴随分支 + 主干低比特算子内融合」设计对 VLA/World-Model 端侧量化有直接复用价值。

## BibTeX

```bibtex
@inproceedings{li2025svdquant,
  title={SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models},
  author={Li, Muyang and Lin, Yujun and Zhang, Zhekai and Cai, Tianle and Li, Xiuyu and Guo, Junxian and Xie, Enze and Meng, Chenlin and Zhu, Jun-Yan and Han, Song},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025},
  eprint={2411.05007},
  archivePrefix={arXiv}
}
```
