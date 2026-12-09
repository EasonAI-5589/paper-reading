# Token Compression（视觉与多模态推理压缩基础设施） 📦

> 本目录归属 [Foundation-Models/Infra](../README.md)（原顶层 `MLLM-Token-Compression/` 于 `2026-12-10` 迁入），聚焦多模态大语言模型（MLLM）的视觉 Token 剪枝、融合与压缩推理加速研究。

## 📂 目录结构（19 篇）

| 论文 | Venue | 机构 | 方向 |
|------|-------|------|------|
| ⭐ [FastV](./%5BECCV%202024%5D%20FastV%20%28%E5%8C%97%E5%A4%A7-%E9%98%BF%E9%87%8C%29%20%E2%9C%85%E2%AD%90/) | ECCV 2024 | Peking University / Alibaba Group | Text-aware pruning (attention-based) |
| ⭐ [SparseVLM](./%5BICML%202025%5D%20SparseVLM%20%28%E5%8C%97%E5%A4%A7-Berkeley%29%20%E2%9C%85%E2%AD%90/) | ICML 2025 | PKU / Fudan / **UC Berkeley** / SJTU / Panasonic | Text-guided sparsification |
| [PyramidDrop](./%5BCVPR%202025%5D%20PyramidDrop%20%28%E4%B8%AD%E7%A7%91%E5%A4%A7-%E4%B8%8A%E6%B5%B7AI%20Lab-%E6%B8%AF%E4%B8%AD%E6%96%87%29%20%E2%9C%85/) | CVPR 2025 | USTC / Shanghai AI Lab / CUHK | Progressive layer-wise pruning |
| [VisionZip](./%5BCVPR%202025%5D%20VisionZip%20%28%E6%B8%AF%E4%B8%AD%E6%96%87-%E6%B8%AF%E7%A7%91%E5%A4%A7%29%20%E2%9C%85/) | CVPR 2025 | CUHK / HKUST / HITSZ | CLS attention + similarity merging |
| [DivPrune](./%5BCVPR%202025%5D%20DivPrune%20%28%E5%8D%8E%E4%B8%BA%29%20%E2%9C%85/) | CVPR 2025 | Huawei Technologies Canada | Diversity-based pruning |
| ⭐ [CDPruner](./%5BNeurIPS%202025%5D%20CDPruner%20%28%E5%8C%97%E5%A4%A7-%E5%AD%97%E8%8A%82%29%20%E2%9C%85%E2%AD%90/) | NeurIPS 2025 | Peking University / **ByteDance** | DPP conditional diversity |
| [HoloV](./%5BNeurIPS%202025%5D%20HoloV%20%28%E6%B8%AF%E7%A7%91%E5%A4%A7-%E4%B8%8A%E4%BA%A4%29%20%E2%9C%85/) | NeurIPS 2025 | HKUST(GZ) / HKUST / INSAIT / SJTU | Crop-wise 自适应分配 + Diversity Variance |
| [SCOPE](./%5BNeurIPS%202025%5D%20SCOPE%20%E2%9C%85/) | NeurIPS 2025 | UESTC / A*STAR Singapore | Saliency × coverage greedy |
| ⭐ [VScan](./%5BTMLR%202026%5D%20VScan%20%28CMU-%E8%85%BE%E8%AE%AF%29%20%E2%9C%85%E2%AD%90/) | TMLR 2026 | **CMU** / **Tencent AI Lab** | Two-stage: global-local scan + middle-layer pruning |
| [VisionTrim](./%5BICLR%202026%5D%20VisionTrim%20%28%E6%B5%99%E5%A4%A7%29%20%E2%9C%85/) | ICLR 2026 | ZJU / NUAA / Udeer.ai | DVTS + text-guided merge |
| [HiDivDrop](./%5BICLR%202026%5D%20HiDivDrop%20%28%E4%B8%8A%E4%BA%A4-%E4%B8%AD%E7%A7%91%E5%A4%A7%29%20%E2%9C%85/) | ICLR 2026 | EIT Ningbo / SJTU / USTC / LMU | Late injection + concave pyramid pruning |
| [StopLooking / DART](./%5BArxiv%202502.11494%5D%20StopLooking%20%28%E4%B8%8A%E4%BA%A4-%E4%B8%8A%E6%B5%B7AI%20Lab-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85/) | EMNLP 2025 (`2502.11494`) | SJTU / Shanghai AI Lab / SYSU / PKU | Duplication-based pruning (challenges importance paradigm) |
| [ToDRE](./%5BArxiv%202505.18757%5D%20ToDRE%20%28NTU%29%20%E2%9C%85/) | arXiv 2505.18757 | NTU Singapore / ZJUT / Terminus AI | Diversity + task relevance two-stage |
| [Nüwa](./%5BArxiv%202602.02951%5D%20Nuwa%20%28%E5%8D%8E%E4%B8%BA%29%20%E2%9C%85/) | ICLR 2026 (`2602.02951`) | Guangdong Lab / 西电 / PolyU / Huawei | Spatial integrity + RPME |
| [SwiftVLM](./%5BArxiv%202602.03134%5D%20SwiftVLM%20%28%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) | arXiv 2602.03134 | Tsinghua University | Bypass + DP layer selection |
| [FSR](./%5BArxiv%202602.05809%5D%20FSR%20%28%E5%93%88%E5%B7%A5%E5%A4%A7-%E6%B5%99%E5%A4%A7%29%20%E2%9C%85/) | arXiv 2602.05809 | HIT / Zhejiang University | Focus-Scan-Refine three-stage |
| ⭐ [IDPruner](./%5BArxiv%202602.13315%5D%20IDPruner%20%28%E6%B8%85%E5%8D%8E-%E8%85%BE%E8%AE%AF%29%20%E2%9C%85%E2%AD%90/) | arXiv 2602.13315 | Tsinghua University / **Tencent AngelSlim** | MMR 调和重要性与多样性，兼容 FlashAttention |
| [Survey (TechRxiv)](./%5BTechRxiv%202025%5D%20Survey-Token-Compression%20%28%E6%B5%99%E5%A4%A7-NUS%29%20%E2%9C%85/) | TechRxiv 2025 | ZJU / Westlake / XMU / NUS / UW-Madison | 综述 |
| ⭐ [Survey (Arxiv)](./%5BArxiv%202507.20198%5D%20Survey-Token-Compression%20%28%E6%B5%99%E5%A4%A7-NUS%29%20%E2%9C%85%E2%AD%90/) | arXiv 2507.20198 | ZJU / Westlake / XMU / NUS / UW-Madison | 综述（50+ 方法全景，4 位置 × 5 决策维度分类） |

## 🔗 资源

| 资源 | 链接 |
|------|------|
| GitHub 论文列表 | [yaolinli/MLLM-Token-Compression](https://github.com/yaolinli/MLLM-Token-Compression) |

---

*更新日期：2026-02-22*
