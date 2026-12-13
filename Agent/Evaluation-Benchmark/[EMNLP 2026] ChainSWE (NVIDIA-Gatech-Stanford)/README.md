# ChainSWE: Benchmarking Coding Agents on Multi-Bug Software Maintenance

- **论文**: ChainSWE: Benchmarking Coding Agents on Multi-Bug Software Maintenance
- **作者**: Qirui Jin, Lingching Tung, Kenan Li, Qiyang Shi, Yushi She, Huanzhong Jia, Harrison Zhao, Kejing Xia, Zhenbang Du, Jiaxin Pei, Zhenyu Zhang, Zhen Qi, Yuyan Duan, Wenke Lee, Zijian Jin
- **机构**: NVIDIA、University College London、New York University、Georgia Institute of Technology、Cornell University、Stanford University、Northeastern University 等
- **发表**: EMNLP 2026 Main（`DOI: 10.18653/2026.emnlp-main.371`；arXiv 提交于 2026-07-01）
- **arXiv / DOI**: [doi:10.18653/2026.emnlp-main.371](https://doi.org/10.18653/2026.emnlp-main.371) · [arXiv:2607.02606](https://arxiv.org/abs/2607.02606)
- **数据**: [C-lister/ChainSWE (Hugging Face)](https://huggingface.co/datasets/C-lister/ChainSWE)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.02606`，见 [zotero/README.md](../../../zotero/README.md)）

针对现有软件工程基准（SWE-bench 家族）每修一道题就重置一次仓库、从而把真实连续软件维护割裂为孤立单次会话的失真问题，ChainSWE 从六大 SWE-bench 系列数据集中按真实时间顺序挖掘了跨越 `54` 个 Python 项目的 `304` 道彼此存在先后依赖的连续 Issue 链。评测要求代理在同一共享演化代码库中连续完成整条修复链且**中间不重置仓库**。跨多种模型与代理脚手架的实测表明，随着修复链长度增加，智能体整体通过率暴跌最高达 **`70%`**，凸显长程跨会话状态延续与防回归修改的重要性。

**与主题的关系**: 归属 [Agent/Evaluation-Benchmark](../) 方向 1，与 [FeatureLoop](../%5BArxiv%202610.35488%5D%20FeatureLoop%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83-%E6%B8%AF%E4%B8%AD%E6%96%87%29%20%E2%AD%90/) 共同构建「连续演进共享仓库防退化」的关键压力基准。

## 对我们的用处

- 专门用于压测「跨会话状态交接（Cross-Session Handover）+ 变更防回归与上下文防污染」是否真正稳健，避免只在单题 reset 设定下虚高。

## BibTeX

```bibtex
@inproceedings{jin2026chainswe,
  title={ChainSWE: Benchmarking Coding Agents on Multi-Bug Software Maintenance},
  author={Jin, Qirui and Tung, Lingching and Li, Kenan and Shi, Qiyang and She, Yushi and Jia, Huanzhong and Zhao, Harrison and Xia, Kejing and Du, Zhenbang and Pei, Jiaxin and Zhang, Zhenyu and Qi, Zhen and Duan, Yuyan and Lee, Wenke and Jin, Zijian},
  booktitle={Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year={2026},
  doi={10.18653/2026.emnlp-main.371},
  eprint={2607.02606},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
