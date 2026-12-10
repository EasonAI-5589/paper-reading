# DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation

- **论文**: DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation
- **作者**: Xin Cheng, Xingkai Yu, Chenze Shao, Jiashi Li, Yunfan Xiong 等（含 Dongyan Zhao, Wenfeng Liang）
- **机构**: DeepSeek / Peking University
- **发表**: arXiv 预印本（2026-07-06）
- **arXiv / DOI**: [arXiv:2607.05147](https://arxiv.org/abs/2607.05147)
- **代码**: 暂未在 arXiv 摘要披露代码链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.05147`，见 [zotero/README.md](../../../../zotero/README.md)）

DeepSeek 与北大团队为解决并发服务中并行草稿器（parallel drafter）接收率快速衰减与长块校验浪费批容量的推理加速框架（`2026-07`）。`DSpark` 采用**半自回归草稿架构**（并行主干耦合轻量顺序模块以保留块内 token 依赖），并提出**置信度调度校验（confidence-scheduled verification）**——根据前缀存活概率估计与引擎吞吐曲线动态裁定每个请求的验证长度。在 `DeepSeek-V4` 真实线上流量部署中，于同吞吐水平下相对既定生产基线 `MTP-1` 将单用户生成速度再提 **60%–85%**。

**与主题的关系**: 直接服务于 [DeepSeek-V4](../../../LLM/%5BArxiv%202606.19348%20TR%5D%20DeepSeek-V4%20%28DeepSeek%29%20%E2%AD%90/) 生产部署，补充了我们在底层基础设施方面关于高并发投机解码如何影响吞吐–交互延迟前沿的系统细节。

## 对我们的用处

- **动态前缀置信度调度校验**：在 Agent 多轮高并发调用场景下，避免长并行投机块把宝贵 batch 算力浪费在低存活率后缀 token 上。

## BibTeX

```bibtex
@article{cheng2026dspark,
  title={DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation},
  author={Cheng, Xin and Yu, Xingkai and Shao, Chenze and others},
  journal={arXiv preprint arXiv:2607.05147},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
