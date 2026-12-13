# MasRouter: Learning to Route LLMs for Multi-Agent Systems

- **论文**: MasRouter: Learning to Route LLMs for Multi-Agent Systems
- **作者**: Yanwei Yue, Guibin Zhang, Boyang Liu, Guancheng Wan, Kun Wang, Dawei Cheng, Yiyan Qi
- **机构**: 同济大学、武汉大学、南洋理工大学（NTU）、IDEA
- **发表**: ACL 2025 Main（`DOI: 10.18653/v1/2025.acl-long.757`；arXiv 提交于 2025-02-16）
- **arXiv / DOI**: [doi:10.18653/v1/2025.acl-long.757](https://doi.org/10.18653/v1/2025.acl-long.757) · [arXiv:2502.11133](https://arxiv.org/abs/2502.11133)
- **代码**: [yanweiyue/masrouter](https://github.com/yanweiyue/masrouter)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2502.11133`）

现有 LLM 路由方法主要聚焦单智能体问答，只为单条查询挑选单一模型，忽略了多智能体系统中「协作模式选择、角色分配与异构 LLM 分配」的联合耦合。MasRouter 首次形式化提出多智能体系统路由问题（Multi-Agent System Routing, MASR），利用级联控制器网络（Cascaded Controller Network）按步联合决策协作模式（如 Chain/Debate 等）、智能体角色配置与各节点异构 LLM 分配，以归纳方式按需构造兼顾效果与成本的异构 MAS。实验表明其在 MBPP 上相比 SOTA 提升 `1.8%–8.2%`，在 HumanEval 上最高节省 `52.07%` 推理开销，并可即插即用接入主流 MAS 框架节省 `17.21%–28.17%` 开销。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，是将单智能体模型路由拓展至「协作模式 × 角色分配 × 异构 LLM 路由」联合优化的代表工作。

## 对我们的用处

- 明确示范了异构 LLM 路由在多智能体编排中的节费潜力，是异构模型池路由实验的基础参照方法之一。
- 其决策主要面向短程单轮协作图前馈配置，尚未覆盖真实沙盒执行中的多轮报错退回、上下文投影压缩与工作区隔离冲突问题。

## BibTeX

```bibtex
@inproceedings{yue2025masrouter,
  title={MasRouter: Learning to Route LLMs for Multi-Agent Systems},
  author={Yue, Yanwei and Zhang, Guibin and Liu, Boyang and Wan, Guancheng and Wang, Kun and Cheng, Dawei and Qi, Yiyan},
  booktitle={Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL)},
  year={2025},
  doi={10.18653/v1/2025.acl-long.757},
  eprint={2502.11133},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
