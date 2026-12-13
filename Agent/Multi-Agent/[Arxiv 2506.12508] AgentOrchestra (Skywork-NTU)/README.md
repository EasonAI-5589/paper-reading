# AgentOrchestra: Orchestrating Multi-Agent Intelligence with the Tool-Environment-Agent(TEA) Protocol

- **论文**: AgentOrchestra: Orchestrating Multi-Agent Intelligence with the Tool-Environment-Agent(TEA) Protocol
- **作者**: Wentao Zhang, Liang Zeng, Yuzhen Xiao, Yongcong Li, Ce Cui, Yilei Zhao, Rui Hu, Yang Liu, Yahui Zhou, Bo An
- **机构**: Skywork AI、南洋理工大学（NTU）
- **发表**: arXiv 预印本（arXiv v1 提交于 2025-06-14，更新于 2026-05-28）
- **arXiv / DOI**: [arXiv:2506.12508](https://arxiv.org/abs/2506.12508)
- **代码**: 暂未见官方开源代码（arXiv 论文未附公开仓库链接）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2506.12508`）

针对现有 A2A 与 MCP 等协议难以支撑「智能体—工具—环境」跨生命周期联合协同与版本化追踪的问题，本文提出 **TEA（Tool-Environment-Agent）协议**，将智能体、工具与运行环境统一抽象为带显式生命周期的一等公民版本化资源，支持端到端上下文、版本管理与在线能力持续演化；并在此协议之上构建分层多智能体编排框架 **AgentOrchestra**，由中心规划器统筹调度专用子代理并在执行期动态扩展工具与代理能力。在 4 项挑战性基准上表现领先，其中在 GAIA 测试集上达到 `89.04%`。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，聚焦协议层资源生命周期统一（TEA）与中心分层多智能体编排。

## 对我们的用处

- 将 Tool / Environment / Agent 升格为带版本与显式生命周期的一等资源，对跨会话状态追踪与环境隔离抽象有清晰工程启发。
- 从术语辨析上，`AgentOrchestra` 与 `MAS-Orchestra`、`AOrchestra` 共同表明 `*Orchestra` 命名空间已高度拥挤，新方法命名应主动规避撞名。

## BibTeX

```bibtex
@article{zhang2025agentorchestra,
  title={AgentOrchestra: Orchestrating Multi-Agent Intelligence with the Tool-Environment-Agent(TEA) Protocol},
  author={Zhang, Wentao and Zeng, Liang and Xiao, Yuzhen and Li, Yongcong and Cui, Ce and Zhao, Yilei and Hu, Rui and Liu, Yang and Zhou, Yahui and An, Bo},
  journal={arXiv preprint arXiv:2506.12508},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
