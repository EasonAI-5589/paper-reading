# Isolation as a First-Class Principle for LLM-Agent System Safety

- **论文**: Isolation as a First-Class Principle for LLM-Agent System Safety: Concepts, Taxonomy, Challenges and Future Directions
- **作者**: Huihao Jing, Wenbin Hu, Shaojin Chen, Haochen Shi, Sirui Zhang, Hanyu Yang, Changxuan Fan, Zhongwei Xie, Hongyu Luo, Wun Yu Chan, Wei Fan, Haoran Li, Yangqiu Song
- **机构**: HKUST、NYU、SWUPL、MODEIO.AI
- **发表**: Findings of EMNLP 2026（`DOI: 10.18653/2026.findings-emnlp.976`；arXiv 提交于 2026-07-14）
- **arXiv / DOI**: [doi:10.18653/2026.findings-emnlp.976](https://doi.org/10.18653/2026.findings-emnlp.976) · [arXiv:2607.12406](https://arxiv.org/abs/2607.12406)
- **代码**: 暂未见官方开源代码
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.12406`，见 [zotero/README.md](../../../zotero/README.md)）

针对 LLM 智能体安全研究长期按具体攻击手法（提示注入、工具滥用、记忆投毒等）碎片化割裂、难以解释跨组件污染传播共因的问题，这篇综述首次将**隔离（Isolation）**提升为智能体系统安全的一等公民设计原则，建立五边界分类学：**User-Agent**、**Agent-Tool**、**Agent-Execution**、**Agent-Agent** 与 **System-Environment**。通过追踪隔离边界失效如何诱发跨域级联污染，系统梳理各界面适用的最小权限与投影防御原语，并提出面向未来可信智能体的「构造即隔离（Isolation-by-Construction）」研究议程。

**与主题的关系**: 归属 [Agent/Harness-RSI](../) 方向 0a，为多智能体跨边界上下文隔离与共享记忆防毒化提供系统安全边界分类学。

## 对我们的用处

- 明确划分了 **Agent-Agent** 与 **Agent-Execution** 边界在防止提示注入、错误状态传染与越权工具调用中的独立作用，为多智能体父子投影契约与工作区/记忆分级隔离提供安全理论背书。

## BibTeX

```bibtex
@inproceedings{jing2026isolation,
  title={Isolation as a First-Class Principle for LLM-Agent System Safety: Concepts, Taxonomy, Challenges and Future Directions},
  author={Jing, Huihao and Hu, Wenbin and Chen, Shaojin and Shi, Haochen and Zhang, Sirui and Yang, Hanyu and Fan, Changxuan and Xie, Zhongwei and Luo, Hongyu and Chan, Wun Yu and Fan, Wei and Li, Haoran and Song, Yangqiu},
  booktitle={Findings of the Association for Computational Linguistics: EMNLP 2026},
  year={2026},
  doi={10.18653/2026.findings-emnlp.976},
  eprint={2607.12406},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
