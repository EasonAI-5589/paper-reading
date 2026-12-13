# MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework

- **论文**: MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework
- **作者**: Sirui Hong, Mingchen Zhuge, Jiaqi Chen, Xiawu Zheng, Yuheng Cheng, Ceyao Zhang, Jinlin Wang, Zili Wang, Steven Ka Shing Yau, Zijuan Lin, Liyang Zhou, Chenyu Ran, Lingfeng Xiao, Chenglin Wu, Jürgen Schmidhuber
- **机构**: DeepWisdom、KAUST、厦门大学、香港中文大学（深圳）、南京大学等
- **发表**: ICLR 2024 Oral（arXiv v1 提交于 2023-08-01，v6 更新于 2024-11-01）
- **arXiv / DOI**: [arXiv:2308.00352](https://arxiv.org/abs/2308.00352)
- **代码**: [geekan/MetaGPT](https://github.com/geekan/MetaGPT)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2308.00352`）

针对多智能体直接串联自然语言对话极易产生级联幻觉与逻辑不一致的问题，MetaGPT 将人类软件工程的标准化操作流程（Standardized Operating Procedures, SOPs）显式编码为多智能体元编程框架：把任务按软件公司流水线拆分为产品经理、架构师、项目经理、工程师与 QA 等固定角色，各角色不直接闲聊传播全量历史，而是基于严格结构化工件（需求文档、系统设计、接口规范、代码、测试用例）经由共享消息池发布–订阅交接，并在流水线内部结合可执行代码与单元测试反馈局部校验修正，为后续大量自动多智能体编排与静态工作流搜索研究奠定了经典手工 SOP 基线。

**与主题的关系**: 归属 [Agent/Multi-Agent](../README.md) 方向，代表早期「固定角色分工 + 结构化 SOP 工件流水线」的多智能体协同奠基范式。

## 对我们的用处

- 将非结构化自由聊天收敛为「带边界校验的结构化中间工件」是降低多智能体级联幻觉的重要工程原则，为父子上下文契约投影提供了经典直觉对照。
- 其固定角色与静态 SOP 流水线在面对动态复杂度、异构模型选型或跨任务长程演化时缺乏自适应路由与退出门控，是动态拓扑与闭环控制研究的基础对比标杆。

## BibTeX

```bibtex
@inproceedings{hong2024metagpt,
  title={MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework},
  author={Hong, Sirui and Zhuge, Mingchen and Chen, Jiaqi and Zheng, Xiawu and Cheng, Yuheng and Zhang, Ceyao and Wang, Jinlin and Wang, Zili and Yau, Steven Ka Shing and Lin, Zijuan and Zhou, Liyang and Ran, Chenyu and Xiao, Lingfeng and Wu, Chenglin and Schmidhuber, J{\"u}rgen},
  booktitle={The Twelfth International Conference on Learning Representations (ICLR)},
  year={2024},
  eprint={2308.00352},
  archivePrefix={arXiv}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
