# Demystifying the Autoresearch Harness: How Context and Skills Shape Self-Evolving Agents

- **论文**: Demystifying the Autoresearch Harness: How Context and Skills Shape Self-Evolving Agents
- **作者**: Kelvin Kiu-Wai Tam, Newt Hue-Nam K. Nguyen, Tianshi Zheng, Yunxiang Mo, Weihan Li, Zhongwei Xie, Chiu Yeung Tang, Jui-Yu Ho, Yangqiu Song, Ginny Y. Wong, Simon See
- **机构**: HKUST、University of Tokyo、NTU、NVIDIA AI Technology Center
- **发表**: arXiv 预印本（2026-11-20）
- **arXiv / DOI**: [arXiv:2611.28244](https://arxiv.org/abs/2611.28244)
- **代码**: 未见公开官方仓库
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.28244`）

现有科研自进化 Agent（Autoresearch Agents）常把多种 Harness 机制捆绑在一起，难以分清究竟哪个组件在起作用。本文在统一框架下横跨 MLE-Bench 与 KernelBench 及三款模型，沿「上下文管理（历史实验保留方式）」与「技能管理（经验如何存储与复用）」两个正交维度做严格控制变量消融。两项核心反直觉发现：① 保留可逐条独立检索的过去尝试记录显著优于维护滚动摘要，其中 **Context Folding** 在全 6 组设置均最优（最高超基线 +19.2%）；② 在技能管理中，**选择性删除长期未使用的教训（Skill Deletion）**平均表现优于把教训合并整理或升级为常驻规则。据此组合出的 `MLEvolver` 在同等推理预算下显著击败 AIDE 与 OpenEvolve（MLE-Bench Lite 奖牌率 72.7%，KernelBench Level 3 达 94% $\mathrm{fast}_1$）。

**与主题的关系**: 针对长程自主科研 Agent 的 Harness 控制变量拆解实证，直接冲击「经验库只增不删 / 滚动摘要够用」两个常见直觉。

## 对我们的用处

- 明确给出了「保留独立可访尝试记录 + Context Folding」优于「滚动压缩摘要」的实证依据。
- 验证了 **Skill Deletion（定期淘汰长期无人触发的陈旧经验/规则）**比一味汇总合并更有效，可直接用来指导技能库与记忆库的周期性剪枝。

## BibTeX

```bibtex
@article{tam2026demystifying,
  title={Demystifying the Autoresearch Harness: How Context and Skills Shape Self-Evolving Agents},
  author={Tam, Kelvin Kiu-Wai and Nguyen, Newt Hue-Nam K. and Zheng, Tianshi and Mo, Yunxiang and Li, Weihan and Xie, Zhongwei and Tang, Chiu Yeung and Ho, Jui-Yu and Song, Yangqiu and Wong, Ginny Y. and See, Simon},
  journal={arXiv preprint arXiv:2611.28244},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
