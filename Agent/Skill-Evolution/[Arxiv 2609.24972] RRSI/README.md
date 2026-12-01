# RRSI: Regularized Recursive Self-Improvement of Agent Harnesses

- **论文**: RRSI: Regularized Recursive Self-Improvement of Agent Harnesses
- **作者**: Peng Xia, Rujun Han, Zifeng Wang, Yanfei Chen, Yufan Zhuang, Yoonho Lee, Chengsong Huang, Han Yu, Leshem Choshen, Tomas Pfister, Chen-Yu Lee, Hamid Palangi, Yinfei Yang, Huaxiu Yao
- **发表**: arXiv 预印本 (v1 2026-09-21，v3 2026-10-04，Google & Stanford 等)
- **arXiv / DOI**: [arXiv:2609.24972](https://arxiv.org/abs/2609.24972)
- **代码**: [google-research/rrsi](https://github.com/google-research/rrsi)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.24972`）

RRSI 系统剖析了「无约束 Agent Harness 自进化」的致命通病：在开发演化集上分数虚高，但一到分布外（OOD）测试集就坍缩，同时单题 Token 开销暴涨 2.4 倍。论文提出六项正则化约束——提案侧的余弦退火稀疏编辑预算（$L_0$）、全历史负证据账本、停滞期未探索组件预留，以及筛选侧的评测前泄漏审查、噪声地板 $\delta$、Token 成本自证规则（$L_2$）与无效组件剪枝（$L_1$），最终在砍掉 36.3% Token 的同时在所有 OOD 基准实现正迁移。

**与主题的关系**: 把 Agent/Skill 自进化从「盲目堆规则、过拟合开发集」拉回严谨泛化科学的关键方法论论文。

## 对我们的用处

- 其六项正则化（尤其是**历史负证据账本、噪声地板、Token 成本自证和无效组件剪枝**）可直接作为我们维护个人技能库与迭代 Agent Harness 的硬门禁。
- 对量化策略演化、评测脚手架优化等极易过拟合的场景，提供了现成的防过拟合与防复杂度膨胀检查清单。

## BibTeX

```bibtex
@article{xia2026rrsi,
  title={RRSI: Regularized Recursive Self-Improvement of Agent Harnesses},
  author={Xia, Peng and Han, Rujun and Wang, Zifeng and Chen, Yanfei and Zhuang, Yufan and Lee, Yoonho and Huang, Chengsong and Yu, Han and Choshen, Leshem and Pfister, Tomas and Lee, Chen-Yu and Palangi, Hamid and Yang, Yinfei and Yao, Huaxiu},
  journal={arXiv preprint arXiv:2609.24972},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
