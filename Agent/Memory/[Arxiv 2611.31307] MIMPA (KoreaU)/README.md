# MIMPA: When Successful Collaboration Becomes an Attack Surface: Insider Memory Poisoning in Multi-Agent Systems

- **论文**: When Successful Collaboration Becomes an Attack Surface: Insider Memory Poisoning in Multi-Agent Systems
- **作者**: Jihyung Ahn, Buru Chang
- **机构**: Korea University
- **发表**: arXiv 预印本（2026-11-22，28 页 19 图 9 表）
- **arXiv / DOI**: [arXiv:2611.31307](https://arxiv.org/abs/2611.31307)
- **代码**: [ahnji0520/MIMPA-code](https://github.com/ahnji0520/MIMPA-code)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.31307`，见 [zotero/README.md](../../../zotero/README.md)）

针对现代多智能体系统普遍借助共享协作记忆复用历史成功经验的问题，本文提出内部人记忆投毒攻击 **MIMPA（Multi-Agent Insider Memory Poisoning Attack）**：无需直接篡改底层存储权限，仅拥有普通协作参与权的恶意智能体可在早期任务中故意协助团队正确作答，同时借机把定向诱导载荷嵌入最终被判定为「成功协作记录」的共享记忆条目中；当后续任务检索复用这条高可信记录时，被污染经验便会系统性误导良性智能体走向错误答案。跨 3 项基准与 2 个底座的实验表明，MIMPA 即使在层次化图记忆管理与事后审计下依然保持高攻击成功率。

**与主题的关系**: 归属 [Agent/Memory](../) 方向 1「外置与架构记忆」，直接攻破了 [G-Memory](../%5BNeurIPS%202025%20Spotlight%5D%20G-Memory%20%28NUS-%E5%90%8C%E6%B5%8E-NTU%29%20%E2%9C%85/) 等默认「成功轨迹即良性经验」的共享图记忆前提假设。

## 对我们的用处

- 证明单纯以「任务最终成功」作为共享记忆准入依据仍可能被带毒局部轨迹持久污染，必须将共享记忆写入收敛为带验证隔离与来源作用域标记的原始可核验证据/负向断言。

## BibTeX

```bibtex
@article{ahn2026mimpa,
  title={When Successful Collaboration Becomes an Attack Surface: Insider Memory Poisoning in Multi-Agent Systems},
  author={Ahn, Jihyung and Chang, Buru},
  journal={arXiv preprint arXiv:2611.31307},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
