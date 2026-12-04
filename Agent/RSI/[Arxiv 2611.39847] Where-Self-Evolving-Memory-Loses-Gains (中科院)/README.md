# Where Self-Evolving Memory Systems Lose Their Gains: Failure Modes of the Evolution Loop

- **论文**: Where Self-Evolving Memory Systems Lose Their Gains: Failure Modes of the Evolution Loop
- **作者**: Bowen Fang, Xiaobin Wang, Tianshu Xiao, Kangning Zhang, Xiaoqing Zhang, Liang Wang, Xiaonan Shi, Junming Chen, Pengjun Xie
- **机构**: NLPR (CASIA) · UCAS · Zhongguancun Academy
- **发表**: arXiv 预印本（2026-11-29，52 页）
- **arXiv / DOI**: [arXiv:2611.39847](https://arxiv.org/abs/2611.39847)
- **代码**: 未见公开官方仓库
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.39847`）

针对自进化记忆系统「往往前期涨分、很快平台化停滞」的现象，作者在三个对话记忆基准上用独立于 Agent 的逐题证据检验演化闭环的三大隐含假设，拆出三种根本失效模式：① **评测反馈噪声大**——系统原封不动重测一次，错题集合也会变化，至少一半被接受的单步涨分其实落在重测波动之内；② **共享组件编辑引发串扰退化**——只改错题最多的阶段虽能抬分，但因组件被所有查询共享，无法抑制非目标题目的退化；③ **多轮修复不累积**——随轮次推进，真修复迅速跌回未改动系统的随机翻转水平，而退化却持续存在。作者据此给 MemPro 加上「已验证反馈、多轮定点修复与配对接受门禁」，使留出集再提约 3–5 分且大幅压低多次运行方差。

**与主题的关系**: 对记忆/Harness 自进化闭环「为何前期涨分后期打转」最系统的一篇实证诊断，与 `RRSI` 的噪声地板和 `GUARD` 的回归门控高度互证。

## 对我们的用处

- 直接提醒我们在做任何自进化或改 Skill/Harness 评测时：**单次跑分接受更新极危险**，必须做多次重跑置信度/噪声地板检验，并在逐题粒度同时盯住「修好数（repairs）」与「改坏数（regressions）」。

## BibTeX

```bibtex
@article{fang2026wherelosegains,
  title={Where Self-Evolving Memory Systems Lose Their Gains: Failure Modes of the Evolution Loop},
  author={Fang, Bowen and Wang, Xiaobin and Xiao, Tianshu and Zhang, Kangning and Zhang, Xiaoqing and Wang, Liang and Shi, Xiaonan and Chen, Junming and Xie, Pengjun},
  journal={arXiv preprint arXiv:2611.39847},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
