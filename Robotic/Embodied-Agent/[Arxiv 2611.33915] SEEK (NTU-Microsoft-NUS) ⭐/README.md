# SEEK: Self-Evolution through Execution Knowledge for Agentic Robot Manipulation

- **论文**: SEEK: Self-Evolution through Execution Knowledge for Agentic Robot Manipulation
- **作者**: Zeyang Guan、Qihao Zhao、Rui Gong、Zhang Haitian 等
- **机构**: NTU / Microsoft Research / NUS
- **发表**: arXiv 预印本（2026-11-25）
- **arXiv / DOI**: [arXiv:2611.33915](https://arxiv.org/abs/2611.33915)
- **代码 / 项目页**: [https://zeyangguan.github.io/SEEK-Agentic-Robot-Manipulation/](https://zeyangguan.github.io/SEEK-Agentic-Robot-Manipulation/)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.33915`，见 [zotero/README.md](../../../zotero/README.md)）

NTU、微软研究院与 NUS 指出：多模态基础模型能在部署中根据反馈自适应，但学到的东西只留在上下文里，任务结束就丢，下次还会花同样时间、犯同样错误；而简单回放旧动作也不行，因为动作效果取决于当前条件。SEEK 同时保留两样东西：一是**自演化程序化策略（SEPP）**，把操作编码成可执行过程，每个动作都由当前观测决定；二是**持久的动作-效果库（PAEB）**，记录执行中测得的动作效果（包括失败尝试）。保留的过程适用时无需请求模型直接执行；遇到未覆盖的条件时，用库里的证据指导修订。RoboDojo 全部 42 个任务上，十次尝试积累的知识把平均分从 27.0 提到 54.4、成功率从 19.7% 提到 48.0%；34 个任务上用 GPT-6.2 Astra 五次尝试后达 80.1 分（同模型直接执行 49.6），模型请求减少 77.6%。

**与主题的关系**: 「跨尝试保留执行知识」的具身 RSI，与 [EmbodiedEvo](../%5BArxiv%202610.18867%5D%20EmbodiedEvo%20%28Einsia-%E6%B8%85%E5%8D%8E%29/)、[PyRUA-REAL](../%5BArxiv%202611.06768%5D%20PyRUA-REAL%20%28%E5%8C%97%E5%A4%A7%29/) 同类，Scholar Compass 榜单收录其 48.0%。

## 对我们的用处

- **程序化策略 + 动作-效果证据库**：经验既以代码形式复用、又以测量证据形式指导修订，可直接借鉴到 Skill 记忆的数据结构设计。

## BibTeX

```bibtex
@article{guan2026seek,
  title={SEEK: Self-Evolution through Execution Knowledge for Agentic Robot Manipulation},
  author={Guan, Zeyang and Zhao, Qihao and Gong, Rui and others},
  journal={arXiv preprint arXiv:2611.33915},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
