# OpenRUA: Robot-Use Agents Are Zero-Shot Visuomotor Policies

- **论文**: OpenRUA: Robot-Use Agents Are Zero-Shot Visuomotor Policies
- **作者**: Zhaoyang Chu、Earl T. Barr、Claire Le Goues、Peter O'Hearn 等
- **机构**: UCL / CMU
- **发表**: arXiv 预印本（2026-10-01）
- **arXiv / DOI**: [arXiv:2610.02459](https://arxiv.org/abs/2610.02459)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.02459`，见 [zotero/README.md](../../../zotero/README.md)）

UCL 与 CMU 的「零抽象」RUA Harness：不给编码 Agent 定制工作流和专用接口，只给它**终端访问机器人原生软件接口 ROS 2** 的权限。采用极简的「工作区即 Harness」设计，只提供 ROS 2 文档和基础工具，让编码 Agent 自己组织工作；在这个工作区里，感知被改写成文件 I/O，操作被改写成编程。用 Claude Code（Claude Opus 5）在 CaP-Bench 上成功率 `99.0%`、LIBERO-PRO 上 `87.0%`，说明现成的编码 Agent 不需要定制原语，就能通过机器人原生接口充当零样本视觉运动策略。

**与主题的关系**: 「Harness 越薄越好」的极端版本，可与 [HexaShell](../%5BArxiv%202610.23479%5D%20HexaShell%20%28HexaFuture%29%20%E2%AD%90/)（薄 Harness + 自写工具）、[Auriga](../%5BArxiv%202611.01112%20TR%5D%20Auriga/)（厚 Harness + 安全闸门）对照。

## 对我们的用处

- **直接给编码 Agent 开放 ROS 2 终端 + 文档**：我们用 Claude Code / Codex 做真机实验时，可以先试这种零定制方案作为基线。

## BibTeX

```bibtex
@article{chu2026openrua,
  title={OpenRUA: Robot-Use Agents Are Zero-Shot Visuomotor Policies},
  author={Chu, Zhaoyang and Barr, Earl T. and Goues, Claire Le and others},
  journal={arXiv preprint arXiv:2610.02459},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
