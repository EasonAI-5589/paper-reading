# GUI vs. CLI: Execution Bottlenecks in Screen-Only and Skill-Mediated Computer-Use Agents

- **论文**: GUI vs. CLI: Execution Bottlenecks in Screen-Only and Skill-Mediated Computer-Use Agents
- **作者**: Xiao Zhou, Siyue Zhang, Yilun Zhao, Jinbiao Wei 等（含 Arman Cohan, Chen Zhao）
- **机构**: Yale
- **发表**: arXiv 预印本（2026-06-22）
- **arXiv / DOI**: [arXiv:2606.24551](https://arxiv.org/abs/2606.24551)
- **代码**: 暂未在 arXiv 摘要披露代码链接（待核实）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.24551`，见 [zotero/README.md](../../../zotero/README.md)）

耶鲁等团队针对长期困扰 CUA 评估的「模态混杂」问题构建的首个受控执行层配对基准：在 18 个桌面应用、12 类工作流共 **440 道题**上，保持任务目标、初始状态与终态验证器完全一致，仅把动作空间限定为**纯屏幕 GUI** vs **基于 Skill 封装的 CLI**。受控实测显示：最强纯 GUI Agent 全通率为 **`59.1%`**，暂时领先原生 CLI Agent 的 **`48.2%`**；但只要根据验证器把缺口接口的 CLI Skill 补全，CLI 成功率直接暴涨至 **`69.3%`**！结论清晰拆解了两条路线的真实瓶颈：GUI 死在长程视觉接地不可靠，CLI 死在接口 Skill 覆盖度不足而非模型智力不够。

**与主题的关系**: 直接给出了「`cua-driver` / GUI 补长尾界面覆盖 + `opencli` / CLI 做高确定性主力执行」双模配合的受控量化依据，配合同目录的 [CUAWright](../%5BArxiv%202610.04116%5D%20CUAWright%20%28Microsoft%29%20%E2%AD%90/) 与 [CUA-Universe](../%5BArxiv%202609.05374%5D%20CUA-Universe%20%28%E4%B8%8A%E4%BA%A4%29%20%E2%AD%90/) 一起读。

## 对我们的用处

- **证实 CLI 输给 GUI 往往只是 Skill 覆盖缺口**：用验证器引导补齐高频应用 CLI/API 接口即可比纯点屏幕高出 10+ 个点，直接背书 `opencli` + `cua-driver` 的本地路线。

## BibTeX

```bibtex
@article{zhou2026guivscli,
  title={GUI vs. CLI: Execution Bottlenecks in Screen-Only and Skill-Mediated Computer-Use Agents},
  author={Zhou, Xiao and Zhang, Siyue and Zhao, Yilun and others},
  journal={arXiv preprint arXiv:2606.24551},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
