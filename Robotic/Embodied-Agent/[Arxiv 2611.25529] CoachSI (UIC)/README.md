# CoachSI: Self-Improvement of Robot Policies with a Language Coach

- **论文**: CoachSI: Self-Improvement of Robot Policies with a Language Coach
- **作者**: Jiachen Tao、Gengyu Zhang、Haoxuan Wang、Bing Liu 等
- **机构**: University of Illinois Chicago
- **发表**: arXiv 预印本（2026-11-19）
- **arXiv / DOI**: [arXiv:2611.25529](https://arxiv.org/abs/2611.25529)
- **代码 / 项目页**: [https://tlxhlll.github.io/CoachSI/](https://tlxhlll.github.io/CoachSI/)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.25529`，见 [zotero/README.md](../../../zotero/README.md)）

UIC 发现：通用机器人策略能稳定执行原子技能，但把技能组合成长程任务时会失败；只靠策略自己的经验自改进也补不上，因为自采经验停留在自身分布里。作者认为策略缺的不是技能，而是**下一步**。CoachSI 让一个冻结的现成 VLM 用语言当教练：看着机器人，用策略原子指令的格式说出下一步，**从不输出动作**；成功的教练回合用原任务指令做事后重标注，再微调策略，之后策略独立部署。在 WAM 和 VLA 卡住的状态上，说出下一步让子目标完成率比不变的任务指令高 4.6 倍；微调后，未见场景长程任务的独立成功率从 47.4% 升到 59.3%，比用人类演示微调高 9.8 点、比同数据预算下用自采成功轨迹微调高 7.3 点；教练只看相机图像时也达 56.8%。整个过程动作主干冻结。

**与主题的关系**: 「大模型只出语言、不出动作」的自改进路线，与 [VLAs-as-Tools](../%5BArxiv%202605.13119%5D%20VLAs-as-Tools%20%28%E4%B8%8A%E4%BA%A4%29/) 的分层思想一致。

## 对我们的用处

- **VLM 教练只说下一步 + 事后重标注微调 VLA**：给 VLA 方向的长程任务提供一种不需要人类演示的数据增强方式。

## BibTeX

```bibtex
@article{tao2026coachsi,
  title={CoachSI: Self-Improvement of Robot Policies with a Language Coach},
  author={Tao, Jiachen and Zhang, Gengyu and Wang, Haoxuan and others},
  journal={arXiv preprint arXiv:2611.25529},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
