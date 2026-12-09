# When Skills Fail to Compose: Compatibility and Retention in Language Models

- **论文**: When Skills Fail to Compose: Compatibility and Retention in Language Models
- **作者**: Yan Lin, Zhongliang Guo, Jingyu Sun, Qiyan Zhao, Ruihong Zeng, Ying Chen, Zhengtao Yao, Yan Wen, Kunyu Peng, Yuxia Wang
- **机构**: Newcastle University 等
- **发表**: arXiv 预印本（2026-11-25）
- **arXiv / DOI**: [arXiv:2611.34398](https://arxiv.org/abs/2611.34398)
- **代码**: [YanLin-Quinne/SkillCompatibility](https://github.com/YanLin-Quinne/SkillCompatibility)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.34398`）

单项技能学会了不等于能组成可复用的技能库——任务熟练度并不自动提供可组合接口。本文研究冻结语言模型上独立学得的软提示技能（soft-prompt skills）：尽管单个技能准确率均可达到 90% 以上，但在单次调用中直接组合多个独立技能的平均准确率最高仅 7.6%（拆成带显式中间输出的两步调用则升至 88.2%–100%）；即便在训练好的搭档旁替换成另一个独立学得、单测 $\ge 90\%$ 的同功能技能块，组合准确率仍会从 98.0%/95.3% 暴跌至 12.7%/0.5%，且修补组合兼容性常会反过来损伤原技能保持率。

**与主题的关系**: 揭示了构建可演化技能库时常被忽视的第四维评测指标——**技能间可组合兼容性（Compatibility）与遗忘保持（Retention）**。

## 对我们的用处

- 无论文本型 Skill 还是参数化 Skill，都验证了「显式多步调用 + 清晰中间产物接口」远比把多技能硬塞进同一步隐式执行更稳健；评估技能进化不能只测单技能得分，必须测多技能同时挂载时的组合兼容性。

## BibTeX

```bibtex
@article{lin2026whenskillsfail,
  title={When Skills Fail to Compose: Compatibility and Retention in Language Models},
  author={Lin, Yan and Guo, Zhongliang and Sun, Jingyu and Zhao, Qiyan and Zeng, Ruihong and Chen, Ying and Yao, Zhengtao and Wen, Yan and Peng, Kunyu and Wang, Yuxia},
  journal={arXiv preprint arXiv:2611.34398},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
