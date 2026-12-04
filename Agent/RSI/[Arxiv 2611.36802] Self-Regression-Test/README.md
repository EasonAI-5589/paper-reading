# Self-Regression-Test: Persistent Behavioral Contracts for Skill-Evolving Agents

- **论文**: Self-Regression-Test: Persistent Behavioral Contracts for Skill-Evolving Agents
- **作者**: Xinjian Yi, Rui Qian, Xutao Mao, Yingbo Zhou, Boxue Yang, Junming Liu, Jiulin Cai, Zhisheng Chen, Jingyu Sun, Yu Li, Yuhe Wu
- **机构**: Southeast University · Fudan University · CityUHK 等
- **发表**: arXiv 预印本（2026-11-27）
- **arXiv / DOI**: [arXiv:2611.36802](https://arxiv.org/abs/2611.36802)
- **代码**: 未见公开官方仓库
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2611.36802`）

Skill 自进化改写时，全局正则或回放很难精确保护具体被其他任务依赖的行为契约。Self-Regression-Test（SRT）为每个 Skill 配备一套版本化的「持久行为契约回归套件」：合成器把历史轨迹转为带严重度标签的结果、轨迹与负向断言，每次拟改写 Skill 前先在缓存输入上运行回归测试，再由控制器决定提交、有限修复或回滚，且定期刷新套件、不动模型权重与上游进化算子。在四种进化算子和三个基准上，SRT 以仅 0.8–1.5 分的适应代价换取 **+8.3 至 +11.4 分的留存准确率提升**，同预算对照与 2×2 消融证实「持久契约测试」显著优于每次临时重生成测试。

**与主题的关系**: 给 Skill 演化引入软件工程「契约驱动回归测试（Persistent Behavioral Contracts）」的典型方案，与 `RRSI` / `GUARD` 互补。

## 对我们的用处

- 「每个 Skill 维护带正向+负向断言的持久小回归集，改写前必跑门禁、不通过就有限修或回滚」可直接用于保护高频核心 Skill，防止为修新 case 悄悄弄坏老用例。

## BibTeX

```bibtex
@article{yi2026selfregressiontest,
  title={Self-Regression-Test: Persistent Behavioral Contracts for Skill-Evolving Agents},
  author={Yi, Xinjian and Qian, Rui and Mao, Xutao and Zhou, Yingbo and Yang, Boxue and Liu, Junming and Cai, Jiulin and Chen, Zhisheng and Sun, Jingyu and Li, Yu and Wu, Yuhe},
  journal={arXiv preprint arXiv:2611.36802},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
