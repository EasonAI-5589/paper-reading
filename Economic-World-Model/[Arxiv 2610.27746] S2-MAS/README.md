# S²-MAS: A Society-Scale Multi-Agent Simulation Framework with a 500-Million-Persona Resource

- **论文**: S$^2$-MAS: A Society-Scale Multi-Agent Simulation Framework with a 500-Million-Persona Resource
- **作者**: Yang Li, Yike Wang, Di Wan, Chujun He, Zongsi Xu, Yitao Yu, Shuai Zhong, Minghao Pan, Quanfeng Lu, Xiyu Chen, Sheng Zhong, Deng Binjie, Yichen Guo, Zhenwei Guo, Hou Jun, Kunhan Guo, Weihao Lin, Tuo Zhou, Hai Liu, Chenwei Wu, Jianyuan Zhong, Xilin Dai, Ye Luo
- **机构**: 多机构合作（含 Ye Luo 等）
- **发表**: arXiv 预印本（2026-10-20）
- **arXiv / DOI**: [arXiv:2610.27746](https://arxiv.org/abs/2610.27746)
- **代码**: [KataDavidXD/s2-mas](https://github.com/KataDavidXD/s2-mas)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.27746`）

面向全社会规模的经济多智能体仿真框架，融合 **5 亿合成家庭画像资源**、可训练决策策略、可复用金融场景与显式财务账本状态转移。经 293 万条消费金融样本训练后，轻量模型 `YN-mini`（MLX 实现）在留出消费金融选择上达 74.554% 准确率与 38.375% 宏平均 F1（较多数类基线提升 2.783 / 6.206 个百分点）；在购置融资仿真中，1,200 万家庭在双条件下完成 2,400 万次决策并在 **14 张 GPU 上用 3 小时 59 分钟**生成 2.88 亿条月度账本状态。另在 1,060 户回顾性实证中，`YN-master-9B` 将年消费 MAE 较完全理性基准降低 3.42%，并量化评测了年份标签与未来信息泄漏对决策的影响。

**与主题的关系**: 突破 LLM 社会/经济仿真“算力与人数天花板”的代表作，把「超大规模真实感人群 + 显式会计账本 + 训练型小模型决策策略」结合到千万级实跑规模。

## 对我们的用处

- 提供“显式账本状态机 + 专训小模型策略”的工程范式，解决调用大模型 API 跑万级以上经济体时成本与速度不可控的痛点。
- 论文中专门测量“年份标签与未来信息泄漏”对家庭经济决策影响的消融实验，可复用为 EWM 回顾性验证防泄漏模板。

## BibTeX

```bibtex
@article{li2026s2mas,
  title={S$^2$-MAS: A Society-Scale Multi-Agent Simulation Framework with a 500-Million-Persona Resource},
  author={Li, Yang and Wang, Yike and Wan, Di and He, Chujun and Xu, Zongsi and Yu, Yitao and Zhong, Shuai and Pan, Minghao and Lu, Quanfeng and Chen, Xiyu and others},
  journal={arXiv preprint arXiv:2610.27746},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
