# CL-bench: A Benchmark for Context Learning

- **论文**: CL-bench: A Benchmark for Context Learning
- **作者**: Shihan Dou, Ming Zhang, Zhangyue Yin, Chenhao Huang, Yujiong Shen, Junzhe Wang, Jiayi Chen, Yuchen Ni, Junjie Ye, Cheng Zhang, Huaibing Xie, Jianglu Hu, Shaolei Wang, Weichao Wang, Yanling Xiao, Yiting Liu, Zenan Xu, Zhen Guo, Pluto Zhou, Tao Gui, Zuxuan Wu, Xipeng Qiu, Qi Zhang, Xuanjing Huang, Yu-Gang Jiang, Di Wang, Shunyu Yao（共 27 人）
- **机构**: Tencent Hunyuan × 复旦大学 NLP（姚顺雨参与）
- **发表**: arXiv 预印本（2026-02-03，78 页 17 图）
- **arXiv / DOI**: [arXiv:2602.03587](https://arxiv.org/abs/2602.03587)
- **姊妹扩展工作**: `CL-bench Life: Can Language Models Learn from Real-Life Context?`（[arXiv:2604.27043](https://arxiv.org/abs/2604.27043)，2026-04-29，50 页 11 图，Shihan Dou / Shunyu Yao 等 38 人）
- **代码 / 数据**: [Tencent-Hunyuan/CL-bench](https://github.com/Tencent-Hunyuan/CL-bench)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2602.03587`，见 [zotero/README.md](../../../zotero/README.md)）

现有语言模型擅长依靠预训练记住的通用知识直接推理，但在真实复杂场景中，模型必须在当场**阅读上下文、从上下文中现学此前预训练完全未见过的新知识、新规则体系、复杂流程或经验规律，并立即运用它们解决任务**——作者将这一人类天生具备却被现有长上下文检索/ICL 基准忽略的关键能力界定为 **Context Learning**。为此，腾讯混元与复旦团队由领域专家人工打造 **CL-bench**，涵盖 **500 个复杂上下文、1,899 道任务与 31,607 条细粒度验证 Rubric**，确保求解所需全部新知识严格封装在对应上下文内部而无法靠背题混过。评测 10 个前沿大模型的结果触目惊心：平均任务解出率仅 **17.2%**，即便是榜单最高的 `GPT-5.1` 也仅解决 **23.7%**。

### 姊妹续作：CL-bench Life（arXiv:2604.27043）

面向 `OpenClaw` 等日常个人助手需要处理杂乱多方群聊、个人归档与碎片化行为记录的场景，同一核心团队进一步发布全人工构造的 **CL-bench Life**（405 个上下文—任务对、5,348 条验证 Rubric）。在杂乱生活上下文上评测 10 个前沿模型，表现进一步骤降：**平均解决率仅 13.8%**，榜首模型也仅有 **19.3%**，凸显前沿大模型在非结构化日常实时上下文学习上的巨大短板。

**与主题的关系**: 在 [Foundation-Models/Evaluation](../) 中衡量**纯底座模型的预训练外新规则即时内化（Context Learning）**能力，与 [Agent/Evaluation-Benchmark](../../../Agent/Evaluation-Benchmark/) 中测长指令条件遵循的 [AGENTIF](../../../Agent/Evaluation-Benchmark/%5BNeurIPS%202025%20Spotlight%5D%20AgentIF%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/) 及测技能注入净收益的 [SkillsBench](../../../Agent/Evaluation-Benchmark/%5BNeurIPS%202026%5D%20SkillsBench%20%28Berkeley-Stanford-CMU%29%20%E2%AD%90/) 形成「上下文学习 × 规则遵循 × 技能复用」三层联动坐标系。

## 对我们的用处

- **评估智能体真正“看懂并照新文档规则执行”的上限**：无论外挂多漂亮的 `SKILL.md` 或上下文规则，前沿模型仅凭原生 Context Learning 远非万无一失（~14%–24% 解出率），因此关键业务契约不能只靠塞长文规则，必须配示例与运行时硬校验。
- **反污染评估设计借鉴**：评测特定领域推理或自建规则集时，务必构造「规则完全封闭在输入上下文内、预训练未见」的 Rubric 校验集，剥离底座参数记忆干扰。

## BibTeX

```bibtex
@article{dou2026clbench,
  title={CL-bench: A Benchmark for Context Learning},
  author={Dou, Shihan and Zhang, Ming and Yin, Zhangyue and Huang, Chenhao and Shen, Yujiong and Wang, Junzhe and Chen, Jiayi and Ni, Yuchen and Ye, Junjie and Zhang, Cheng and Xie, Huaibing and Hu, Jianglu and Wang, Shaolei and Wang, Weichao and Xiao, Yanling and Liu, Yiting and Xu, Zenan and Guo, Zhen and Zhou, Pluto and Gui, Tao and Wu, Zuxuan and Qiu, Xipeng and Zhang, Qi and Huang, Xuanjing and Jiang, Yu-Gang and Wang, Di and Yao, Shunyu},
  journal={arXiv preprint arXiv:2602.03587},
  year={2026}
}

@article{dou2026clbenchlife,
  title={CL-bench Life: Can Language Models Learn from Real-Life Context?},
  author={Dou, Shihan and Shen, Yujiong and Huang, Chenhao and Ye, Junjie and Chen, Jiayi and Wang, Junzhe and He, Qianyu and Liu, Shichun and Lv, Changze and Lin, Jiahang and Zhang, Jiazheng and Zhang, Ming and Liu, Shaofan and Ji, Tao and Yin, Zhangyue and Zhang, Cheng and Xie, Huaibing and Hu, Jianglu and Deng, Jingcheng and Li, Lincheng and Hu, Minda and Wang, Shaolei and Zhao, Syrus and Wang, Weichao and Lei, Yan and Liu, Yang and Xiao, Yanling and Liu, Yiting and Xu, Zenan and Guo, Zhen and Zhao, Ziliang and Zhou, Pluto and Gui, Tao and Zhang, Qi and Huang, Xuanjing and Jiang, Yu-Gang and Wang, Di and Yao, Shunyu},
  journal={arXiv preprint arXiv:2604.27043},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
