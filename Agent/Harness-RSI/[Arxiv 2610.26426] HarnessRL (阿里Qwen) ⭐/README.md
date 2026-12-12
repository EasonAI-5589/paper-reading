# HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL

| 元信息 | |
|---|---|
| **标题** | HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL |
| **作者** | Xiaoqiang Wang, Ting-En Lin, Yuchuan Wu, Pinyi Zhang, Caixin Kang, Ling Li, Bingxue Qiu, Jieping Ye, Yongbin Li, Bang Liu |
| **发表** | arXiv 预印本（2026-10-19；Alibaba Tongyi ConvAI） |
| **arXiv** | [arXiv:2610.26426](https://arxiv.org/abs/2610.26426) |
| **代码 / 资源** | [Tongyi-ConvAI/HarnessRL](https://github.com/Tongyi-ConvAI/Qwen-Character/tree/main/HarnessRL) |
| **类型** | 训练期 Harness × RL 策略共演化 |
| **Zotero** | 待补录（见 [zotero/README.md](../../../zotero/README.md)） |

> 当前仅完成基础收录（2026-12-03 基于 arXiv 官方元数据与完整摘要核验整理，尚未精读全文与附录）。

## 一句话与核心机制

指出开放域 Rubric-RL 随着策略进化会出现两类奖励失效：**无区分度奖励（全低/全高塌缩）**与**伪奖励（高分不对应高质量）**，根源在于任务采样、探索指引和 Rubric 保持静态不变。**HarnessRL** 将训练期 Harness 抽象为三接口（任务采样、rollout 指引、Rubric 细则），由带训练记忆的 Evolver 归因故障接口，经 Proposer + Just-in-Time Critic（在当前冻结策略上实测有效才接收）闭环更新。在自建五域 `Rubric-Mix-10k` 上 4B/9B 均超最强基线 **`+2.8 ~ +3.1` 分**且**近乎腰斩到达最佳 checkpoint 的训练步数**。

## 对我们的用处

- **把 Harness 概念延伸到训练侧**：做开放域 Rubric-RL 时，把采样器、探索提示和评分细则本身变成受 Critic 门控的可演化对象，直接治奖励塌缩与 reward hacking。

## BibTeX

```bibtex
@article{wang2026harnessrl,
  title={HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL},
  author={Xiaoqiang Wang and Ting-En Lin and Yuchuan Wu and Pinyi Zhang and Caixin Kang and Ling Li and Bingxue Qiu and Jieping Ye and Yongbin Li and Bang Liu},
  journal={arXiv preprint arXiv:2610.26426},
  year={2026},
  url={https://arxiv.org/abs/2610.26426}
}
```
