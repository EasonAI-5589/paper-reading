# ManualVLA: A Unified VLA Model for Chain-of-Thought Manual Generation and Robotic Manipulation

- **论文**: ManualVLA: A Unified VLA Model for Chain-of-Thought Manual Generation and Robotic Manipulation
- **作者**: Chenyang Gu、Jiaming Liu、Hao Chen、Runzhong Huang 等
- **机构**: PKU（张尚彤组）/ CUHK
- **发表**: arXiv 预印本（2025-12-01）
- **arXiv / DOI**: [arXiv:2512.02013](https://arxiv.org/abs/2512.02013)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2512.02013`，见 [zotero/README.md](../../../zotero/README.md)）

**ManualVLA**：面向需要明确目标状态的长程任务（如乐高拼装、物体重排），让 VLA 学会从「要什么结果」推出「怎么做」。基于 **Mixture-of-Transformers**，先由规划专家生成中间**说明书**（图像、位置提示和文字指令），再通过 **Manual Chain-of-Thought** 把说明书喂给动作专家：每一步说明书提供显式控制条件，其隐表示提供隐式引导，实现精确操作；并配套降低数据采集负担的方案。

**与主题的关系**: 「规划专家生成中间产物 → 动作专家执行」的 MoT 结构，与 [Agentic-WAM](../../Embodied-Agent/%5BArxiv%202610.30136%5D%20Agentic-WAM%20%28Berkeley-NVIDIA-UPenn%29%20%E2%AD%90/) 的代码专家一脉相承。

## 对我们的用处

- **中间产物（图 + 位置 + 文字）同时当显式条件和隐式引导**：设计 VLA 中间表示时的参考。

## BibTeX

```bibtex
@article{gu2025manualvla,
  title={ManualVLA: A Unified VLA Model for Chain-of-Thought Manual Generation and Robotic Manipulation},
  author={Gu, Chenyang and Liu, Jiaming and Chen, Hao and others},
  journal={arXiv preprint arXiv:2512.02013},
  year={2025}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
