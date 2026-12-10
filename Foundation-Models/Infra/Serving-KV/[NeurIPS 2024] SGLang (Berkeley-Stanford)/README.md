# SGLang: Efficient Execution of Structured Language Model Programs

- **论文地址**: https://arxiv.org/abs/2312.07104
- **代码 / 项目主页**: [GitHub (`sgl-project/sglang`)](https://github.com/sgl-project/sglang)
- **发布日期 / 机构**: 2023-12（NeurIPS 2024），Stanford University / UC Berkeley / Shanghai Jiao Tong University / Texas A&M University
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Serving-KV](../README.md) 的**前端原语 + RadixAttention KV 复用奠基系统**，后续 [TideCache](../%5BArxiv%202611.26619%5D%20TideCache%20%28MIT-ETH-UCSD%29/)、[Evolving-Infra](../%5BArxiv%202611.12304%5D%20Evolving-Infra%20%28GIT-UIUC-Berkeley-MIT%29%20%E2%9C%85/)、[Prorsa](../../Training-RL-Infra/%5BArxiv%202610.16592%5D%20Prorsa%20%28%E5%8C%97%E5%A4%A7-%E5%B0%8F%E7%B1%B3%29/) 等均构建于其之上。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

围绕「多调用、分支控制流与结构化输出（LM Programs）」软硬协同设计前端 DSL 与运行时，以基数树自动化全局 KV-Cache 复用（RadixAttention）与压缩有限状态机显著抬升吞吐。

## 核心机制与主要结论

- **RadixAttention 全局前缀树复用**：将 KV-Cache 按基数树维护在 GPU 与主机缓存中，LRU 淘汰优先保留共享度低的叶子，无缝加速多轮对话、few-shot、树搜索与并行采样。
- **Compressed FSM（跳跃解码）**：将正则/JSON Schema 状态机压缩并前瞻单路径字符，一次前向跳过多个确定性 token，加速受约束结构化输出。
- **前端编译/解释原语 + 实测收益**：在 Llama-2 7B–70B、Mixtral 与 LLaVA 图像/视频多模态负载（AWS A10G / A100）上，面向 Agent 控制、逻辑推理、RAG 与 JSON 提取最高取得 **6.4×** 吞吐提升。

## 对我们的用处

- 理解多轮 Agent 上下文前缀树管理（KV Reuse）、结构化工具调用输出加速及推理运行时调度架构的基础参考文献。

## BibTeX

```bibtex
@inproceedings{zheng2024sglang,
  title={SGLang: Efficient Execution of Structured Language Model Programs},
  author={Zheng, Lianmin and Yin, Liangsheng and Xie, Zhiqiang and Sun, Chuyue and Huang, Jeff and Yu, Cody Hao Yu and Cao, Shiyi and Kozyrakis, Christos and Stoica, Ion and Gonzalez, Joseph E. and Barrett, Clark and Sheng, Ying},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2024},
  eprint={2312.07104},
  archivePrefix={arXiv}
}
```
