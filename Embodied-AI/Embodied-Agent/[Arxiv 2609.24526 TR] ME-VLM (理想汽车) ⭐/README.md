# ME-VLM: A Unified VLM for Embodied Cognition and Agent Coordination

- **论文**: ME-VLM: A Unified VLM for Embodied Cognition and Agent Coordination
- **作者**: Foundation Model、Li Auto Inc
- **机构**: Li Auto
- **发表**: 技术报告（TR）（2026-09-21）
- **arXiv / DOI**: [arXiv:2609.24526](https://arxiv.org/abs/2609.24526)
- **代码 / 项目页**: [https://github.com/MachEmbodied/ME-VLM](https://github.com/MachEmbodied/ME-VLM)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.24526`，见 [zotero/README.md](../../../zotero/README.md)）

理想汽车基座模型团队的统一 VLM（4B 与 35B-A3B 两档），把**具身认知**与**多模态 Agent 能力**合进一个模型：强调物理感知与时空推理，同时覆盖数字与物理环境中的规划、交互与结果评估。训练流程：具身能力注入 → 具身专家与多模态 Agent 专家**分别做 RL** → 多教师 on-policy 蒸馏合并。在具身与 Agent 基准、自动驾驶和具身导航上均有竞争力；4B 版经视觉 Token 压缩、W4A8 量化与软硬协同，在 M100 端侧把 prefill 延迟从 400 ms 降到 188 ms。

**与主题的关系**: 与同团队 [ME-Brain-1.0](../%5BArxiv%202609.24271%20TR%5D%20ME-Brain-1.0%20%28%E7%90%86%E6%83%B3%E6%B1%BD%E8%BD%A6%29%20%E2%AD%90/) 配套（ME-VLM 作认知核心）；「分别 RL 再多教师蒸馏」的配方与 [OmniBrain-0](../%5BArxiv%202610.36013%20TR%5D%20OmniBrain-0%20%28%E5%B0%8F%E7%B1%B3-%E6%BE%B3%E5%A4%A7-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) 同构。

## 对我们的用处

- **具身专家与数字 Agent 专家分开 RL、再蒸馏合一**：想让一个模型同时会 CUA 和具身任务时可直接参考；端侧视觉 Token 压缩部分可与 [Foundation-Models/Infra/Token-Compression](../../../Foundation-Models/Infra/Token-Compression/) 主题对读。

## BibTeX

```bibtex
@article{li2026mevlm,
  title={ME-VLM: A Unified VLM for Embodied Cognition and Agent Coordination},
  author={{Li Auto Foundation Model Team}},
  journal={arXiv preprint arXiv:2609.24526},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
