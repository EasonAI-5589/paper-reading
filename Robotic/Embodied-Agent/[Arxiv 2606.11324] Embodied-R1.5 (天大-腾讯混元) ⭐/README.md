# Embodied-R1.5: Evolving Physical Intelligence via Embodied Foundation Models

- **论文**: Embodied-R1.5: Evolving Physical Intelligence via Embodied Foundation Models
- **作者**: Yifu Yuan、Yaoting Huang、Xianze Yao、Yutong Li 等
- **机构**: Tianjin University / Tencent Hunyuan
- **发表**: arXiv 预印本（2026-06-09）
- **arXiv / DOI**: [arXiv:2606.11324](https://arxiv.org/abs/2606.11324)
- **代码 / 项目页**: [https://github.com/pickxiguapi/Embodied-R1.5](https://github.com/pickxiguapi/Embodied-R1.5)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2606.11324`，见 [zotero/README.md](../../../zotero/README.md)）

天津大学与腾讯混元的统一具身基础模型（8B），在单一架构内整合具身认知、任务规划、纠错与指点（pointing）。三条自动数据管线构建超 15B tokens 的数据体系，配多任务均衡 RL 缓解异构任务冲突；提出 **Planner-Grounder-Corrector（PGC）闭环框架**，让单模型在长程任务中自主执行并自我纠错。24 个具身 VLM 基准中 16 个 SOTA，超过 Gemini-Robotics-ER-1.5 与 GPT-5.4；少量数据即可微调成 VLA，在 4 个主流操作基准上超过 π0.5。开源权重、数据、训练代码与评测框架 `EmbodiedEvalKit`。

**与主题的关系**: 开源的「具身大脑 + 自纠错闭环」，可当 [Gemini-Robotics-1.5](../%5BArxiv%202510.03342%20TR%5D%20Gemini-Robotics-1.5%20%28Google%20DeepMind%29%20%E2%AD%90/) 中 ER 1.5 的开源替身。

## 对我们的用处

- **PGC 规划-落地-纠错单模型闭环 + 开源 EmbodiedEvalKit**：可直接拿来做具身评测的开源 VLM 规划基线和评测工具。

## BibTeX

```bibtex
@article{yuan2026embodiedr15,
  title={Embodied-R1.5: Evolving Physical Intelligence via Embodied Foundation Models},
  author={Yuan, Yifu and Huang, Yaoting and Yao, Xianze and others},
  journal={arXiv preprint arXiv:2606.11324},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
