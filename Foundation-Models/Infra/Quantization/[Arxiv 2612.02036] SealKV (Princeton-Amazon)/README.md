# SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference

- **论文地址**: https://arxiv.org/abs/2612.02036
- **代码 / 项目主页**: 暂未在论文首页披露代码链接（评测集成于 `vLLM` 自定义融合注意力解码内核）
- **发布日期 / 机构**: 2026-12，Princeton University / Amazon Annapurna Labs
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Quantization](../README.md) 中**将信息论高保真格型编码（Trellis-Coded Quantization, TCQ）与逐帧在线增量 KV-Cache 生长打通的 2–4 bit 免校准压缩内核方案**。

> [!NOTE]
> 当前为基础收录卡片：核心机制与论文主页/正文实测指标已核对原 PDF；如需按全套逐节批读模板深挖（含原文图件裁剪与红框精讲），可随时指定本文继续精读。

## 一句话定位

抓住「一旦完整 token 块收齐即可封存编码（Sealed Blocks）」这一洞见，将高保真 Trellis 量化与块均值消去平滑解耦出来而不阻碍实时增量解码，在 vLLM 上免校准实现 **2-bit 6.6× KV 压缩** 及 64K 上下文 **3.44×** 解码提速。

## 核心机制与主要结论

- **Sealed Blocks 封存块机制与 Block-Mean Subtraction**：不再等每个新 token 边生成边重跑昂贵的格型量化，只在写满固定大小块时「封存」运行短窗 Viterbi Trellis 量化并一次性剥离相邻 token 共享的通道级均值偏移，既免除了全量离线校准也维持最高保真。
- **核内在线反量化融合（Fused Dequant-Attention Kernel）**：在 Attention 算子计算注意力分数前直接在片上寄存器解出 KV，不先在 HBM 解压缩占空间，同时实现「真省显存 + 真提速解码」。
- **Qwen3 / GPT-OSS / 多轮 Agent 任务实测**：**无需离线校准**，在 `Qwen3-4B/8B/14B` 的 GPQA-D、AIME-25/26、HumanEval 与 32K NIAH 上 3–4 bit 几乎完全无损；**2-bit（K2V2）** 压减 KV 显存 **6.6×** 仅微降 0.37–3.81 pt 且跑赢包括 `NVFP4`/`SAW-INT4`/`KIVI`/`TurboQuant` 在内的所有低比特方法；`vLLM` 64K 场景下 `K4V4` / `K2V2` 相对 BF16 解码吞吐分别达 **2.81×** 和 **3.44×**（结果亦在 SWE-bench Verified 与 $\tau^2$-bench 多步 Agent 场景复现）。

## 对我们的用处

- 当前（2026-12）把「免校准、2–4 bit 极低失真、真正融合解码加速」三难三角首次同时解开的 KV-Cache 压缩方案，是长思维链与长周期多轮 Agent 高并发场景极值得深挖的技术路线。

## BibTeX

```bibtex
@article{yang2026sealkv,
  title={SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference},
  author={Yang, Lijie and Dao, Tri and Netravali, Ravi and Saha, Rajarshi and Bal{\i}n, Muhammed Fatih},
  journal={arXiv preprint arXiv:2612.02036},
  year={2026}
}
```
