# RoboDojo: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies

- **论文**: RoboDojo: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies
- **作者**: Tianxing Chen、Yue Chen、Zixuan Li、Junyuan Tang 等
- **机构**: HKU MMLab / UC Berkeley / Tsinghua 等（RoboDojo team）
- **发表**: arXiv 预印本（2026-07-07）
- **arXiv / DOI**: [arXiv:2607.04434](https://arxiv.org/abs/2607.04434)
- **代码 / 项目页**: [https://github.com/RoboDojo-Benchmark/RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2607.04434`，见 [zotero/README.md](../../../zotero/README.md)）

港大 MMLab、UC Berkeley、清华等的统一仿真 + 真机基准：42 个仿真任务（Isaac Sim 异构并行）加 18 个真机任务。仿真端评测**泛化、记忆、精度、长程执行与开放词汇指令遵循**五个维度；真机端 `RoboDojo-RealEval` 提供远程云访问、标准化硬件、场景重置、评测协议和部署接口。配套的 `XPolicyLab` 让策略接入一次就能在仿真和真机上评测；首批接入 30 个策略并建立公开榜单（[robodojo-benchmark.com](http://robodojo-benchmark.com/)）。截至 2026-12-05，官方榜共 81 条，前列被 Agent 赛道的 RUA 占据（HexaShell 89.8%、Mibot-RUA 83.9%、BennuFork 80.1%、SOLVE 79.5%、ME_Brain_RSI 77.2%）；纯 VLA / WAM 最好的约 44%（Era0 43.8%），π0.5 只有 11.4%（官方站为前端渲染，数据经 Benchmark Almanac 转录）。

**与主题的关系**: 本目录的评测锚点，RUA 论文几乎都在上面报分；口径争议见 [RSIJudge-Criteria-Exposure](../%5BArxiv%202611.08318%5D%20RSIJudge-Criteria-Exposure%20%28%E5%8C%97%E5%A4%A7%29/) 与 [Astra-on-RoboDojo](../%5BArxiv%202609.24170%5D%20Astra-on-RoboDojo%20%28RoboDojo-%E6%B8%AF%E5%A4%A7-%E6%B8%85%E5%8D%8E%29/)。

## 对我们的用处

- **VLA / WAM 与 Agent、仿真与真机同榜比较**：我们的 VLA / 世界模型策略可以通过 XPolicyLab 接入，和 RUA 路线同榜比较；第一作者也是 RoboTwin 的作者，接口迁移成本低。

## BibTeX

```bibtex
@article{chen2026robodojo,
  title={RoboDojo: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies},
  author={Chen, Tianxing and Chen, Yue and Li, Zixuan and others},
  journal={arXiv preprint arXiv:2607.04434},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
