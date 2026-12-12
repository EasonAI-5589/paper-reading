# CUA-Universe: A Scalable and Dynamic Environment for Hybrid GUI+CLI Agents

- **论文**: CUA-Universe: A Scalable and Dynamic Environment for Hybrid GUI+CLI Agents
- **作者**: Haoting Shi, Wenhao Wang, Weicheng Fang, Yaozhong Liang 等（含 Siheng Chen, Yanfeng Wang）
- **机构**: 上交
- **发表**: arXiv 预印本（2026-09-04）
- **arXiv / DOI**: [arXiv:2609.05374](https://arxiv.org/abs/2609.05374)
- **代码**: 暂未在 arXiv 摘要披露代码链接（上海交通大学）
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2609.05374`，见 [zotero/README.md](../../../zotero/README.md)）

上交团队针对混合 GUI+CLI 训练环境稀缺、Agent 不会协同使用双接口难题构建的环境与数据合成流水线 `CUA-Universe`：包含三部件：① `App-Forge` 自动发现、封装或生成真实桌面软件的 CLI 接口与可复现 VM 环境（扩展至 16 款软件）；② `Task-Weave` 基于种子文件可复用操作按难度合成混合任务；③ `Path-Steer` 将探索轨迹引导至「视觉看状态 + CLI 批处理」的最短互补混合路径并过滤收割。在其合成数据上训出的 **9B 模型**在 `OSWorld` 成功率暴涨 **`+16.8 pp` 同时步数 `-57%`、Token `-44%`**，`OSWorld-MCP` 提分 `+7.84`、步数 `-27%`。

**与主题的关系**: 在训练端解决混合 GUI+CLI 协调问题，直接对应评测基准 [WeaveBench](../../Evaluation-Benchmark/%5BArxiv%202606.09426%5D%20WeaveBench%20%28Microsoft%29%20%E2%AD%90/) 与运行框架 [PhoneHarness](../../Harness-RSI/%5BArxiv%202606.14832%5D%20PhoneHarness%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/)。

## 对我们的用处

- **视觉检验状态 + CLI 高吞吐修改的互补训练样本合成**：仅 9B 小模型靠混合路径引导即可兼得高成功率与腰斩级步数。

## BibTeX

```bibtex
@article{shi2026cuauniverse,
  title={CUA-Universe: A Scalable and Dynamic Environment for Hybrid GUI+CLI Agents},
  author={Shi, Haoting and Wang, Wenhao and Fang, Weicheng and others},
  journal={arXiv preprint arXiv:2609.05374},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
