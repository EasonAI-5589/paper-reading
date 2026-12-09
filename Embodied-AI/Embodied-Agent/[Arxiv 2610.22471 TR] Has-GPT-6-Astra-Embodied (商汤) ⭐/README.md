# Has-GPT-6-Astra-Embodied: Has GPT-6-Astra Achieved Embodied Intelligence?

- **论文**: Has GPT-6-Astra Achieved Embodied Intelligence?
- **作者**: SenseNova、Joint Research Team、Zhongang Cai、Ziang Cao 等
- **机构**: SenseTime SenseNova 牵头的联合研究团队
- **发表**: 技术报告（TR）（2026-10-15）
- **arXiv / DOI**: [arXiv:2610.22471](https://arxiv.org/abs/2610.22471)
- **代码 / 项目页**: 暂未在 arXiv 摘要与首页披露代码链接
- **Zotero**: 待同步（Zotero 启动后 `zot.py add-arxiv 2610.22471`，见 [zotero/README.md](../../../zotero/README.md)）

商汤 SenseNova 牵头的联合研究报告（HF 133 赞），系统回答「GPT-6-Astra 是否已具备具身智能」。① 在 12 个代表性基准（桌面操作、人形、移动平台、灵巧手）上统一协议评测，允许从训练集演示做上下文学习（ICL）并大幅增加执行步数，Astra 表现空前；同时指出五个待解问题：ICL 的通用性、成本与执行时间、物理状态验证、不可逆失败的恢复、长程进度的保持。② 研究具身控制的 agentic harness：高层「System 2」推理器（Astra）与低层「System 1」控制器（如 π0.5）**闭环协作代价高但有效**。③ 在 8 种真机配置上部署，暴露出明显差距：ICL 需要的机器人演示采集昂贵；在物理约束下也无法用更长的执行时间换成功率。④ 展望下一代模型。RoboDojo 官方榜 `SenseNova-RoboRSI` 条目为 `57.1%`（第 9）。

**与主题的关系**: 比 [Astra-on-RoboDojo](../%5BArxiv%202609.24170%5D%20Astra-on-RoboDojo%20%28RoboDojo-%E6%B8%AF%E5%A4%A7-%E6%B8%85%E5%8D%8E%29/) 规模更大的互补评测；System 2 + System 1 闭环与 [Envisioning-Agentic-Robotics](../%5BArxiv%202611.18359%5D%20Envisioning-Agentic-Robotics%20%28Grid%20Robotics%29/) 同一框架。

## 对我们的用处

- **五个开放问题（物理状态验证、不可逆失败恢复等）**：可直接作为具身 Agent 研究的选题与评测维度来源。

## BibTeX

```bibtex
@article{sensenova2026hasgpt6astraembo,
  title={Has GPT-6-Astra Achieved Embodied Intelligence?},
  author={{SenseNova Joint Research Team} and Cai, Zhongang and Cao, Ziang and others},
  journal={arXiv preprint arXiv:2610.22471},
  year={2026}
}
```

> 当前仅完成基础收录，尚未进行分章节批读。
