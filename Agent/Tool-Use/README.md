# Agent Tool-Use（CUA、Browser 与 GUI+CLI 混合工具接口）

本目录收录 **Computer-Use Agent（CUA）、Browser Agent、GUI+CLI 混合动作空间、影子 API（Shadow API）发现与写边界事务控制** 的系统架构与算法论文（2026-12-05 由 `Agent/README.md` 预留位正式启用），聚焦回答三个工程问题：

1. **GUI vs CLI / API 怎么选**：什么时候像素屏幕点击已接近天花板，什么时候把功能封装成 CLI/Skill 或直调网站内部一等 API（Shadow API）更快更稳；
2. **混合动作空间怎么训、怎么跑**：如何让 Agent 在同一条长程轨迹里无缝协同 CLI/文件操作（高吞吐修改）与 GUI/浏览器（视觉检视与长尾交互），并通过可逆/不可逆投机调度把延迟和旗舰 Token 降下来；
3. **写边界如何防静默错误**：不做低效的“每步 VLM 截屏裁判”，而是在不可逆写提交点做确定性状态核验与固定视觉历史折叠。

> 具身版对照：把 CUA 经验迁到机器人上的 Robot-Use Agent、具身 Harness 与 CUA 即具身通才的论证见 [Embodied-AI/Embodied-Agent](../../Embodied-AI/Embodied-Agent/)。
>
> 跨子方向配套：通用混合/网页评测与脚手架审计见 [WebArena-Pro](../Evaluation-Benchmark/%5BNeurIPS%202026%5D%20WebArena-Pro%20%28Mila%29%20%E2%AD%90/)、[WeaveBench](../Evaluation-Benchmark/%5BArxiv%202606.09426%5D%20WeaveBench%20%28Microsoft%29%20%E2%AD%90/) 与 [GUI-Harness-Tax](../Evaluation-Benchmark/%5BArxiv%202611.36377%5D%20GUI-Harness-Tax%20%28%E4%B8%8A%E6%B5%B7AI%20Lab%29%20%E2%AD%90/)；移动端与极简终端运行时框架见 [PhoneHarness](../Harness-RSI/%5BArxiv%202606.14832%5D%20PhoneHarness%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) 与 [Freehand](../Harness-RSI/%5BArxiv%202612.02442%5D%20Freehand%20%28Microsoft%29%20%E2%AD%90/)。

## 已收录论文（8 篇）

| 论文 | 发表 / ID | 机构 | 核心机制与发现 | 状态 |
|---|---|---|---|---|
| ⭐ [GUI vs. CLI](./%5BArxiv%202606.24551%5D%20GUI-vs-CLI%20%28Yale%29%20%E2%AD%90/) | arXiv 2606.24551 (2026-06) | **Yale** 等 | 18 桌面应用 440 题同任务同验证器受控对照：纯 GUI 仅 `59.1%`，按瓶颈补齐 Skill 封装 CLI 可高出 `10+` 个点 | 基础收录 |
| ⭐ [Unbrowse (Shadow APIs)](./%5BArxiv%202604.00694%5D%20Unbrowse-Shadow-APIs%20%28NUS%29%20%E2%AD%90/) | arXiv 2604.00694 (2026-04) | **NUS** | 从浏览流量被动逆向发现第一方内部 API 并建共享路由图：本地缓存 → 共享路由 → 浏览器兜底，中位提速 **`5.4×`** | 基础收录 |
| ⭐ [CUAWright](./%5BArxiv%202610.04116%5D%20CUAWright%20%28Microsoft%29%20%E2%AD%90/) | arXiv 2610.04116 (2026-10) | OSU / **Microsoft Research** | ~3,000 行极简接口：**仅 `bash` 唯一动作 + 文件系统演进空间**，允许编码强模型自写 CLI/脚本操作数字环境 | 基础收录 |
| ⭐ [CUA-Universe](./%5BArxiv%202609.05374%5D%20CUA-Universe%20%28%E4%B8%8A%E4%BA%A4%29%20%E2%AD%90/) | arXiv 2609.05374 (2026-09) | **上交** (SJTU) | `App-Forge` + `Task-Weave` + `Path-Guide` 协同合成 GUI+CLI 混合训练轨，9B 模型兼得高成功率与步数腰斩 | 基础收录 |
| ⭐ [Qwen-CUA](./%5BArxiv%202608.02352%20TR%5D%20Qwen-CUA%20%28%E9%98%BF%E9%87%8CQwen%29%20%E2%AD%90/) | arXiv 2608.02352 (2026-08) | **Alibaba Qwen** | 397B-A17B MoE + `Max` 纯像素通用 CUA 底座；近 20 帧 + **固定块视觉历史折叠**保 Prompt Prefix 缓存 | 基础收录 |
| [CommitJIT](./%5BArxiv%202611.39728%5D%20CommitJIT/) | arXiv 2611.39728 (2026-11) | Independent (Richard Abrich) | 揭示「截图不等于应用状态」与每步 VLM 裁判假阳性陷阱：仅在外部状态**提交边界**做确定性核验与写后读回 | 基础收录 |
| [HybridSpec-CUA](./%5BArxiv%202612.00870%5D%20HybridSpec-CUA%20%28%E4%B8%8A%E4%BA%A4%29/) | arXiv 2612.00870 (2026-12) | **上交** (SJTU) | 按**是否不可逆**而非是否改状态划定大小模型投机审查边界：可逆动作弱模型连跑 GUI+CLI，大幅削减旗舰开销 | 基础收录 |
| [CUAnything](./%5BArxiv%202612.02927%5D%20CUAnything%20%28%E5%8C%97%E5%A4%A7%29/) | arXiv 2612.02927 (2026-12) | **PKU** | 将现成可编程工作流（600 AutomationBench + 246 OfficeQA）逆向渲染为同验证器 GUI：定量实证 **API `56.17%` vs GUI `9.17%`** | 基础收录 |
