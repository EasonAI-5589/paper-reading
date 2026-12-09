# Embodied-AI 主线地图（具身智能与机器人控制）

`Embodied-AI`（2026-12-10 由 `Robotic/` 重命名）是本仓库三大主线之一，与底层的 [Foundation-Models](../Foundation-Models/)（含物理世界模型与视频生成底座）和数字环境 [Agent](../Agent/) 并列，集中收录 **具身 VLA（Vision-Language-Action）、物理世界模型（World Models）、实时动作分块推理加速（Real-Time Chunking）与具身 Agent（底座、Harness、RSI 与评测）** 相关论文。

## 子方向

| 子方向 | 收什么 | 说明 |
|---|---|---|
| [VLA-WM](./VLA-WM/) | 具身 VLA 策略模型、视频/隐空间物理世界模型、具身过程奖励与 RL 训推协同 | 涵盖 RoboBrain、π0/0.5/0.6-MEM、Cosmos-Policy、Ctrl-World、VLAW、WoVR、Fast-WAM、LeWorldModel、Motus、RLinf、Xiaomi-Robotics-1、Meituan-Robotics-0、Gemini Veo 策略评测、刘卓洋 / 北大 HMI 组 VLA 与世界建模线、SuperMimic 可微世界模型人形控制系列等 |
| [VLA-RTC](./VLA-RTC/) | VLA 实时异步推理与 Action Chunking 延迟校正 | 涵盖 RTC、Training-time RTC、VLASH、A2C2 |
| [Embodied-Agent](./Embodied-Agent/) | 具身 Agent 底座 / 具身大脑、具身 Harness 与 Robot-Use Agent、具身 RSI、具身工具调用与造数、具身 Agent 评测与综述 | 涵盖 Gemini Robotics 1.5、Robix、Hy-Embodied、RynnBrain 1.1、OmniBrain-0、ME-Brain、Embo-Harness、HexaShell、PyRUA 系列、ENPIRE、RAX、RoboDojo 等（2026-12-06 新建） |

## 1. VLA & World Model（37 篇）

| 论文 | 发表 | 机构 | 方法特点 |
|---|---|---|---|
| [RoboBrain](./VLA-WM/%5BCVPR%202025%5D%20RoboBrain%20%28%E5%8C%97%E5%A4%A7-%E6%99%BA%E6%BA%90%29%20%E2%9C%85/) | CVPR 2025 | PKU / BAAI | LLaVA + A-LoRA/T-LoRA，ShareRobot 数据集 |
| [RoboBrain 2.0](./VLA-WM/%5BArxiv%202507.02029%5D%20RoboBrain-2.0%20%28%E5%8C%97%E5%A4%A7-%E6%99%BA%E6%BA%90%29%20%E2%9C%85/) | arXiv 2507.02029 | PKU / BAAI | Qwen2.5-VL base，统一空间 + 时间推理 |
| [RoboBrain 2.5](./VLA-WM/%5BArxiv%202601.14352%5D%20RoboBrain-2.5%20%28%E5%8C%97%E5%A4%A7-%E6%99%BA%E6%BA%90%29%20%E2%9C%85/) | arXiv 2601.14352 | PKU / BAAI | 精确 3D 空间推理 + 密集时间价值估计 |
| ⭐ [π0](./VLA-WM/%5BCoRL%202025%5D%20pi0%20%28PI%29%20%E2%9C%85%E2%AD%90/) | CoRL 2025 | **Physical Intelligence (PI)** | Flow matching policy |
| ⭐ [π0.5](./VLA-WM/%5BCoRL%202025%20Oral%5D%20pi0.5%20%28PI%29%20%E2%9C%85%E2%AD%90/) | CoRL 2025 Oral | **Physical Intelligence (PI)** | VLM-based robot policy |
| ⭐ [π0.6-RECAP](./VLA-WM/%5BICLR%202026%5D%20Pi0.6-RECAP%20%28PI%29%20%E2%9C%85%E2%AD%90/) | ICLR 2026 | **Physical Intelligence (PI)** | CoT reasoning robot policy |
| ⭐ [π0.6-MEM](./VLA-WM/%5BPI%202026%5D%20MEM%20%28PI-Stanford-Berkeley-MIT%29%20%E2%9C%85%E2%AD%90/) | PI 2026-03 | **Physical Intelligence (PI)** / **Stanford** / **UC Berkeley** / **MIT** | **多尺度具身记忆** - 短时视频记忆（ViT 空时注意力）+ 长时语言记忆，支持 15 分钟长任务 |
| ⭐ [Cosmos Policy](./VLA-WM/%5BArxiv%202601.16163%5D%20Cosmos-Policy%20%28NVIDIA-Stanford%29%20%E2%9C%85%E2%AD%90/) | arXiv 2601.16163 | NVIDIA / **Stanford** | **Video Model → Policy**，Latent Frame Injection，零架构修改，LIBERO 98.5% / ALOHA 93.6% |
| ⭐ [Ctrl-World](./VLA-WM/%5BICLR%202026%5D%20Ctrl-World%20%28Stanford-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85%E2%AD%90/) | ICLR 2026 (`2510.10125`) | **Stanford** / 清华大学 | 面向机器人操作的可控生成式世界模型 |
| ⭐ [VLAW（联合提升）](./VLA-WM/%5BarXiv%202602.12063%5D%20Iterative%20Co-Improvement%20of%20VLA%20Policy%20and%20World%20Model%20%28Stanford-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85%E2%AD%90/) | arXiv 2602.12063 | **Stanford** / 清华大学 | 迭代修正世界模型过度乐观偏差 + 合成数据提升 VLA，DROID 5 任务 +39.2% |
| ⭐ [VLAW（版本备份）](./VLA-WM/%5BarXiv%202026%5D%20VLAW%20%28Stanford-%E6%B8%85%E5%8D%8E%29%20%E2%9C%85%E2%AD%90/) | arXiv 2602.12063 | **Stanford** / 清华大学 | 同作精读笔记入口（Iterative Co-Improvement of VLA Policy and World Model） |
| [WoVR](./VLA-WM/%5BarXiv%202602.13977%5D%20WoVR%20World%20Models%20as%20Reliable%20Simulators%20for%20VLA%20RL%20%28%E6%B8%85%E5%8D%8E-%E4%B8%AD%E7%A7%91%E9%99%A2%29%20%E2%9C%85/) | arXiv 2602.13977 | 清华大学 / 中科院自动化所 / 无问芯穹 | Hallucination-aware RL 框架：KIR + PACE + Wan 5B World Model，LIBERO +29.3pp |
| ⭐ [Robo-Dopamine](./VLA-WM/%5BCVPR%202026%5D%20Robo-Dopamine%20%28%E5%8C%97%E5%A4%A7-%E6%99%BA%E6%BA%90%29%20%E2%9C%85%E2%AD%90/) | CVPR 2026 | PKU / BAAI / USyd / CAS | **通用过程奖励模型 GRM** - hop-based 相对进度 + 多视角融合 + PBRS shaping |
| ⭐ [RLinf](./VLA-WM/%5BarXiv%202509.15965%5D%20RLinf%20%28%E6%B8%85%E5%8D%8E-%E5%8C%97%E5%A4%A7-Berkeley%29%20%E2%9C%85%E2%AD%90/) | arXiv 2509.15965 | 清华 / 无问芯穹 / PKU / **UC Berkeley** | **RL 训练系统** - M2Flow 宏微流变换，Embodied RL 2.43× 加速，LIBERO 97.83% SR |
| ⭐ [Motus](./VLA-WM/%5BArxiv%202512.13030%5D%20Motus%20%28%E6%B8%85%E5%8D%8E-%E5%8C%97%E5%A4%A7%29%20%E2%9C%85%E2%AD%90/) | arXiv 2512.13030 | 清华大学 / PKU / 地平线 | **统一 Latent Action World Model** - MoT 三专家共享注意力，光流 latent action 跨本体 |
| [Action-Sketcher](./VLA-WM/%5BArxiv%202601.01618%5D%20Action-Sketcher%20%28%E5%8C%97%E5%A4%A7-%E6%99%BA%E6%BA%90%29%20%E2%9C%85/) | arXiv 2601.01618 | PKU / BAAI / USyd / CAS | 以视觉草图（Visual Sketches）衔接长程操作推理与动作执行 |
| [LaST0](./VLA-WM/%5BarXiv%202601.05248%5D%20LaST0%20%28%E5%8C%97%E5%A4%A7-%E5%8C%97%E8%88%AA-%E6%B8%AF%E4%B8%AD%E6%96%87%29%20%E2%9C%85/) | ICML 2026 (`2601.05248`) | PKU / 北航 / CUHK | 面向机器人 VLA 的隐空间时空思维链（Latent Spatio-Temporal CoT） |
| [Fast-WAM](./VLA-WM/%5BArxiv%202603.16666%5D%20Fast-WAM%20%28%E6%B8%85%E5%8D%8E%29%20%E2%9C%85/) | arXiv 2603.16666 | 清华 IIIS / 星海图 | 审视 World Action Models 推理时是否必须显式想象未来视频 |
| [LeWorldModel](./VLA-WM/%5BArxiv%202603.19312%5D%20LeWorldModel%20%28Mila-NYU%29%20%E2%9C%85/) | arXiv 2603.19312 | Mila / NYU（Yann LeCun 等） | 从像素稳定端到端训练的 JEPA 世界模型 |
| ⭐ [Xiaomi Robotics 1](./VLA-WM/%5BArxiv%202607.15330%20TR%5D%20Xiaomi-Robotics-1%20%28%E5%B0%8F%E7%B1%B3%29%20%E2%AD%90/) | arXiv 2607.15330 TR | **Xiaomi** | **10 万小时 UMI 真实轨迹预训练** + 场景状态转移自动语言标注，RoboCasa365 57.6% / RoboDojo 20.07 分（基础收录） |
| ⭐ [Meituan Robotics 0](./VLA-WM/%5BArxiv%202611.08577%20TR%5D%20Meituan-Robotics-0%20%28%E7%BE%8E%E5%9B%A2%29%20%E2%AD%90/) | arXiv 2611.08577 TR | **Meituan** | **VLA + 事件驱动 Agent**，Rollback 正负监督 CFG-DAgger、异步动作块合并，RoboTwin 2.0 93.6%（基础收录） |
| ⭐ [Gemini Veo Policy Eval](./VLA-WM/%5BArxiv%202512.10675%20TR%5D%20Gemini-Veo-Policy-Eval%20%28Google%20DeepMind%29%20%E2%AD%90/) | arXiv 2512.10675 TR | **Google DeepMind** | **Veo 视频模型当策略评测器**：常规 / OOD / 安全红队全谱评测，1,600+ 次真机校验（基础收录） |

**1b. 刘卓洋（Zhuoyang Liu）/ 北大 HMI 组的 VLA 与世界建模线（7 篇）**：同组已精读 [LaST0](./VLA-WM/%5BarXiv%202601.05248%5D%20LaST0%20%28%E5%8C%97%E5%A4%A7-%E5%8C%97%E8%88%AA-%E6%B8%AF%E4%B8%AD%E6%96%87%29%20%E2%9C%85/)；其「代码 + 视频 + 动作」三流的 Agentic World Action Model（AW-0）收在 Embodied-Agent。

| 论文 | 发表 | 机构 | 看点 |
|---|---|---|---|
| [MLA](./VLA-WM/%5BArxiv%202509.26642%5D%20MLA%20%28%E5%8C%97%E5%A4%A7-%E5%8C%97%E4%BA%AC%E4%BA%BA%E5%BD%A2%29/) | arXiv 2509.26642 | PKU（张尚彤组）/ 北京人形机器人创新中心 / CUHK（一作刘卓洋） | 用「预测未来多感官目标」当后训练信号（基础收录） |
| ⭐ [Physical-Words](./VLA-WM/%5BArxiv%202610.26854%5D%20Physical-Words%20%28NVIDIA-%E5%8C%97%E5%A4%A7-Berkeley%29%20%E2%AD%90/) | arXiv 2610.26854 | NVIDIA / PKU / UC Berkeley（Jiaming Liu 一作，刘卓洋、Dantong Niu 为作者） | 用动作动词给隐空间未来预测加语义锚点（基础收录） |
| [Lift3D-VLA](./VLA-WM/%5BArxiv%202607.06564%5D%20Lift3D-VLA%20%28%E5%8C%97%E5%A4%A7%29/) | arXiv 2607.06564 | PKU（张尚彤组）/ CUHK | 重建当前点云 + 预测未来几何的双目标自监督（基础收录） |
| [TwinRL](./VLA-WM/%5BArxiv%202602.09023%5D%20TwinRL%20%28%E5%8C%97%E5%A4%A7-%E6%B8%85%E5%8D%8E%29/) | arXiv 2602.09023 | PKU / HKUST / Tsinghua（Gao Huang）等 | 在线 RL 的探索空间由 SFT 分布决定，先用孪生扩分布再 RL（基础收录） |
| [DualVLA](./VLA-WM/%5BArxiv%202511.22134%5D%20DualVLA%20%28%E4%B8%AD%E7%A7%91%E5%A4%A7-%E5%8C%97%E5%A4%A7%29/) | arXiv 2511.22134 | USTC / PKU / CUHK（刘卓洋为二作） | 「加推理反而伤动作」的动作退化现象 + 双教师蒸馏解法（基础收录） |
| [ManualVLA](./VLA-WM/%5BArxiv%202512.02013%5D%20ManualVLA%20%28%E5%8C%97%E5%A4%A7-%E6%B8%AF%E4%B8%AD%E6%96%87%29/) | arXiv 2512.02013 | PKU（张尚彤组）/ CUHK | 中间产物（图 + 位置 + 文字）同时当显式条件和隐式引导（基础收录） |
| [RoboMIND-2.0](./VLA-WM/%5BArxiv%202512.24653%5D%20RoboMIND-2.0%20%28%E5%8C%97%E5%A4%A7-%E5%8C%97%E4%BA%AC%E4%BA%BA%E5%BD%A2%29/) | arXiv 2512.24653 | PKU / 北京人形机器人创新中心 等 | 31 万双臂轨迹 + 触觉 + 移动操作 + 数字孪生（基础收录） |

**1c. 可微世界模型 × 人形全身控制（SuperMimic 系，8 篇）**：用一个可微世界模型给人形动作跟踪策略提供解析梯度，单卡 3 小时超过 128 卡 7 天的基线；后续工作分别补物理先验、梯度可信度、肌骨人体、开源评测与极致提速。

| 论文 | 发表 | 机构 | 看点 |
|---|---|---|---|
| ⭐ [SuperMimic](./VLA-WM/%5BArxiv%202610.28480%5D%20SuperMimic%20%28Berkeley%29%20%E2%AD%90/) | arXiv 2610.28480 | UC Berkeley（Koushil Sreenath、Pieter Abbeel、Roberto Horowitz） | 世界模型不只用来「想象数据」，而是直接提供解析策略梯度（基础收录） |
| [DynaMimic](./VLA-WM/%5BArxiv%202611.32944%5D%20DynaMimic%20%28%E6%B8%AF%E7%A7%91%E5%B9%BF-%E6%99%BA%E5%85%83%29/) | arXiv 2611.32944 | HKUST (GZ) / AgiBot（智元）/ BIT 等 | 神经网络只预测接触力与残差力，下一状态交给解析动力学（基础收录） |
| [Taming-WM-Gradients](./VLA-WM/%5BArxiv%202612.05318%5D%20Taming-WM-Gradients/) | arXiv 2612.05318 | 未在论文首页披露（Han Yu、Yubiao Ma） | 一阶梯度的三类失真诊断清单（基础收录） |
| [Trust-What-Repeats](./VLA-WM/%5BArxiv%202611.27648%5D%20Trust-What-Repeats%20%28CTU%E5%B8%83%E6%8B%89%E6%A0%BC%29/) | arXiv 2611.27648 | Czech Technical University in Prague 等（Stefan Edelkamp） | 世界模型给出的大梯度大多不能被真实仿真兑现（基础收录） |
| [Muscle-Driven-WM](./VLA-WM/%5BArxiv%202611.33460%5D%20Muscle-Driven-WM%20%28%E6%B8%85%E5%8D%8E%29/) | arXiv 2611.33460 | Tsinghua（Yanan Sui）/ PKU 等 | 有界动作空间用 Beta 噪声替代截断高斯（基础收录） |
| ⭐ [Holosoma-Tracker](./VLA-WM/%5BArxiv%202611.40248%5D%20Holosoma-Tracker%20%28Amazon%20FAR%29%20%E2%AD%90/) | arXiv 2611.40248 | Amazon FAR（Frontier AI & Robotics；Pieter Abbeel、Rocky Duan、Guanya Shi、Karen Liu、Carmelo Sferrazza） | 一个固定协议评测 9 个基线 + 全开源（基础收录） |
| [BlinkMimic](./VLA-WM/%5BArxiv%202611.16422%5D%20BlinkMimic/) | arXiv 2611.16422 | 独立作者（Fuyi Chen），论文首页未列机构 | 把训练时间拆成「单步代价 × 拟合步数 × 收尾步数」再逐项归因（基础收录） |
| [XMimic-XSoma](./VLA-WM/%5BArxiv%202611.20452%5D%20XMimic-XSoma%20%28TU%20Darmstadt%29/) | arXiv 2611.20452 | TU Darmstadt / Hessian.AI / DFKI（Jan Peters） | 世界模型只学「学不会算的部分」（机器人动力学），其余精确计算（基础收录） |

## 2. VLA Real-Time Chunking（4 篇）

| 论文 | 发表 | 机构 | 方法特点 |
|---|---|---|---|
| ⭐ [RTC](./VLA-RTC/%5BNeurIPS%202025%5D%20RTC%20%28PI-Berkeley%29%20%E2%9C%85%E2%AD%90/) | NeurIPS 2025 | **Physical Intelligence (PI)** / **UC Berkeley** | **Real-Time Chunking** - 推理时 inpainting 异步执行，无需重训练，适配高动态任务 |
| ⭐ [Training-time RTC](./VLA-RTC/%5BArxiv%202512.05964%5D%20Training-time%20RTC%20%28PI%29%20%E2%AD%90/) | arXiv 2512.05964 | **Physical Intelligence (PI)** | 训练时模拟延迟 + action prefix conditioning，RTC 的 drop-in 替代 |
| ⭐ [VLASH](./VLA-RTC/%5BArxiv%202512.01031%5D%20VLASH%20%28MIT-NVIDIA%29%20%E2%9C%85%E2%AD%90/) | arXiv 2512.01031 | **MIT Han Lab** / NVIDIA | Future-State-Aware 异步推理，2.03× 加速 / 17.4× 反应延迟降低 |
| [A2C2](./VLA-RTC/%5BArxiv%202509.23224%5D%20A2C2%20Leave-No-Observation-Behind%20%28UTokyo%29%20%E2%9C%85/) | arXiv 2509.23224 | The University of Tokyo | 轻量校正头，per-step correction，Kinetix 超 RTC +23%，plug-in |

## 3. Embodied Agent（59 篇）

按功能分 6 节（另于 2026-12-07 增收 [HarnessVLN](./Embodied-Agent/%5BArxiv%202609.15195%5D%20HarnessVLN%20%28AgiBot%29/) 与 [RSI-Anything](./Embodied-Agent/%5BArxiv%202610.13912%5D%20RSI-Anything/)）；完整表格、RoboDojo 官方榜快照（2026-12-05）与推荐阅读顺序见 [Embodied-Agent/README.md](./Embodied-Agent/README.md)。

| 小节 | 篇数 | 论文 |
|---|---|---|
| 具身 Agent 底座 / 具身大脑 | 12 | ⭐ [Gemini-Robotics-1.5](./Embodied-Agent/%5BArxiv%202510.03342%20TR%5D%20Gemini-Robotics-1.5%20%28Google%20DeepMind%29%20%E2%AD%90/) · ⭐ [Robix](./Embodied-Agent/%5BArxiv%202509.01106%20TR%5D%20Robix%20%28%E5%AD%97%E8%8A%82Seed%29%20%E2%AD%90/) · ⭐ [Hy-Embodied-VLM-1.0](./Embodied-Agent/%5BArxiv%202607.12894%20TR%5D%20Hy-Embodied-VLM-1.0%20%28%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) · ⭐ [RynnBrain-1.1](./Embodied-Agent/%5BArxiv%202607.17977%20TR%5D%20RynnBrain-1.1%20%28%E9%98%BF%E9%87%8C%E8%BE%BE%E6%91%A9%E9%99%A2%29%20%E2%AD%90/) · ⭐ [OmniBrain-0](./Embodied-Agent/%5BArxiv%202610.36013%20TR%5D%20OmniBrain-0%20%28%E5%B0%8F%E7%B1%B3-%E6%BE%B3%E5%A4%A7-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) · ⭐ [ME-VLM](./Embodied-Agent/%5BArxiv%202609.24526%20TR%5D%20ME-VLM%20%28%E7%90%86%E6%83%B3%E6%B1%BD%E8%BD%A6%29%20%E2%AD%90/) · ⭐ [ME-Brain-1.0](./Embodied-Agent/%5BArxiv%202609.24271%20TR%5D%20ME-Brain-1.0%20%28%E7%90%86%E6%83%B3%E6%B1%BD%E8%BD%A6%29%20%E2%AD%90/) · ⭐ [Embodied-R1.5](./Embodied-Agent/%5BArxiv%202606.11324%5D%20Embodied-R1.5%20%28%E5%A4%A9%E5%A4%A7-%E8%85%BE%E8%AE%AF%E6%B7%B7%E5%85%83%29%20%E2%AD%90/) · ⭐ [RynnBrain](./Embodied-Agent/%5BArxiv%202602.14979%20TR%5D%20RynnBrain%20%28%E9%98%BF%E9%87%8C%E8%BE%BE%E6%91%A9%E9%99%A2%29%20%E2%AD%90/) · [PhysBrain-1.5](./Embodied-Agent/%5BArxiv%202609.14973%20TR%5D%20PhysBrain-1.5%20%28DeepCybo%29/) · [ACE-Brain-0.5](./Embodied-Agent/%5BArxiv%202607.04426%20TR%5D%20ACE-Brain-0.5/) · ⭐ [Agentic-WAM](./Embodied-Agent/%5BArxiv%202610.30136%5D%20Agentic-WAM%20%28Berkeley-NVIDIA-UPenn%29%20%E2%AD%90/) |
| 具身 Harness 与 Robot-Use Agent | 15 | ⭐ [Embo-Harness](./Embodied-Agent/%5BArxiv%202611.31201%5D%20Embo-Harness%20%28NTU-%E5%95%86%E6%B1%A4%29%20%E2%AD%90/) · ⭐ [Show-Harness](./Embodied-Agent/%5BArxiv%202609.10522%5D%20Show-Harness%20%28NUS%29%20%E2%AD%90/) · ⭐ [HexaShell](./Embodied-Agent/%5BArxiv%202610.23479%5D%20HexaShell%20%28HexaFuture%29%20%E2%AD%90/) · ⭐ [PyRUA-Lean](./Embodied-Agent/%5BArxiv%202610.01939%5D%20PyRUA-Lean%20%28%E5%8C%97%E5%A4%A7-NUS-NVIDIA%29%20%E2%AD%90/) · ⭐ [SOLVE](./Embodied-Agent/%5BArxiv%202611.34750%5D%20SOLVE%20%28%E6%B8%85%E5%8D%8E-NVIDIA%29%20%E2%AD%90/) · [Auriga](./Embodied-Agent/%5BArxiv%202611.01112%20TR%5D%20Auriga/) · ⭐ [uni-robot-agent](./Embodied-Agent/%5BArxiv%202611.01560%5D%20uni-robot-agent%20%28%E6%B8%85%E5%8D%8E-Berkeley%29%20%E2%AD%90/) · [Envisioning-Agentic-Robotics](./Embodied-Agent/%5BArxiv%202611.18359%5D%20Envisioning-Agentic-Robotics%20%28Grid%20Robotics%29/) · [CUA-Embodied-Generalists](./Embodied-Agent/%5BArxiv%202611.09847%5D%20CUA-Embodied-Generalists%20%28CMU%29/) · [PyRUA-Dex](./Embodied-Agent/%5BArxiv%202611.33144%5D%20PyRUA-Dex%20%28%E5%8C%97%E5%A4%A7%29/) · [OpenRUA](./Embodied-Agent/%5BArxiv%202610.02459%5D%20OpenRUA%20%28UCL-CMU%29/) · ⭐ [JustRUA](./Embodied-Agent/%5BArxiv%202611.16009%5D%20JustRUA%20%28%E6%B8%85%E5%8D%8E-%E9%9D%A2%E5%A3%81-%E8%85%BE%E8%AE%AF%29%20%E2%AD%90/) · [KnowinAgent-RoboDojo](./Embodied-Agent/%5BArxiv%202612.01893%20TR%5D%20KnowinAgent-RoboDojo%20%28Knowin-%E6%B8%AF%E7%A7%91%E5%B9%BF%29/) · [ManipISA](./Embodied-Agent/%5BArxiv%202612.05002%5D%20ManipISA%20%28%E6%B9%96%E5%A4%A7-NTU%29/) · [Fast-RUA](./Embodied-Agent/%5BArxiv%202612.06021%20TR%5D%20Fast-RUA%20%28%E6%98%9F%E5%8A%A8%E7%BA%AA%E5%85%83%29/) |
| 具身 RSI 与自我改进 | 11 | ⭐ [ENPIRE](./Embodied-Agent/%5BArxiv%202606.19980%5D%20ENPIRE%20%28NVIDIA-CMU-Berkeley%29%20%E2%AD%90/) · ⭐ [RAX](./Embodied-Agent/%5BArxiv%202610.22496%5D%20RAX%20%28%E5%93%88%E4%BD%9B-NVIDIA-Berkeley-MIT-Stanford%29%20%E2%AD%90/) · [PyRUA-REAL](./Embodied-Agent/%5BArxiv%202611.06768%5D%20PyRUA-REAL%20%28%E5%8C%97%E5%A4%A7%29/) · [RSIJudge-Criteria-Exposure](./Embodied-Agent/%5BArxiv%202611.08318%5D%20RSIJudge-Criteria-Exposure%20%28%E5%8C%97%E5%A4%A7%29/) · ⭐ [SHAPER](./Embodied-Agent/%5BArxiv%202608.11350%5D%20SHAPER%20%28Microsoft-%E4%B8%9C%E5%8C%97%E5%A4%A7%E5%AD%A6%29%20%E2%AD%90/) · [EMHO](./Embodied-Agent/%5BArxiv%202610.08432%5D%20EMHO%20%28%E9%AB%98%E4%B8%BD%E5%A4%A7%E5%AD%A6-UW-Madison%29/) · [Grounded-RSI](./Embodied-Agent/%5BArxiv%202611.39595%5D%20Grounded-RSI%20%28%E6%B7%B1%E5%A4%A7-%E4%B8%AD%E7%A7%91%E5%A4%A7%29/) · [CoachSI](./Embodied-Agent/%5BArxiv%202611.25529%5D%20CoachSI%20%28UIC%29/) · ⭐ [SEEK](./Embodied-Agent/%5BArxiv%202611.33915%5D%20SEEK%20%28NTU-Microsoft-NUS%29%20%E2%AD%90/) · [EmbodiedEvo](./Embodied-Agent/%5BArxiv%202610.18867%5D%20EmbodiedEvo%20%28Einsia-%E6%B8%85%E5%8D%8E%29/) · [RoboRSI](./Embodied-Agent/%5BArxiv%202610.12424%5D%20RoboRSI%20%28%E4%B8%8A%E4%BA%A4%29/) |
| 具身工具调用、记忆与数据生成 | 5 | [ART-VLA-Tool-Use](./Embodied-Agent/%5BArxiv%202608.14047%5D%20ART-VLA-Tool-Use%20%28Astribot-%E6%B8%85%E5%8D%8E-%E6%B8%AF%E4%B8%AD%E6%96%87%29/) · [VLAs-as-Tools](./Embodied-Agent/%5BArxiv%202605.13119%5D%20VLAs-as-Tools%20%28%E4%B8%8A%E4%BA%A4%29/) · [PyRUA-DataFarm](./Embodied-Agent/%5BArxiv%202611.05320%5D%20PyRUA-DataFarm%20%28%E5%8C%97%E5%A4%A7%29/) · [ReflexMem](./Embodied-Agent/%5BArxiv%202611.38435%5D%20ReflexMem%20%28USC-Stanford%29/) · [SkillWeaver](./Embodied-Agent/%5BArxiv%202609.36171%5D%20SkillWeaver%20%28CMU%29/) |
| 具身 Agent 评测基准 | 9 | ⭐ [RoboDojo](./Embodied-Agent/%5BArxiv%202607.04434%5D%20RoboDojo%20%28%E6%B8%AF%E5%A4%A7-Berkeley-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) · [Astra-on-RoboDojo](./Embodied-Agent/%5BArxiv%202609.24170%5D%20Astra-on-RoboDojo%20%28RoboDojo-%E6%B8%AF%E5%A4%A7-%E6%B8%85%E5%8D%8E%29/) · ⭐ [Has-GPT-6-Astra-Embodied](./Embodied-Agent/%5BArxiv%202610.22471%20TR%5D%20Has-GPT-6-Astra-Embodied%20%28%E5%95%86%E6%B1%A4%29%20%E2%AD%90/) · [Embodied-Agent-Arena](./Embodied-Agent/%5BArxiv%202610.00854%5D%20Embodied-Agent-Arena%20%28%E6%B8%AF%E7%A7%91%E5%B9%BF-%E6%B8%AF%E4%B8%AD%E6%96%87%29/) · [EmbodiedCLBench](./Embodied-Agent/%5BArxiv%202610.13021%5D%20EmbodiedCLBench%20%28%E5%8C%97%E5%A4%A7-%E9%80%9A%E7%A0%94%E9%99%A2%29/) · [EmbodiedMemory-Bench](./Embodied-Agent/%5BArxiv%202609.28236%5D%20EmbodiedMemory-Bench%20%28%E6%B5%99%E5%A4%A7%29/) · [WorldLines](./Embodied-Agent/%5BArxiv%202606.18847%5D%20WorldLines%20%28%E6%B8%AF%E7%A7%91%E5%B9%BF-%E6%B8%AF%E7%A7%91%E5%A4%A7%29/) · [Galbot-Astra-Policies](./Embodied-Agent/%5BArxiv%202609.38537%20TR%5D%20Galbot-Astra-Policies%20%28%E9%93%B6%E6%B2%B3%E9%80%9A%E7%94%A8%29/) · ⭐ [Embodied-Progress-Meta-Analysis](./Embodied-Agent/%5BArxiv%202611.37509%5D%20Embodied-Progress-Meta-Analysis%20%28NUS-MIT%29%20%E2%AD%90/) |
| 综述与范式文 | 5 | ⭐ [Survey-Agentic-Robots](./Embodied-Agent/%5BArxiv%202610.20442%5D%20Survey-Agentic-Robots%20%28%E6%B8%AF%E4%B8%AD%E6%96%87-%E5%A4%8D%E6%97%A6-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) · [Survey-MMEA-PAPAV](./Embodied-Agent/%5BArxiv%202610.30108%5D%20Survey-MMEA-PAPAV%20%28NUS%29/) · [Survey-VideoGen-Agent-Harness](./Embodied-Agent/%5BArxiv%202610.40191%5D%20Survey-VideoGen-Agent-Harness%20%28Video%20Rebirth-NUS-NTU%29/) · [Survey-EVA-Virtual-to-Real](./Embodied-Agent/%5BArxiv%202611.39809%5D%20Survey-EVA-Virtual-to-Real/) · ⭐ [Survey-Agentic-Robotics-Functional](./Embodied-Agent/%5BArxiv%202611.39572%5D%20Survey-Agentic-Robotics-Functional%20%28%E6%B8%AF%E7%A7%91%E5%A4%A7-MIT-%E5%93%88%E4%BD%9B-Stanford%29%20%E2%AD%90/) |

## 迁移记录

2026-12-10 顶层目录重命名（论文目录名与子结构均未变）：
- `Robotic/` → `Embodied-AI/`（共 100 篇 = `VLA-WM/` 37 + `VLA-RTC/` 4 + `Embodied-Agent/` 59）

2026-12-03 由仓库根目录收拢迁入（论文目录名未变）：
- `VLA-WM/` → `Embodied-AI/VLA-WM/`（原 `Robotic/VLA-WM/`）
- `VLA-RTC/` → `Embodied-AI/VLA-RTC/`（原 `Robotic/VLA-RTC/`）
