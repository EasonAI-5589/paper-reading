# Robotic 主线地图（具身智能与机器人控制）

Robotic 是本仓库与 [Agent](../Agent/) 并列的第二条长期主线，集中收录 **具身 VLA（Vision-Language-Action）、物理世界模型（World Models）与实时动作分块推理加速（Real-Time Chunking）** 相关论文。

## 子方向

| 子方向 | 收什么 | 说明 |
|---|---|---|
| [VLA-WM](./VLA-WM/) | 具身 VLA 策略模型、视频/隐空间物理世界模型、具身过程奖励与 RL 训推协同 | 涵盖 RoboBrain、π0/0.5/0.6-MEM、Cosmos-Policy、Ctrl-World、VLAW、WoVR、Fast-WAM、LeWorldModel、Motus、RLinf 等 |
| [VLA-RTC](./VLA-RTC/) | VLA 实时异步推理与 Action Chunking 延迟校正 | 涵盖 RTC、Training-time RTC、VLASH、A2C2 |

## 1. VLA & World Model（19 篇）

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

## 2. VLA Real-Time Chunking（4 篇）

| 论文 | 发表 | 机构 | 方法特点 |
|---|---|---|---|
| ⭐ [RTC](./VLA-RTC/%5BNeurIPS%202025%5D%20RTC%20%28PI-Berkeley%29%20%E2%9C%85%E2%AD%90/) | NeurIPS 2025 | **Physical Intelligence (PI)** / **UC Berkeley** | **Real-Time Chunking** - 推理时 inpainting 异步执行，无需重训练，适配高动态任务 |
| ⭐ [Training-time RTC](./VLA-RTC/%5BArxiv%202512.05964%5D%20Training-time%20RTC%20%28PI%29%20%E2%AD%90/) | arXiv 2512.05964 | **Physical Intelligence (PI)** | 训练时模拟延迟 + action prefix conditioning，RTC 的 drop-in 替代 |
| ⭐ [VLASH](./VLA-RTC/%5BArxiv%202512.01031%5D%20VLASH%20%28MIT-NVIDIA%29%20%E2%9C%85%E2%AD%90/) | arXiv 2512.01031 | **MIT Han Lab** / NVIDIA | Future-State-Aware 异步推理，2.03× 加速 / 17.4× 反应延迟降低 |
| [A2C2](./VLA-RTC/%5BArxiv%202509.23224%5D%20A2C2%20Leave-No-Observation-Behind%20%28UTokyo%29%20%E2%9C%85/) | arXiv 2509.23224 | The University of Tokyo | 轻量校正头，per-step correction，Kinetix 超 RTC +23%，plug-in |

## 迁移记录

2026-12-03 由仓库根目录收拢迁入（论文目录名未变）：
- `VLA-WM/` → `Robotic/VLA-WM/`
- `VLA-RTC/` → `Robotic/VLA-RTC/`
