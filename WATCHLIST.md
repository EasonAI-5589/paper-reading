# 重点学者与顶级实验室追踪清单（Watchlist）

按 **Agent / Infra / Model** 三条主线（加 **Post-Training / RL 补盲**）对齐整理，对标「MIT 韩松级」产研合一标准，并单列值得早期跟进的明星青年 PI；与 [`agent-skills/H-research-writing/xiaohongshu/references/scholars-watchlist.md`](https://github.com/EasonAI-5589/agent-skills/blob/main/H-research-writing/xiaohongshu/references/scholars-watchlist.md) 保持同步。

## 1. Agent 领域（Harness、自进化、工具安全与评测）

| 学者 / 团队 | 机构与实验室 | 代表方向与生态 | 与本仓库对应目录 |
|---|---|---|---|
| **Graham Neubig** | CMU · **NeuLab** | `OpenHands` 开源 Coding Agent、SWE/真实环境评测与轨迹归因 | [Agent/Harness](./Agent/Harness/)、[Agent/Evaluation](./Agent/Evaluation-Benchmark/) |
| **Omar Khattab** | MIT · **OASYS Lab** | `DSPy`、`ColBERT`、程序化编译优化 Agent 工作流（`GEPA` 一系） | [Agent/Skill-Evolution](./Agent/Skill-Evolution/) |
| **Dawn Song（宋晓冬）** | UC Berkeley · **BAIR / RDI** | Agent 沙盒防逃逸、Reward Hacking 防护与 Agentic RL 验证 | [Agent/Evaluation](./Agent/Evaluation-Benchmark/)、[Agent/Skill-Evolution](./Agent/Skill-Evolution/) |
| **Joseph Gonzalez** | UC Berkeley · **BAIR / Sky** | 可扩展工具调用 Agent 与函数调用基准 | [Agent/](./Agent/) |

## 2. Infra 领域（算法-系统-硬件协同与推理加速）

| 学者 / 团队 | 机构与实验室 | 代表方向与生态 | 与本仓库对应目录 |
|---|---|---|---|
| **韩松（Song Han，锚点）** | MIT · **HAN Lab** / NVIDIA | `AWQ`、`SVDQuant`、`StreamingLLM`、高效多模态与视觉推理加速 | [MLLM-Token-Compression](./MLLM-Token-Compression/)、[Agent/Harness](./Agent/Harness/) |
| **Ion Stoica & Matei Zaharia & Joseph Gonzalez** | UC Berkeley · **Sky Computing Lab** *(与 BAIR 打通)* | 推理/Agentic RL 调度、**ADRS（AI 自动优化系统）**、跨硬件算子加速 | [Agent/Skill-Evolution](./Agent/Skill-Evolution/)、[Agent/Evaluation](./Agent/Evaluation-Benchmark/) |
| **Tri Dao** | Princeton · **Dao AI Lab** / Together AI | `FlashAttention`、`Mamba` 状态空间架构与 GPU 低延迟内核 | [MLLM-Token-Compression](./MLLM-Token-Compression/) |
| **Christopher Ré** | Stanford · **Hazy Research** | `ThunderKittens` GPU 内核原语、后自回归新架构 | [Agent/Harness](./Agent/Harness/) |
| **Tianqi Chen（陈天奇）** | CMU · **Catalyst Group** / NVIDIA | `TVM`、`MLC-LLM`、量化编译与异构后端部署 | [MLLM-Token-Compression](./MLLM-Token-Compression/) |

## 3. Model 领域（World Model、4D 空间智能、具身 VLA 与底层表征）

| 学者 / 团队 | 机构与实验室 | 代表方向与生态 | 与本仓库对应目录 |
|---|---|---|---|
| **Fei-Fei Li（李飞飞）& Jiajun Wu（吴佳俊）** *(含 Guibas / Wetzstein 等)* | Stanford · **SVL** *(& World Labs)* | 空间智能、3D 物理推理、场景生成与具身仿真 | [Robotic/VLA-WM](./Robotic/VLA-WM/)、[Robotic/VLA-RTC](./Robotic/VLA-RTC/) |
| **Sergey Levine & Pieter Abbeel** | UC Berkeley · **BAIR / RAIL** *(& Physical Intelligence)* | 具身基础模型、深度强化学习与真机控制 | [Robotic/VLA-WM](./Robotic/VLA-WM/)、[Agent/Foundation-Models](./Agent/Foundation-Models/) |
| **Angjoo Kanazawa & Alexei Efros & Trevor Darrell** | UC Berkeley · **BAIR** | 4D 动态重建、视觉自监督与 Test-Time Training 源头 | [Robotic/VLA-WM](./Robotic/VLA-WM/)、[Agent/Memory](./Agent/Memory/) |
| **Chelsea Finn & Shuran Song（宋舒然）** | Stanford · **IRIS Lab** *(PI)* / **REALab** | 真机多模态 VLA、`Diffusion Policy` 与操作泛化 | [Robotic/VLA-WM](./Robotic/VLA-WM/)、[Robotic/VLA-RTC](./Robotic/VLA-RTC/) |
| **Yilun Du（杜一伦）** | Harvard · **Embodied Minds Lab / Kempner** | 可组合生成、`UniPi` 视频世界模型与规划决策 | [Robotic/VLA-WM](./Robotic/VLA-WM/) |
| **Kaiming He（何恺明）& Saining Xie（谢赛宁）** | MIT **CSAIL** *(GDM)* & NYU *(**AMI Labs**)* | 基础视觉表征、扩散/自监督架构风向标 | [Robotic/VLA-WM](./Robotic/VLA-WM/) |
| **Qianqian Wang（王倩倩）** *(新锐 PI)* | Harvard · **SEAS / Kempner** *(出自 BAIR)* | 动态 **4D 场景重建**（*Shape of Motion* 一系） | [Robotic/VLA-WM](./Robotic/VLA-WM/) |
| **Paul Pu Liang（梁朴）** *(新锐 PI)* | MIT · **Media Lab / EECS** *(Multisensory Intelligence)* | 多感官与多模态融合理论 | [MLLM-Token-Compression](./MLLM-Token-Compression/) |

## 4. Post-Training / RL 配方补盲

| 学者 / 团队 | 机构与实验室 | 代表方向与生态 | 与本仓库对应目录 |
|---|---|---|---|
| **Aviral Kumar** | CMU | 离线/在线 RL 理论、测试时自我纠错（`SCoRe` 一系） | [Agent/Foundation-Models](./Agent/Foundation-Models/)、[Agent/Evaluation](./Agent/Evaluation-Benchmark/) |
| **Danqi Chen（陈丹琪）** | Princeton · **Princeton NLP** *(Thinking Machines Lab)* | 长上下文检索、推理数据配比 | [Agent/Memory](./Agent/Memory/) |
