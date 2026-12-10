# GLM-5.4: Toward Generalized Coding with Our First Loop Transformer

- **类型 / 发布编号**：官方技术博客与双语技术报告（无 arXiv 预印本，内部模型号 `glm-5.4`）
- **作者 / 机构**：**Z.ai / Zhipu AI（智谱 AI）**
- **发布日期**：2026-11-23
- **官方链接**：[Z.ai Technical Blog](https://z.ai/blog/glm-5.4) | [Z.ai Docs (EN)](https://docs.z.ai/guides/llm/glm-5.4) | [智谱开放平台文档 (中文)](https://docs.bigmodel.cn/cn/guide/models/glm-5.4) | [GLM-5.4 × 5.3-Flash 搭配指南](https://docs.bigmodel.cn/cn/coding-plan/learning-resources/flash-and-glm-5-4) | [ZCode](https://zcode.z.ai/en) | [Z.ai Chat](https://chat.z.ai)
- **开放与权重状态**：已上线官方 API（Model Code `glm-5.4`）、GLM Coding Plan、ZCode 与 Z.ai Chat；官方声明开源权重将在完成安全加固后发布（截至 2026-12-10 尚未上传 Hugging Face）。
- **核心规格**：`~750B` 物理参数规模（基于预训练 `GLM-5` 基座改造），**78 层物理层（`Prelude 26 + Loop 28 + Coda 24`）经 2 轮循环等效 `106` 层前向计算深度**、原生融合 `24-layer ViT` 多模态输入（Video / Image / Text / File）、**1M 上下文 / 128K 最大输出**，原生启用深度思考（`thinking.type="enabled"`，推荐 `reasoning_effort="max"` 与 `clear_thinking=false`）。
- **Zotero 状态**：本机未启用 / 不依赖（详见 [../../../zotero/README.md](../../../zotero/README.md)）
- **与主题的关系**：在智谱前代 [GLM-5](../%5BArxiv%202602.15763%20TR%5D%20GLM-5%20%28%E6%B8%85%E5%8D%8E-%E6%99%BA%E8%B0%B1%29%20%E2%AD%90/)（`arXiv:2602.15763`，DSA 稀疏注意力 + 异步解耦 RL）的 `~750B` 稀疏底座上，率先大规模验证 **「已预训基座续训改造成 Loop Transformer」** 而非单纯扩参；其跨层稀疏索引复用直接呼应智谱 `IndexCache`（`arXiv:2603.12201`），而「门控渐进残差写入」与同期 [Attention Residuals](../%5BArxiv%202603.15031%20TR%5D%20Attention-Residuals%20%28Kimi%29%20%E2%AD%90/)、[mHC](../%5BArxiv%202512.24880%5D%20mHC%20%28DeepSeek%29%20%E2%AD%90/) 及 [MiniMax-M4](../%5BArxiv%202612.11484%20TR%5D%20MiniMax-M4%20%28MiniMax%29%20%E2%9C%85/) 共同构成 2026 年大模型在「参数效率 × 深度计算 × 长程泛 Coding」赛道的核心工程对照。

---

## 一句话总结

**GLM-5.4**（智谱 Z.ai，2026-11-23）是首个在 `~750B` 前沿基座上工业级落地 **Loop Transformer** 的旗舰模型：没有从零重训、也不增加存储参数量，而是通过**续训**把预训练 `GLM-5` 基座中间 `28` 层（`L27–54`）循环执行 `2` 轮（物理 `78` 层等效 `106` 层深度的计算路径），辅以 **每 token 独立阻尼门控 `Damp Gate`（防跨轮激活爆炸）、跨轮混合 KV 缓存 `Two-Bank Sparse MLA`（仅新增 `128-tok` 局部滑窗开销）与跨轮/跨层稀疏索引复用（Pass 2 零 Indexer 开销）**，在 30B 同架构等参受控消融上令 `AIME25` 暴涨 `+11.3`、`GPQA-Diamond` `+8.7` 同时反降 **2%–14.9%** 显式输出长度（将部分推理内化为循环隐式深度），线上仍保持闲时 `200 tokens/s` / 高峰 `70–80 tokens/s` 的吞吐，并将编码外推至视频、游戏、3D/GLSL 与 FreeCAD 机械设计的 **「泛 Coding（Generalized Coding）」**。

---

## 1. 背景与范式转向：记忆靠参数，推理靠深度（官方技术博客 §1）

在 `GLM-5.3` 到 `GLM-5.4` 的三个月并行实验中，智谱同时沿两条轴推进：一条继续放大模型参数，另一条激进扩展 **Loop Depth（循环深度）**。其核心判断是：
1. **记忆密集型任务受益于更多参数，推理密集型任务受益于更多有效计算（Effective Compute）**：大型软件工程、网络安全审计、3D 几何建模与物理机械控制均属超长链条因果推理，仅靠堆参数背记忆无法突破全球逻辑一致性瓶颈。
2. **为什么不从头预训练 Loop Transformer**：自 2018 年 Universal Transformer 提出权重共享深度以来，学界在较小规模下反复验证了隐空间递归推理；但官方实测指出，在**相同预训练算力预算下，从零训练（from scratch）的权重共享循环模型仍明显落后于非共享模型**。
3. **破局路线——已预训基座的续训改造（Continued Training）**：直接以已预训好的 `GLM-5` 稀疏基座为起点，把中间一部分层改造成 2 轮循环，用相对极小的续训算力撬动智能上限提升（官方宣称智能水平逼近 2T–3T 级非循环模型）。

---

## 2. 核心架构：750B 规模的 Loop Transformer 全解（官方技术博客 §2）

![GLM-5.4 Loop Architecture](./images/fig1-loop-architecture.png)
![GLM-5.4 Loop Architecture Annotated](./images/annotated/fig1-loop-architecture-boxes.png)

**Figure 1: GLM-5.4 Loop Transformer 完整前向数据流与三段式架构（官方技术博客配图，含 `[1]`–`[5]` 红框拆解）。** **该图说明**：全网物理存储 `78` 层（`L1–78`），单 token 实际流经 `106` 层计算深度；输入由文本嵌入拼合 **24 层 ViT 投影视觉特征**（`Input Embedding`）。按红框 `[1]`–`[5]` 逐模块拆解三大核心工程改造：

### `[1]` Prelude 前奏段（`L1–26 · 26 layers`）与四层组内索引复用
- 最底层 `L1–2`（`×2`）保留各自独立的稀疏注意力 Indexer（`Own indexer in each layer`），确保底层词元与视觉 token 细粒度交互不被过早绑定。
- `L3–26` 共 `24` 层被划为 **`6` 组 × `4` 层**：每组仅首层运行 Indexer（`DSA Block w/ Indexer`），后续 `3` 层跳过 Indexer 计算（`w/o Indexer`），直接 **`Reuse top-k indices`**（与智谱专门发表的 `IndexCache arXiv:2603.12201` 跨层索引复用一脉相承），输出中间状态 $\mathbf{x}_0$。

### `[2]` Loop Pass 1 首轮循环体（`L27–54 · 28 layers`）与 `Damp Gate 1`
- 将基座中间 **`28` 层（`L27–54`，`7` 组 × `4` 层组内索引复用）** 划为循环块，首轮执行输出候选隐状态 $\mathbf{h}_1$。
- **核心改造 1 —— 门控渐进更新（`Damp Gate`）**：如果像普通堆叠层那样直接让循环出力覆盖残差流，连续多轮累加会造成隐状态激活范数（activation norm）失控膨胀，使下游 `Coda` 层收到远超预期尺度与分布的输入。GLM-5.4 在每轮末端加入 **独立 per-token 阻尼门控**：
  $$\beta_1 = \sigma\big(\text{Linear}(\text{RMSNorm}(\mathbf{x}_0))\big), \qquad \mathbf{x}_1 = \mathbf{x}_0 + \beta_1 \odot (\mathbf{h}_1 - \mathbf{x}_0)$$
  官方观察到训练后两轮门控自发涌现**清晰分工**：
  - **第 1 轮保守建上下文**：$\beta_1$ 通常取较小门控值，温和把全局上下文写入状态 $\mathbf{x}_1$ 并锁住尺度稳定；但在**遇到高难度 token 时，$\beta_1$ 会自适应张大**，让难词更早在循环中展开充分处理；
  - **第 2 轮放开精炼输出**：见 `[4]` 中 `Damp Gate 2`（$\mathbf{x}_2 = \mathbf{x}_1 + \beta_2 \odot (\mathbf{h}_2 - \mathbf{x}_1)$），第二轮基于全局表征全面敞开门控写入精炼残差。

### `[3]` 跨轮 `Per-Layer Cache` 桥梁（`KV Latent + Top-k, k = 2048`）
- `Loop Pass 1` 期间的 `L27–54` 每层把产生的 **MLA 压缩 KV 潜向量（`KV Latent`）以及 Indexer 选出的 `Top-k` 稀疏块索引（图面实标 `k = 2048`）** 存入逐层缓存池。
- 该缓存池同时承担下一轮的「稀疏前缀记忆库」与「零成本索引库」，在推理期成为 1M 长上下文部署控制显存的关键锚点。

### `[4]` Loop Pass 2 次轮循环（`L27–54 · Shared weights`）：混合双库 KV + 零 Indexer 复用
这是 GLM-5.4 能在 **1M 上下文** 下扛住部署延迟的两大核心系统–算法协同：
- **核心改造 2 —— 混合 KV 缓存（`Two-Bank Sparse MLA`）**：朴素做法每跑一轮循环就要为整段历史维护一份独立 KV Cache，使显存与带宽成倍膨胀。GLM-5.4 设计 **双库单 Softmax 混合注意力（`Single Softmax over Sparse Prefix + Local Window`）**：
  1. **`Pass 1 Prefix` 库（绿框）**：直接复用第 1 轮在 `Per-Layer Cache` 选出的全局稀疏前缀（`KV latent + top-k`）；
  2. **`Pass 2 SWA KV` 库（蓝框）**：仅在局部 **`128-tok window`** 滑动窗口内保留第 2 轮重新计算出的更新后 KV 缓存；
  3. **`Query Q (Pass 2)`** 在**同一个 Softmax 归一化内**同时注意同位置重叠的两路 KV 流——既看到第 1 轮沉淀的全局结构表征，又捕捉第 2 轮刚刚修正的局部最新语义。最终 **多循环一轮仅新增一个 `128-tok` 滑窗的 KV 显存**，使 1M 长窗服务成本紧贴非循环前代 `GLM-5.3`。
- **核心改造 3 —— 跨轮稀疏索引复用（`No indexer in Pass 2`）**：图中标明 `Loop Pass 2` 的全部 `× 28` 层均为 **`DSA Block (w/o Indexer)`**——直接零开销复用 Pass 1 生成的 `top-k` 注意力索引，官方实测精度与每轮重跑 Indexer 几乎无异。再配合推理侧深度核心算子融合（消除循环带来的中间显存碎片读写），线上达成 **闲时最高 `200 tokens/s`、高峰期稳定 `70–80 tokens/s`**。

### `[5]` Coda 尾声段（`L55–78 · 24 layers`）
- 循环输出 $\mathbf{x}_2$ 穿过最后的 `24` 层尾段（`6` 组 × `4` 层，每组 1 个有 Indexer + 3 个复用索引的 DSA Block），最终经过 `Final RMSNorm` 与 `LM Head` 输出词元分布。

---

## 3. Loop Transformer 学术与工业谱系横评（文献定位分析）

截至 2026-12，Looped / Recurrent-Depth Transformer 已从 1B–3B 学术验证跨入百亿–千亿生产底座，将 `GLM-5.4` 置于近两年典型工作坐标中比较：

| 工作（发布 / ID） | 参数规模 | 训练路线 | 防激活爆炸 / 路由退化机制 | 长窗多轮 KV Cache 方案 | 与 GLM-5.4 核心异同 |
|---|---|---|---|---|---|
| **Huginn / Recurrent Depth** (`arXiv:2502.05171`, 2025-02) | `3.5B` Dense | 从零预训练 | 固定 Prelude–Recurrent–Coda + 随机循环步数采样 | 逐轮重写或截断缓存 | 确立 `Prelude+Loop+Coda` 三段式，未面向 MoE/稀疏 1M 推理优化 |
| **Ouro (字节 Seed)** (`arXiv:2510.25741`, 2025-10) | `1.4B / 2.6B` | 从零训练 + 熵调节自适应停止 | 门控提前退出机制；但后续诊断被发现存跨轮 KV 误差与双跳检索转向瓶颈（`2610.34639` / `2610.41825`） | 探讨 KV 缓存误差来源 | 同验证隐式潜在深度提升推理密度，但字节为小模型从零探索 |
| **LOOM: Looping Beyond Twice** (`arXiv:2610.01153`, 2026-10) | MoE 小中规模 | 从零训练 | 有界方差更新 + 每轮重注输入嵌入 + 分轮 MoE 路由防专家坍缩 | — | 针对 $R>2$ 循环与 MoE 路由退化给方案；GLM-5.4 暂止步 $R=2$ 并用续训规避路由重写 |
| **ARLoop** (`arXiv:2611.05234`, 2026-11) | `1.2B` 开源全训 | 从零全开源预训 | 用类似 Kimi `AttnRes` 的注意力残差选择性跨深度聚合各轮隐状态 | 全注意力 | 同样反对简单相加覆盖残差：ARLoop 用跨轮注意力聚合，GLM-5.4 用轻量化 per-token `Damp Gate` |
| **Scaling Looped LMs** (`arXiv:2612.13385`, 2026-12) | 学术规模 | 从零训练 | 针对循环深度的正则化与计算效率调优 | — | 理论分析加深循环的正则化效果 |
| **IndexCache** (`arXiv:2603.12201`, 智谱, 2026-03) | 大模型 DSA | 稀疏注意力复用 | 相邻层分组共享 Top-k 稀疏索引（减少 Indexer 计算占比） | 复用前层 Top-k Index | 直接内嵌进 GLM-5.4 图 `fig1` 全三段每 4 层组并外推至 Pass 1→Pass 2 |
| **GLM-5.4（本文）** (`Z.ai 2026-11`) | **`~750B` (GLM-5 基座)** | **预训基座续训（$R=2$）** | **Per-token `Damp Gate` 渐进差分写回** | **`Two-Bank Sparse MLA`：复用 Pass 1 全局稀疏 KV + `128-tok` 局部 SWA** | **首款千亿级线上前沿旗舰，把“续训 + 混合滑窗 KV + 零 Indexer 复用”做进 1M 长窗生产系统** |

---

## 4. 缩放规律消融、实战评测与泛 Coding 外推（官方博客 §3–§4 & 指南）

### 4.1 Scaling Correctness 与 30B 同架构等参受控消融

官方在敲定 750B 方案前，依 **`1B → 4B → 30B → 750B`** 阶梯逐级验证了架构缩放正确性，并在 **与 750B 基座同构的 `30B` 模型** 上严格做了 **等参数量（Iso-Parameter）受控对照**（`200K` 长上下文 SFT 后开启 Thinking 模式，总训练算力仅增加约 **`~10%`**）：

![GLM-5.4 30B Iso-Parameter Ablation](./images/table1-30b-isoparam-ablation.png)
![GLM-5.4 30B Ablation Annotated](./images/annotated/table1-30b-isoparam-ablation-boxes.png)

**Table 1: 同构 30B 模型在等参数、`+~10%` 训练算力、`200K` 长窗 SFT + Thinking 下的 Loop 受控消融（官方技术博客配表）。** **该图说明**：
- **`[1]` 精度全面跃升（长链推理与长文收益最大）**：
  - `AIME25`（高难数学竞赛）：`19.17 → 30.42`（**`+11.3`**）；
  - `GPQA-Diamond`（博士级科学推理）：`47.58 → 56.26`（**`+8.7`**）；
  - `AA-LCR`（长上下文推理）：`40.33 → 47.67`（**`+7.3`**）；
  - `MMLU-Pro`（综合多学科推理）：`71.65 → 75.05`（**`+3.4`**）；
  - `IFBench`（复杂指令遵循）：`50.20 → 53.47`（**`+3.3`**）。
- **`[2]` 推理链“隐式化”使平均输出显著变短**：五项基准输出平均 token 全线收缩——`MMLU-Pro` **`-14.9%`**（`-863 tokens`）、`IFBench` **`-13.0%`**（`-763 tokens`）、`GPQA-Diamond` **`-11.7%`**（`-2,473 tokens`）、`AA-LCR` **`-9.7%`**（`-539 tokens`）、`AIME25` **`-2%`**（`-635 tokens`）。证明部分原本需要靠吐大量明文 `<think>` token 凑出的多步推演，**实质转移并压缩进了 Loop 循环层的隐式计算深度里**。

### 4.2 200 场景真实编程实战评测（中文文档实证）

![GLM-5.4 200 Scenarios Win Rate](./images/fig2-coding-winrate.png)
![GLM-5.4 Win Rate Annotated](./images/annotated/fig2-coding-winrate-boxes.png)

**Figure 2: 200 个真实编程场景内部实战对战 Win / Tie / Lose 胜率对比（官方中文文档配图，聚焦视觉 Coding、视觉复刻与长程任务）。** **该图说明**：
- **`[1]` `GLM-5.4 vs GLM-5.3`**：**Win `51.1%` / Tie `25.7%` / Lose `23.1%`**，对同门前代净胜 **+28.0 pp**；
- **`[2]` `GLM-5.4 vs Kimi K3.1 Pro`**：**Win `41.8%` / Tie `26.9%` / Lose `31.3%`**，净胜 **+10.5 pp**；
- **`[3]` `GLM-5.4 vs DeepSeek-V4.1-Flash-1017`**：**Win `36.6%` / Tie `30.2%` / Lose `33.2%`**，以微弱净胜（**+3.4 pp**）居前列。

### 4.3 “泛 Coding（Generalized Coding）”四大外推能力与双模协作实践

依托代码能力与新增 **24 层 ViT** 视觉理解耦合，GLM-5.4 把「写代码 + 调专业工具 + 看渲染/运行反馈迭代修改」外推到传统软件开发之外的四大领域（官方均在博客嵌入实拍/实跑渲染视频验证）：
1. **Scaling Coding to Video**：从零撰写前端实时绘制代码制作《Hello World》自述 MV（0 外部图像素材），并按章节规划提示词多轮调用第三方音乐模型迭代配乐；
2. **Scaling Coding to Engineering**：编写 **FreeCAD** 脚本构建六轴工业机械臂工程 CAD 模型，再调用 **Blender** 编排机械抓取动画与音频合成；
3. **Scaling Coding to Games**：独立构建含角色移动、物理碰撞、关卡地图、战斗逻辑与美术资源的完整游戏；
4. **Scaling Coding to 3D**：**0 外部 3D 模型与 0 贴图**，纯靠数学几何与自定义 GLSL 着色器从零渲染支持呼吸、歪头、瞬膜眨眼的 3D 微距互动北长尾山雀观鸟应用。

在日常研发工作流中，智谱官方推荐采用 **「`GLM-5.4` 规划与审查 × `GLM-5.3-Flash` 快速执行」** 的双模分工（例如 `Claude Code` 开启 `opusplan`，把 `ANTHROPIC_DEFAULT_OPUS_MODEL` 映向 `glm-5.4`，`SONNET` 映向 `glm-5.3-flash`，GLM Coding Plan 周限额也给 GLM-5.4 提升至 5.3 的 `1.5×`）。

---

## 5. 局限性与批判性审视（读者审计）

1. **缺乏 750B 满血版公开标准学术榜与权重可复现验证（核心缺口）**：截至目前，Z.ai 既没有发布 arXiv 技术论文，也没有放开 750B 开源权重，且文档中仅公开了 **`30B` 等参消融表（Table 1）** 与 **200 个内部真实场景胜率条形图（Fig 2）**，未披露 750B 旗舰在 `SWE-bench` / `Terminal-Bench` / `LiveCodeBench` 等标准外部榜的统一对比绝对分（仅外部第三方测算 Artificial Analysis Intelligence Index 录得 `42`、KingBench 4 录得 `33.2/60`）。因此「媲美 2T–3T 级模型智能」目前属于厂商定性与内部盲测宣称，仍需待开源权重发布后复核。
2. **「雷霆大思考（Marathon Thinking）」长尾延迟 vs 固定 `R=2` 深度限制**：尽管简单/常规科研问答在 `Table 1` 里显式输出减短 `10%–14.9%`，但官方自己在报告开头坦承 **GLM-5.4 在开放长程任务中极易陷入“雷霆大思考”超长反思自纠循环**，拉高端到端等待时间；同时目前循环轮数写死为 **2 轮（固定深度）**，尚未做到针对不同难度 token 按需动态切换迭代次数的自适应计算（Adaptive Compute），且 `R>2` 时是否会重现 `LOOM` 指出的 MoE 专家路由坍缩与方差失衡尚属官方「Looking Ahead」未解问题。
3. **Pass 2 完全复用 Pass 1 稀疏索引（`No indexer in Pass 2`）的多跳检索上限风险**：近期针对循环语言模型的机械可解释性诊断研究（如 `arXiv:2610.34639` *Cross-Loop Query Handoff* 与 `arXiv:2610.41825`）指出，两跳事实检索在后一轮循环中经常依赖首轮汇总出的中间线索**把注意力转向另一批全新前缀位置**。GLM-5.4 让 `Loop Pass 2` 的 28 层全部冻结复用 `Pass 1` 选出的 `k=2048` 稀疏前缀，虽然零索引成本，但只依靠 `128-tok` 局部滑窗补新键值——对于跨越千/万级 token 的远距两跳检索转向，固定索引究竟是否存在天花板值得后续关注。

---

## 对我们的用处

1. **Agent 长链推演不一定继续盲目扩参数或堆 `<think>` 长度**：GLM-5.4 的 `30B` 受控表给出了非常硬核的实证——用已预训权重续训增加有效深度（`R=2`），能把 `10%–14.9%` 的显式思维链长度压进模型隐层并发，反而在 `AIME25`（`+11.3`）和 `AA-LCR`（`+7.3`）上暴涨；对我们思考“长程 Agent 如何在推理成本与隐状态深度间权衡”具有直接模型侧参考价值。
2. **`Two-Bank Sparse MLA + Damp Gate + 4 层组索引复用` 是极佳的长上下文工程切入点**：`Per-Layer Cache` 只存 `Pass 1` 稀疏 `k=2048` 索引，`Pass 2` 靠 `Pass 1 Prefix + 128-tok SWA` 单次 Softmax 合流且免跑 Indexer，这套设计几乎可以直接和 `Foundation-Models/Infra/Serving-KV/` 里的长窗 KV 压缩论文做机制对照，尤其值得验证其在极远距两跳推理下会不会受 `Pass 1` 索引固化制约。
3. **验证了多模态泛 Coding + 模型分层路由的实用范式**：在日常开发代理架构（`SkillOpt` / `Subagents vs Agent Skills` / `Harness`）中，Z.ai 自己在生产文档给出的 `GLM-5.4（Opus 规划与跨模块审查）× GLM-5.3-Flash（Sonnet 低成本实现测试）` 分级协作，就是异构快慢双模型 Harness 最接地气的工业落地样本。

---

## BibTeX

```bibtex
@techreport{zai2026glm54,
  title       = {GLM-5.4: Toward Generalized Coding with Our First Loop Transformer},
  author      = {{Z.ai Team} and {Zhipu AI}},
  institution = {Z.ai (Zhipu AI)},
  year        = {2026},
  month       = nov,
  note        = {Official Technical Blog \& Documentation},
  url         = {https://z.ai/blog/glm-5.4}
}
```
