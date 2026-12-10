# Atlas: Autoregressive View Synthesis from Reconstruction to Generation

- **arXiv**: 2612.12474v1 (`cs.CV`, 73 pages)
- **作者 / 机构**: **Atlas Team, World Labs** — `Keunhong Park†, Justin Johnson†, Ben Mildenhall†` *(Project Lead)* 等 46 位作者，`Li Fei-Fei‡`（李飞飞，*Scientific Leadership*）
- **发表 / 日期**: arXiv 技术报告 · 2026-12-08
- **链接**: [arXiv](https://arxiv.org/abs/2612.12474) | [Project Page](https://www.worldlabs.ai/blog/atlas-paper)
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../zotero/README.md](../../../zotero/README.md)）
- **与主题的关系**: 与 NVIDIA [Cosmos 3](../%5BArxiv%202606.02800%20TR%5D%20Cosmos-3%20%28NVIDIA%29%20%E2%AD%90/)、[Cosmos Interactive Sim](../%5BArxiv%202611.06627%5D%20Cosmos-Interactive-Sim%20%28NVIDIA%29%20%E2%AD%90/)、[Lyra 2.0](../%5BArxiv%202604.13036%5D%20Lyra-2.0%20%28NVIDIA%29%20%E2%AD%90/) 同属前沿物理世界模型赛道；区别在于 Atlas 抛弃“生成与重建双分支/显式 3D 先验绑定”，主张 **“Views are all you need”**，把稠密重建、稀疏重建、文字/单图生世界、4D 动态时空控制与显式 3DGS/深度预测统一进同一 **14B 逐帧自回归扩散序列模型**。同时其与 [Causal-rCM](../../Video-Generation/%5BArxiv%202606.25473%20TR%5D%20Causal-rCM%20%28NVIDIA-%E6%B8%85%E5%8D%8E%29%20%E2%AD%90/) 都在自回归/因果视频蒸馏方向给出关键工程对比（`Double-sequence Teacher Forcing` + `Self-Gradient Forcing` 8 步蒸馏）。

---

## 一句话总结

**Atlas**（14B 参数，World Labs / 李飞飞组）把 **「3D 重建 ↔ 稀疏视图补全 ↔ 文本/单图世界生成」** 视作同一条件分布谱系的两端，用 **块因果（Block-Causal）单流自回归 Rectified Flow DiT** 统一对文本、尺度锚点、RGB 视图与深度图建模：配合对任意中心相机均严格 $\mathrm{SE}(3)$ 旋转平移不变且兼容 FlashAttention-4 与 KV Cache 的 **`RICE` 逐 patch 射线坐标系编码**、消除单图尺幅模糊的 **`Scale anchors`**、超越 `128`-帧训练上限至 `1,000+` 帧的 **Bit-Reversal / Hierarchical 分层滚动生成**，以及 `8`-步 `Self-Gradient Forcing` 蒸馏，在 `Mip-NeRF 360 / DL3DV-140` 2–128 视角、**Orbia** 世界生成基准（**85.8 总分 / 93.3 相机控制**）、7 项 3D 深度基准（**Atlas-3D `25.5` AbsRel**）、6 数据集 3DGS 与 4D 动态新视角生成中全面刷新 SOTA。

---

## 1. 核心思想：Reconstruction 与 Generation 是一条连续谱（§1–§2）

![Figure 1 Spectrum](./images/fig1-spectrum.png)

**Figure 1: Atlas 将 3D 重建与世界生成统一为输入约束强度不同的一维连续谱。** **该图说明**：学术界长期把稠密重建（3DGS/NeRF/VGGT）和开放生成（文生/图生视频）割裂成两套方法；Atlas 指出两者本质都是“从已有条件生成彼此一致的多视角图像”——当输入有 64 张标定图时，模型退化为高度受约束的精确重建（`a`）；只有 1 张图时（`b`），可见区重建、不可见区幻想补全；仅有文本时（`c`），完全释放多样性生成。由于抛开特定体素/网格/3DGS 归纳偏置，“带姿态时空视图”可直接用海量网络图像与位姿视频做大规模预训练。

---

## 2. 模型架构与核心技术创新（§3 & Appendices A–C）

### 2.1 单流自回归扩散架构与序列即任务（§3.1 & App. A.1–A.2）

![Figure 2 Sequence Tasks](./images/fig2-sequence-tasks.png)
![Figure A1 Token Sequence](./images/figa1-token-sequence.png)
![Figure A1 Annotated](./images/annotated/figa1-token-sequence-boxes.png)

**Figure 2 & Figure A1: “序列组合即任务定义”与完整单流 Token 化/分层处理/输出架构图（Appendix A.1–A.2）。** **该图说明**：形式化上，序列由 $N$ 个输入块 $\mathbf{b}_{1:N}$ 与 $M$ 个待生成块 $\mathbf{b}_{N+1:N+M}$ 组成，按块自回归分解 $p(\mathbf{b}_{N+1:N+M}\mid\mathbf{b}_{1:N})=\prod_i p(\mathbf{b}_i\mid\mathbf{b}_{1:i-1})$，每块内部采用 Rectified Flow（$z_t=(1-t)x+t\epsilon$）做 **$x$-prediction**：$\hat{\mathbf{x}}=f_\theta(\mathbf{z}_t, t, \mathbf{b}_{1:i-1})$，再还原速度 $\hat{\mathbf{v}}=(\mathbf{z}_t-\hat{\mathbf{x}})/t$（Loss 为带 $t_{\min}=0.05$ 截断的速度 MSE）。按 `Figure A1` 红框 `[1]`–`[3]` 拆解：
- **`[1]` 多模态统一 Token 化（`App. A.2`）**：文本用冻结 `Qwen3-4B-FP8`（取第 35/36 层隐状态，2560 维，至多 1024 token）加偏置/RMSNorm/2层 MLP 投影；尺度锚点 `(u, v, log z)` 用 64 频正弦特征 + 2 层 MLP 嵌成独立 token 块；图像经冻结 **`FLUX.2 VAE`** 以 `16×` 空间压缩（`128` 通道潜空间，**`256×256` 占 `256` token、`512×512` 占 `1,024`、`720×1280` 占 `3,600` token**）经线性层映射，生成块依次携带独立噪声等级 $t$。所有模态拼进单一序列，无批维度（Pack 打包）。
- **`[2]` 交替全局/局部块因果 `L` 层与并行层结构**：每个注意力头 128 维拆成 **`108` 维 RoPE（时间秒数 28 + 图像中心原点行 40 + 列 40）+ `20` 维 `RICE`**，噪声等级 $t$ 走全层共享 `adaLN-single`（仅 14B 就省掉每层 $3d^2=1.13\text{亿}$ 参数，仅占单层 1/4！）。为压缩原生 `460K tokens`（128 帧 `720×1280`）计算成本，**奇偶层严格交替全局（block-causal）与局部（仅块内注意力，128 帧下仅占 `12.6%` 前向 FLOPs）**。
- **`[3]` 去噪闭环与 KV 缓存**：积分回到 $t=0$ 得到干净 $\hat{\mathbf{x}}$ 后解码或再以 $t=0$ 重跑一遍前向写入各全局层 KV 缓存，供后续块直接条件使用。

![Figure A2 Parallel Layers](./images/figa2-layers.png)
![Table A1 Model Specs](./images/tablea1-arch.png)

**Figure A2 & Table A1: 并行注意力+SwiGLU 层结构与 Atlas-5B / 14B 架构规格表（Appendix A.1）。** **该图说明**：所有主实验使用 **Atlas-14B**（32 层、`d=6144`、`48` Query 头、`8` KV GQA 头、SwiGLU `3d=18,432`、每层 `428M` / 共 `13.7B`），消融实验使用 **Atlas-5B**（28 层、`d=4096`、`32/8` 头、`5.40B`），采用 `muP` 实现从窄模型到 14B 的超参零折损迁移。`Figure A2` 把 Attention 与 SwiGLU 并联共用同一输入 RMSNorm（合并进 `W_in`），虽让 SwiGLU 晚一层见到同层 Attention 输出，但可在多卡 Ulysses All-to-All 通信期间并发执行 SwiGLU GEMM，**单步提速最高 5%**（与 PaLM 不同，论文特意把 `W_in` 当两个 GEMM 发以精准藏通信！）。残差权重用 $\sqrt{1-2/L}$ 与 $\sqrt{2/L}$ 保持方差守恒，并在初始化将 Q 投影、调制末尾层、输出投影零初始化。

### 2.2 Block-Causal Mask、Double-Sequence Teacher Forcing 与非顺序滚动推理（§3.1 & App. A.5）

![Figure 3 Attention Masks](./images/fig3-attention-masks.png)
![Figure 3 Annotated](./images/annotated/fig3-attention-masks-boxes.png)

**Figure 3: 推理期 KV 缓存与训练期注意力掩码对照（`[1]` Inference / `[2]` Diffusion Forcing / `[3]` Teacher Forcing）。** **该图说明**：
- **`[1]` 推理（Inference）**：每去噪完干净块 $\mathbf{b}_4$ 立刻追加进 KV 缓存；相比双向视频扩散模型（需重算前面全部 Key/Value），Atlas 真正拥有恒定历史 KV 缓存能力。
- **`[2]` 扩散强迫（Diffusion Forcing）**：每块独立加噪并让 $\tilde{\mathbf{b}}_4$ 注意前面仍带噪的 $\tilde{\mathbf{b}}_{2,3}$，与推理期“条件全部干净”存在显著失配（详见第 4 节 Table 5：FLOP 匹配下全面落后于 Teacher Forcing）。
- **`[3]` 双序列教师强迫（Double-Sequence Teacher Forcing）**：将输出视图展开成 `2V - 1` 份（先放干净拷贝 $\mathbf{b}_{1:V-1}$，再放带噪拷贝 $\tilde{\mathbf{b}}_{1:V}$），令带噪块 $\tilde{\mathbf{b}}_i$ 只注意全部干净前驱 $\mathbf{b}_{1:i-1}$ 与自身 $\tilde{\mathbf{b}}_i$；全部 `V` 个视图均有监督。训练序列虽膨胀至最大 `920K tokens`（单个样本平均 `1.89×` DF 的 FLOPs），在等算力对齐下显著提升质量与分布贴合度。

![Figure 4 Rollout Orders](./images/fig4-rollout-orders.png)

**Figure 4: 任意顺序解码与超越 128-帧上下文的层次化滚动策略（Sequential / Bit-Reversal / Hierarchical）。** **该图说明**：传统视频模型只能按时间顺序生成（`Sequential`），远距离闭环必漂移。因为 Atlas 每块独立带坐标与相机编码，支持：① **位逆序（Bit-Reversal）**（如 `0, 4, 2, 6, 1, 5, 3, 7`）先定远距关键锚点，后续帧全变成插值问题；② **分层生成（Hierarchical Rollout）**：先用位逆序生成并永久 KV-cache 等间距关键帧（◇），再由区间内并行以 `{输入 + 全部关键帧 + 本段前序}` 生成细节段（每段互不注意、可独立重绘）。`Appendix A.5` Table A3–A4 证明 1024-帧远超训练长度的 360° 轨道下，全上下文 OOM/旋转误差飙至 **69.2°**、滑窗每步驱逐导致 KV 重复 commit 质量跌至 Q-SiT `0.771`、而 **Hierarchical Q-SiT 稳居 `0.970` 且速度最快（`0.472–0.580 s/view`）**。

### 2.3 RICE 相机编码、Scale Anchors 与 Atlas-3D（§3.2–3.3 & App. A.3–A.4, G）

![Figure 5 RICE](./images/fig5-rice.png)
![Figure A3 RICE Non-Pinhole Lenses](./images/figa3-rice-lenses.png)

**Figure 5 & Figure A3: `RICE` 逐 Patch 射线坐标系编码及非针孔畸变/鱼眼泛化（Appendix A.3）。** **该图说明**：
- **三大工程要求一次满足（App. A.3.1–A.3.2）**：① 全局 $\mathrm{SE}(3)$ 刚性不变（Theorem A1）；② 逐 patch 而非逐视图，天然支持任意畸变和鱼眼；③ **单 token 独立因数分解**（Proposition A2）——令每个 patch 带以光心为原点、$z$ 沿视线方向的局域坐标系 $T_i \in \mathrm{SE}(3)$，只做 $\tilde{\mathbf{q}}_i = \mathbf{q}_i T_i^{-1}$ 与 $\tilde{\mathbf{k}}_j = \mathbf{k}_j T_j^\top$，点积自然涌出相对变换 $T_i^{-1} T_j$，**100% 兼容黑盒融合内核 `FlashAttention-4` 且历史 Key/Value 一次编码永久进 KV 缓存**（反观 `MeRoPE`/`RayRoPE` 对每个 query 要重编码全部 key，无法缓存且训练比 RICE 慢 **11×**，手写融合核仍慢 `2.5×`！）。14B 版省略同样支持的 Value 反向传输以精简算力（Tab. 6）。
- **无相机零运算符 $S = \mathrm{diag}(1,1,1,-1)$（App. A.3.4）**：传统相对编码若对无相机视图传单位矩阵 $I_4$，会与同位姿静镜头完全混淆；置零会掐断所有相机通道梯度。RICE 独创仅在 Key/Value 侧乘行列式 $\det S = -1$ 的正交反射阵 $S$（$\tilde{\mathbf{q}}=\mathbf{q}, \tilde{\mathbf{k}}=\mathbf{k}S$）。Theorem A3 与 Lemma A4 证明真相机对 $\mathcal{E}$ 与 $S$ 之间的 Frobenius 距离严格 $\ge 2\sqrt{m}$（物理不可达），同时保持范数与完整梯度（$S^\top S=I$），完美支撑无标注图像混训与 `10%` Dropout 相机无分类器引导（CFG）。
- **尺度锚点 Scale Anchors（App. A.4）**：单张图天生丢失绝对物理尺度（3cm 微缩模型 vs 3m 实景像素全同）。Atlas 对每个样本在随机重缩放 $\log_2 \lambda \sim \mathcal{U}(-3,3)$（`64×` 跨度）的同时，从内部 SfM 取高置信点（逆深度方差 $\le 10^{-2}$），经最远点采样挑 `1–16` 个稀疏锚点 `(u, v, log z)` 嵌成前置块（推理单图用 `MoGe-2 + GeoCalib` 估算）。

![Figure B1 Training Masks](./images/figb1-train-masks.png)
![Table B1 Training Settings](./images/tableb1-train-settings.png)
![Figure B2 Branchless Flags](./images/figb2-branchless.png)
![Table B2 Token Flags](./images/tableb2-token-flags.png)

![Figure B3 Orders & Phases](./images/figb3-orders-phases.png)
![Figure B4 Phase 3 Variable Resolution](./images/figb4-var-res.png)
![Table C1 B200 Training MFU](./images/tablec1-training-mfu.png)

**Figure B1–B4, Table B1–B2 & Table C1: Atlas 训练工程底座、课程学习、变分辨率 Pack 与 B200 实测 MFU（App. B–C）。** **该图说明**：
- **无分支 `torch.compile` 静态计算图（`Fig B2 / Tab B2`）**：用 4 位整型 `Flags(IntFlag)`（`MODULATION / ROPE / CAMERA / NULL_CAMERA`）配合 `torch.where` 把条件计算移入张量参数（如 RoPE 设 0 旋转），让混合了文本、锚点、不同视图数与不同分辨率（Phase 3 引入 `720×1280` 关键帧与变分辨率剪裁段 `Fig B4`）的打包序列全用同一张编译图执行。
- **训练超参细节（`Tab B1`）**：以概率 `0.1` 专门采样纯噪声 $t=1$ 以直接监督推理起始点（`Tab H5` 显示仅此一招令 $t=1$ 验证损失直降 **13.6%**）；**不使用全景畸变校正（undistort）**，直接用真实 `Kannala-Brandt / Brown-Conrady` 原生镜头训练。数据采样经 7 类数据源、`5` 种视角序（Time/Interp/Keyframe+fill/Keyframe+time/Random，`Fig B3a`）与基于 $\bar{C}_{ij}\in(0, 0.5]$ 共视图的随机 DFS 路径采样。
- **系统优化达 `46%–61%` B200 MFU（`Tab C1`）**：HSDP + Ulysses 跨卡切 `921.6K` 大包（Phase 3 每 pack 24 卡）；权重矩阵乘全用 **MXFP8 CUTLASS 融合核**（`35% → 45%` MFU，训练 loss 仅升 `<0.2%`，Attention 保持 BF16）；直接把连续区间表喂入定制 `FA4` 前后向内核（把 `128` 视图掩码转化表从 `114 GiB` 砍至 `2.6 GiB`）；SwiGLU 产物重算 + 仅对局部层重计算激活（仅多花 `4.2%` FLOPs 即可把单包卡数减半推高 Phase 3 MFU 至 `47%`）。
- **少步蒸馏（App. B.5）**：后接 **Self-Gradient Forcing（SGF）** 从相位 3 权重蒸馏 **8 步**学生（支持无需推理期再跑 CFG 的 `CFG=2.5` 蒸馏、渐长课程 `16→32→48→64` 帧、并用 Critic 第 12/16/20 层特征做序列级 Logistic 对抗判别器）。
- **Atlas-3D 后训练（§3.3 & App. G）**：在 `~800k` 实拍/合成深度序列上训 4 阶段（144 卡约 1 周）：跳过 VAE 直接在像素空间按 `16×16` 块回归单步 log-depth + 置信度 $c_i=1+\exp(s_i)$ + 梯度匹配损失（因实测深度大量空洞若过 VAE 会污染有效像素），配合 **二遍 Scheduled Sampling**、推理期上下文置噪滤除低置信度（$c<5$）及 `EoMT` 天空像素（`Fig G1`）、并反投影出每像素 `3DGS` 支路（支持先把输入图密集化 `2×` 再拟合高斯）。

---

## 3. 核心实验对比与消融分析（§4–§5 & Appendices E–K）

### 3.1 从稀疏到稠密的新视角合成：2 至 128 视图全面跨界领跑（§4.1 & App. E）

![Figure 6 Sparse View Synthesis](./images/fig6-sparse-nvs.png)
![Figure 7 Sparse to Dense Reconstruction](./images/fig7-sparse-to-dense.png)

**Figure 6 & Figure 7: 两视图极稀疏对比与 2–128 视图全谱系重建曲线（Mip-NeRF 360 & DL3DV-140）。** **该图说明**：论文重点纠正评估误区——极稀疏视角下只取均值模糊的回归法也能骗高 PSNR（例如 `LagerNVS` `14.9` PSNR 但糊成一团 LPIPS `0.612`），因此以 **VGG LPIPS↓ / DISTS↓ / MIND↓** 为主指标。`Figure 7` 与 `Table E6` 展示惊人统一度：此前扩散法（`RoGe`, `GenRec`）过 16–32 张输入反而因矛盾与细节塌缩而越增越差，单场景优化（`3DGS-MCMC`, `Mip-Splatting`, `Zip-NeRF`）低于 16 张直接崩坏；**Atlas 从 2 张一路单调下降至 128 张全面领跑（Mip-NeRF 360: `0.437 → 0.149` LPIPS；DL3DV-140: `0.355 → 0.114` LPIPS）**，既超最强生成/前馈模型，又在稠密端追平甚至打败 3DGS-MCMC / Mip-Splatting / Zip-NeRF。

### 3.2 Orbia 世界生成基准与「静帧基线」洞察（§4.2 & App. F）

![Table 1 Orbia Benchmark](./images/table1-orbia.png)
![Table 1 Annotated](./images/annotated/table1-orbia-boxes.png)

**Table 1: Orbia 720 例世界生成基准（480 段 357 帧 + 240 段 961 帧，720p @ 16 FPS，单图输入 + MoGe-2 深度锚点，16 关键帧分层滚动）。** **该图说明**：
- **`[1]` Text & Action 条件模型**：`Cosmos3-Super` / `MiniMax-H3` / `Genie3` 等视频画质与 3D 静态一致较高，但因相机根本不怎么按轨迹动，`Cam Ctrl` 最高仅 `43.2`（Text）与 `60.5`（Action），本质是在牺牲可控性换“不穿帮”。
- **`[2]` 专业 Camera 条件世界模型**：`WorldCrafter-Fast`（80.9）、`SolarWM-H3`（76.8）、`Lyra2`（75.1）、`GEN3C`（72.4）明显拉高相机跟随与保持力，但长回归闭环回看起点的坚持度与时序稳健仍有上限。
- **`[3]` Atlas（85.8 Overall）**：在 **相机控制 `93.3`（+7.5）、内容持久 `90.9`（+6.1）、输入保真 `83.6`（+5.4）、时序稳定 `91.1`（+4.3）** 四大世界核心维断层夺冠，画质 `77.0` 亦居所有相机/动作控制模型前列。
- **审稿级额外贡献（`App. F`）**：作者发现 Orbia 官方旧评测器用数据集先验内参对比从生成视频重估出的 3DGS 渲染帧导致误杀，为其提交修复按估算内参评分并重跑 24 个有公开视频的基线；同时直接揭穿一个有趣漏洞——简单把输入图原封不动复制 961 遍的 `Static input` 基线虽只有 `19.0` 相机控制分，却能在“内容持久 `98.9` / 3D 一致 `93.0` / 画质 `80.2`”反超全场拿 `69.0` 总分，警示多轴基准必须联合判读控制率。

### 3.3 显式 3D（深度 / 3DGS）与 4D 动态时空控制（§4.3–4.4 & App. G, J）

![Table 2 Depth Estimation](./images/table2-depth.png)
![Figure 8 Pretraining for Depth](./images/fig8-depth-pretraining.png)
![Table 3 Gaussian Splats](./images/table3-splat.png)
![Table 4 4D Dynamic](./images/table4-4d-dynamic.png)

**Table 2–4 & Figure 8: Atlas-3D 多视图深度、3D 高斯泼溅与 4D 动态时空合成结果。** **该图说明**：
- **7 项深度估计全胜（`Table 2`）**：有 GT 相机时 **Atlas-3D 均值 AbsRel×10⁻³ `25.5` 在 7 个数据集上全部碾压专精模型**（`π3X` 29.1、`DA3` 39.8、`MapAnything` 47.3）；无相机时仅接 `VGGT-Ω` 位姿亦达 **`33.8`**，超越 `π4`（34.3）、`π3`（35.7）、`VGGT-Ω`（38.2）及同类生成统一模型 `UGG`（229）。`Figure 8` 在匹配算力下证明 **T2I+NVS 预训练显著优于纯 T2I，更遥遥领先从零训练**（`0.0630 vs 0.0877 vs 0.136`）。
- **3D 高斯重建与「视图加密」（`Table 3`）**：6 数据集 4–16 视角下 Atlas-3D 均值 `0.293` LPIPS 已超全部前馈高斯模型，先由自身多生一倍新视角再用 `Atlas-3D` 做 **2× View Densification** 进一步降至 **`0.284`（DISTS `0.0987`）**；但直接不转显式高斯而做 **Atlas 直接视图合成能低至 `0.188`（DISTS `0.0599`）**，清晰量化了显式 3D 中间表示的“速度/引擎兼容性 vs 极值画质”折衷。
- **4D 动态时空控制（`Table 4`）**：无论是高共视（`90.7%–92.8%`）的重建榜 `Cam×Time` **`0.189`** / `NVDynScene` **`0.236`**，还是低共视（`28.2%–69.9%`）的动态生成榜 `DyCheck` **`16.2`** MIND / `AnyViewBench` **`36.4`** MIND，Atlas 均大幅领先 4D 专精重建、`GEN3C/Holo4D/Vista4D` 几何重投影方法及直出视频基线。

### 3.4 关键机制消融与对数线性缩放规律（§5 & App. H, K）

![Table 5 AR Training Ablation](./images/table5-ar-training.png)
![Figure 9 Long Rollout Fidelity](./images/fig9-long-rollouts.png)
![Table 6 Camera Conditioning](./images/table6-camera-cond.png)
![Table H2 Intrinsics Complexity](./images/tableh2-intrinsics-complexity.png)

![Figure 10 Covisibility & Prompt Diversity](./images/fig10-covisibility-diversity.png)
![Table 7 Scale Anchors](./images/table7-scale-anchors.png)
![Figure 11 Data & Sampling](./images/fig11-data-sampling.png)
![Figure 12 Pretraining Scaling](./images/fig12-pretraining-scaling.png)

**Table 5–7, Table H2 & Figures 9–12: 自回归训练范式、长程策略、`RICE` vs 11 种相机编码、尺度锚点与预训练算力缩放律。** **该图说明**：
- **Teacher Forcing > Diffusion Forcing（`Tab 5`）**：FLOP 匹配后，双向 upper bound（`0.280`）无法 KV Cache；直接用 Teacher Forcing（`0.311` / MIND `5.84`）全面打败 Diffusion Forcing（`0.319` / MIND `6.83`）且省掉双向转因果的两阶段流程。
- **`RICE` 统治 11 种相机编码与畸变泛化（`Tab 6 / Tab H2`）**：不仅在常规针孔四基准取得最低旋转误差 **`6.29°`**、平移误差 **`0.0125`** 与 LPIPS **`0.391`** 且 `100%` 兼容 `FA4`；在仅用 `256×256` 针孔训练的零样本泛化阶梯表 `Table H2`（跨越宽高比变化 Easy、`1.5–2.1×` 变焦 Medium、到 `-0.25` 桶形畸变及鱼眼 Hard）上，**RICE 旋转误差稳在 `2.12°–2.78°`、LPIPS 稳居全部编码第一**，拿掉相机 CFG（`6.29°→9.71°`）立刻严重退化。
- **尺度锚点消融（`Tab 7 / Tab H6`）**：单视角下 `Scale anchors` 把 DL3DV 尺度失败率（`>1.5×` 或 `<1/1.5×` 偏差）从 **50% 暴砍到 2%**、尺度误差压低超 10 倍（`0.788 → 0.0682`），4 视角以上因视差自身定尺作用收敛。
- **数据构造比纯堆数据更猛（`Fig 11b`）**：固定 `T2I + DL3DV + RE10K` 数据集，从「无位姿顺序帧（`0.551`）」逐步加上预训练直接带位姿（`0.373`）、独立随机裁剪（`0.369`）、共视图路径采样（`0.352`）、打乱帧序（**`0.330`**）——**一滴新数据未加，仅仅改采样与序列构造就降了 `0.221` LPIPS**；引入海量网络视频进一步压至 `0.314`。
- **对数线性预训练缩放未见顶（`Fig 12 / App. K`）**：从 `2.5%` 到 `100%` 预训练 token 数，重建（`0.484 → 0.254`）与 Orbia 生成（`67.2 → 83.4 → 85.8`）保持干净对数线性下降/爬坡，10% token 时即超越全部既定基线。

### 3.5 局限性（§5）
1. **交互式流式实时探索尚未打通**：分层与位逆序需要提前知道全部目标相机路径；若改成交互式未知路径流式生成仍需回退滑窗或空间检索上下文，且长滚动下的自回归漂移虽受 SGF 与分层缓解但尚未根除。
2. **图像 VAE 带来高频帧间闪烁**：使用单帧 `FLUX.2 VAE` 使高 FPS 生成仍存轻微闪烁（对比时空视频 VAE）。
3. **只读输入位姿不联合外推估姿**：unlike `VGGT-Ω` / `π3`，Atlas 必须吃入相机位姿（或先经外置位姿估计器）而不能从纯无标定像素端到端反解相机位姿。

---

## 对我们的用处

1. **做多模态/空间序列大模型（如 VLA 世界模型 / 交互式环境模拟器）的最佳结构参考**：`Block-Causal` 交替全局/局部 + `Double-Sequence Teacher Forcing` + `Flags` 无分支动态包编译直接解决“变视图数 × 变分辨率 × 多任务统一 KV 缓存与高 MFU 训练”难题。
2. **若需要跨相机内参/鱼眼/变分辨率的相对位姿注意力编码**：`RICE` 把 4×4 刚性变换做逐 token 独立因数分解（`q T_i^{-1}`, `k T_j^T`）并引入 $\det S=-1$ 的不可达反射空算符处理缺失位姿/CFG，既比 `Plücker Raymap` 严格 $\mathrm{SE}(3)$ 不变，又比 `MeRoPE`/`RayRoPE` 快 `2.5×–11×` 且原生喂 `FA4`，是物理世界与具身视觉模型替代绝对射线图的理想即插即用模块。
3. **给评测设计敲响警钟**：`Table 1 / App. F` 的 `Static input` 原地不动对照直接演示了“不跟随控制指令反而刷爆一致性分数”的评测死角；任何评价受控世界模型的工作都应固定附上静止/平凡基线作对照。

---

## BibTeX

```bibtex
@article{park2026atlas,
  title   = {Atlas: Autoregressive View Synthesis from Reconstruction to Generation},
  author  = {Park, Keunhong and Johnson, Justin and Mildenhall, Ben and Bhamidipati, Panini and Bunk, Jason and Chen, Minhao and Chen, Zeyi and Cheng, Jen-Hao and Desai, Karan and El Banani, Mohamed and Garg, Raghav and Gupta, Nikunj and Lin, Winnie and Liu, Baqiao and Miller, Bailey and Qian, Eryn and Schwarz, Katja and Somepalli, Gowthami and Wendler, Chris and Wu, Chao-Yuan and Ye, Chongjie and Zhang, Hao and Zhuang, Bingbing and Li, Fei-Fei and {Atlas Team}},
  journal = {arXiv preprint arXiv:2612.12474},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.12474}
}
```
