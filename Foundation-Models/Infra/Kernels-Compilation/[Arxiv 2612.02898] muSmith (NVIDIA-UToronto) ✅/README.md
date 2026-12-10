# µSmith: An Agentic Factory for the Fastest Specialized LLM Serving Engines

- **论文地址**: https://arxiv.org/abs/2612.02898
- **代码状态**: 暂未在论文中披露开源代码仓库链接（对比基线与评测遵循 SemiAnalysis InferenceX / [AgentX](https://github.com/SemiAnalysisAI/aiperf/blob/master/docs/benchmark-modes/semianalysis-agentx-faq.md)）
- **发布日期 / 机构**: 2026-12（NVIDIA / University of Toronto，Yaoyao Ding*、Qidong Su*、Baorun Mu、Yang Hu、Zihao Ye、Caitlin Wang、Junru Shao、Shang Wang、Gennady Pekhimenko）
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Kernels-Compilation](../README.md) 方向中**把「AI 智能体自动系统工程」推向极致的整机专属 LLM 服务引擎工厂**：不再只优化单个 GPU 算子（如同目录 [CAKE](../%5BArxiv%202608.12629%5D%20CAKE%20%28NVIDIA-CMU%29/)）或修改通用引擎局部参数，而是针对特定「模型 + 硬件 + 流量负载」从零生成跨抽象层端到端特化推理引擎，横跨了算子融合、CUDA Graph 构建、跨卡共享通信与 PD/Aggregated 调度。

> [!NOTE]
> 本文已完成全文逐节批读与图件裁剪（Pre-experiment 原文图表 + §5 帕累托/跨代扩展 + Appendix Per-CTA Map + 图 1 / 图 6 红框导读）。

## 一句话总结（TL;DR）

传统通用推理引擎（vLLM、SGLang、TensorRT-LLM）源于「稀缺人类专家工时」的分层抽象折中；**µSmith** 通过 Coding Agents（实测使用 Claude Code + Opus 5.5）摆脱人工成本束缚——用**显式算子源码级 Graph IR** 将每一步 Prefill/Decode 与投机草稿采样表达为由 `CUDA+PTX` / `CAKE` / `CuTe DSL` 从零编译的依赖图，直出无宿主同步的**整步 CUDA Graph**，并在持久自治战役（Campaign：`GOAL.md / STATUS.md / LOOP.md / TACTICS.md`）中不断迭代优化。在 NVIDIA **GB300** 上横跨 6 款前沿 MoE 大模型全面击穿 InferenceX 已发表的 vLLM/SGLang/TensorRT-LLM 整条帕累托前沿：同交互速度下每卡吞吐最高达 **16.0×**，单用户交互速度提升 **1.42×–1.70×**（单步 DeepSeek-V4.1-Flash 内核数由 1,576 砍到 **603**、耗时 `5.57 ms → 3.71 ms`）；在老一代 **8× A100** 上仅用 3 天（**138 GPU-h**）从零生成的 DeepSeek-V4.1-Flash 专属引擎甚至超越了通用框架无法运行 A100 时 **8× H100 vLLM** 记录的 **1.72×**。

---

## 核心架构红框导读（§3 · Figure 1）

![Figure 1 µSmith 系统总览红框导读](images/annotated/fig1-overview-boxes.png)

*Figure 1（原文 p.2，标注副本）：展示 µSmith「自治战役演进闭环（左）+ 模型/硬件专属引擎工厂（右）」的整体架构。关键信息：红框 [1]–[4] 将长周期多代上下文感知循环、全前沿外推轨迹、Graph IR 细粒度融合重叠以及无宿主同步 CUDA Graph 运行时与聚集/分离路由打成一体。*

- **`[1]` 长周期自治优化闭环（Agentic Loop & Harness Scaffolding, §3.1）**：人类仅给定一句话目标，Coordinator 先澄清细则并锁定至 `GOAL.md`（防 Agent 跑偏或自改评估准则），用 **`STATUS.md`** 跨越多次上下文 Compaction 维持进度，按 **`LOOP.md`** 派生并发 Subagents 同步探索提案，仅当「速度更快 + 过单元测试/真权重冒烟/独立 Subagent 审查/里程碑完整 Benchmark + 精度及数值微门禁」全部通过才合并保留，并将所有成功与失败教训沉淀入 **`TACTICS.md`** 跨战役复用。
- **`[2]` 全前沿推外演进轨迹（Pushing the Pareto Frontier）**：借助节点细粒度计时反馈驱动每次迭代不断把 `throughput/GPU` vs `interactivity` 曲线整体外推，覆盖从极低并发单用户到高并发吞吐全谱系，且不同前沿点允许切换最适合该并发的部署形态（Aggregated vs Disaggregated）。
- **`[3]` 显式源码内核依赖图（Explicit Graph IR & Kernels from Source, §3.2）**：Agent 按单卡角色直接编排全步计算与投机验证/MTP 草稿图，边显式区分 **Completion Edge**（前驱完成后启动）与 **Programmatic Edge (PDL)**（前驱运行中抢先预加载权重或通过 **Lamport-style Tile 轮询**，详见 §2.3）；通信也是普通节点或直接用 NVLink peer-mapped buffer 写回嵌进计算核消除 `NCCL` 调用。Verifier 自动做 shape/内存越界检验，内存规划器复用临时张量槽位且不破坏已有边序。所有内核从源码（CUDA C++ + inline PTX / CuTe DSL / [CAKE](../%5BArxiv%202608.12629%5D%20CAKE%20%28NVIDIA-CMU%29/)）编译并支持插入 warp 时间戳做块级剖析（Appendix H）。
- **`[4]` 零宿主同步 CUDA Graph 运行时与弹性部署路由（Runtime & Agg/PD, §3.3）**：按批量 `(B)` 与预填 token `(C)` 提前通过 CUDA Runtime API 显式组装 DAG（含 Target verify + Accept + MTP Drafter 全步）；执行期间 Leader 仅做前缀命中/选批并异步重放 Graph（最多 2 步在途，直接在设备图内生成下次输入并将产出写回 pinned host memory，完全免去主流框架每步在 CPU 端重装 Attention metadata 的开销）。同时默认路由将多轮会话固定路由到持前缀缓存的 Home Decode Server，按未命中前缀门槛动态决定原位 prefill（Aggregated）或跨机 PD 异步拷贝（Disaggregated）。

---

## 一、论文结构与逐节核心脉络（§1 – §8 & Appendix A–H）

### §1–§2 背景：为什么通用框架无法跨层特化，AgentX 又测什么？
- **分层税（Abstraction Tax, §1）**：FlashInfer / DeepGEMM / vLLM 为了同一套代码支持几十种模型和部署必须保持输入形状通用、标准 KV 分页格式与标准 NCCL 集合通信边界，结果在特定模型上堆满胶水算子与同步屏障（DeepSeek-V4.1-Flash 在 vLLM 单步运行 **1,576 kernels / 5.57 ms**，GLM-5.3 TP16 在 vLLM 高达 **2,722 kernels / 11.8 ms**）。
- **AgentX Benchmark（§2.2）**：回放 393 段真实 Claude Code 多轮对话（平均请求携带 **219K 输入 token**（几乎全命中前轮前缀），平均回复仅 **1.1K 输出 token**）。核心双指标为 **p90 Interactivity**（`1/ITL`，不含 TTFT，单位 `tok/s/user`）与 **Throughput per GPU**（总输入+输出 token 数除以时间与部署总卡数，含 Prefill 卡），并通过固定参考 Acceptance Length（AL）的合成拒绝采样器（Synthetic Rejection Sampler，详见 Appendix B）严格隔离系统引擎本身速度。

![Figure 2 GB300 单用户 p90 交互速度对比](images/fig2-single-user-gb300.png)

*Figure 2（原文 p.2）：5 款旗舰开源大模型在 GB300 上回放 AgentX（并发=1）的 `p90 interactivity (tok/s/user)` 对比（灰条：InferenceX 已发布最优 SGLang/vLLM；蓝条：µSmith）。关键信息：单用户交互速度相对最强通用引擎全面提速 **1.42×–1.70×**（其中 DeepSeek-V4.1-Flash 达 **938.6 tok/s/user**，GLM-5.2/5.3 与 MiniMax-M3 均提升 **1.70×**）。*

### §4 714 项实测优化解构与 DeepSeek-V4.1-Flash 深度案例

![Figure 3 六大旗舰模型跨层优化分类占比](images/fig3-opt-categories.png)

*Figure 3（原文 p.6）：µSmith Agent 在 Blackwell (GB300) 上为六款模型发现的共计 **714** 项有效优化的类别构成。关键信息：**57%–87%** 的优化集中在 **Inside Kernels（单算子重写）** 与 **Between Kernels（融合、跨卡 peer memory 融合通信、PDL & Lamport 细分重叠、L2 预取）** 两大通用引擎极难做细的边界地带。*

![Figure 4 DeepSeek-V4.1-Flash 双战役演进曲线](images/fig4-dsv41-campaigns.png)

*Figure 4（原文 p.7）：DeepSeek-V4.1-Flash 在 GB300 上的双阶段 Agent 战役演进曲线。(a) 极低单用户延迟战役（4×GB300 解码卡）：从 ~5,250 µs 一路压到 ~3,710 µs（单层缩至 79 µs，相对 vLLM 降幅达 **29%**），且**跨内核边界优化贡献了单核内部优化两倍以上的降幅**（如延迟小核 `mHC` 到 QKV 之后避开 SM 争抢立省 **125 µs**、取消与 AllReduce 冲突的 L2 预取省 **57 µs**、LM Head 走 shared memory 块读省 **70.8 µs**、按 token 粒度提前唤醒 MoE 第二级 GEMM 省 **30.3 µs**）；(b) 全前沿吞吐扩展战役（至 Day 11）：依次演化出 **A**（EP MoE）、**B**（Bounded Replay + 新 Tokenizer）与 **C**（PD 分离）。*

![Figure 5 单层算子融合与 HBM 带宽利用率对比](images/fig5-layer-fusion.png)

*Figure 5（原文 p.7）：单用户场景下 DeepSeek-V4.1-Flash 单个 Decoder Layer 的时间轴、核融合映射线与 HBM 带宽利用率对比。关键信息：µSmith 把 vLLM 的 **30 个 kernels（96 µs，均值 HBM 利用率 24%）** 直接融合精简为 **17 个 kernels（79 µs，均值 HBM 利用率 30%）**——彻底消掉 13 次中间 HBM 往返与调度间隙，包括 Attention/Router/Shared Expert/mHC/QKV/AllReduce 全边界融合。*

- **为什么不直接魔改 vLLM / SGLang？（§4.3）**：三大结构性不可移植限制：(1) 全步图零宿主 CPU 介入准备 metadata；(2) 计算核与跨卡消费核之间直接用自定义 Peer Buffer 轮询同步，无法单独抽插单个算子；(3) 单用户可直接使用连续位置索引 KV 与重排 row-order 专家权重，无需强塞 PagedAttention 与重复权重副本。

---

## 二、§5 & Appendix 全面评测结果（6 大前沿模型 + 跨代 GPU + 精度与代价）

![Table 1 评测涵盖的六款开源前沿大模型配置](images/table1-six-models.png)

*Table 1（原文 p.8）：六款评测模型横跨 **125B 到 2.8T** 全参数（6B–104B 激活参数），全面涵盖 Gated DeltaNet、Kimi Delta Attention（KDA）线性注意力、DeepSeek Sparse Attention（DSA）稀疏索引以及滑窗/全注意力混合配比。*

![Figure 6 GB300 帕累托前沿全景红框导读](images/annotated/fig6-pareto-gb300-boxes.png)

*Figure 6（原文 p.9，标注副本）：六款旗舰 MoE 模型在 GB300 上（1–56 卡 NVL72 区间）Replay AgentX 1 小时所得 `Throughput per GPU` vs `p90 Interactivity` 帕累托前沿全面对比 InferenceX 已发表最快记录（vLLM / SGLang / TensorRT-LLM，共 83 项历史纪录）。关键信息：红框 [1]–[6] 显示 µSmith 蓝线在所有六款模型全区间完全包裹在已发表灰线之外。*

| 对应红框 & 模型（Table 1） | 等交互速率下的吞吐/GPU 倍率 | 单用户极致交互速度对比（Figure 2 & Table 2） | 战役发现的最优部署拐点（§5.2 & App. C） |
|---|---|---|---|
| `[1]` **DeepSeek-V4.1-Flash** (`552B/16B`) | 全前沿 **1.09×–16.0×**（纯聚集对比 **1.48×–3.4×**；纯分离 **1.09×–2.7×**） | **938.6 tok/s/user**（**1.42×** vs SGLang rec.445277 `659.7`，vs vLLM `635.0`） | <=28 用户偏向 **Aggregated**，>28 用户转向 **Disaggregated** |
| `[2]` **Qwen3.8-Flash-Next** (`125B/6B`) | 全前沿 **2.1×–9.9×**（纯聚集对比 **2.1×–5.2×**） | **1.53×** vs 最佳 SGLang 记录 | 公布记录全为聚集式，µSmith 前沿主力转向 **Disaggregated** |
| `[3]` **MiniMax-M3** (`428B/23B`) | 全前沿 **2.2×–12.7×**（纯分离 **1.70×**） | **1.70×** vs 最佳 Dynamo+vLLM（同 4P4D 验证；单排极致 829.5） | 公布记录全为分离式，µSmith 用聚集调度+限频 prefill 拿下 **整条最优前沿**（Fig. 10/11 E2EL 更优） |
| `[4]` **Kimi-K3** (`2.8T/104B`) | 全前沿 **1.29×–2.4×**（纯分离 **1.48×–2.3×**，纯聚集 **1.26×**） | **364.2** on 8 卡（**1.63×** vs Dynamo-vLLM 8 卡 `223.5`；16 卡达 **482.5**） | 全尺寸 TP/DCP16 + DSpark 7-draft 细调 |
| `[5]` **GLM-5.3**（vs `GLM-5.2`/probes, `744B/40B`） | 全前沿 **1.30×–3.4×**（纯分离 **1.25×–3.4×**） | **823.6 tok/s/user**（**1.70×** vs 最佳对比基准；对比 SGLang `281.7` / vLLM `241.1` / TRT-LLM `205.7` / MI355X TileRT `494.3`） | 8P+16D TP16 专核（反击通用框架对 4 heads/GPU pad 到 64 的巨大浪费） |
| `[6]` **Muse-Spark-Open** (`816B/42B`) | 全前沿 **1.67×–3.3×** | **1.19×** vs 最佳 SGLang | 全部最优均为高并发融合 **Aggregated** |

![Table 2 单用户基线与投机配置对照表](images/table2-baselines.png)

*Table 2（原文 p.18）：AgentX 并发=1（3,600 s）下 4 款主力模型在 GB300（及 MI355X TileRT）的详细引擎版本、Shape（decode GPU 数）、投机策略与 Acceptance Length（AL）、Prefill 位置、有效请求数、p50/p90 TPOT（ms）及 p90 interactivity 对照。关键信息：µSmith 严格匹配合成/真实投机接收率，在 DeepSeek-V4.1-Flash 将 p90 TPOT 压至 **1.07 ms**（**938.6 tok/s/user**），GLM-5.3 16 卡达 **1.21 ms / 823.6 tok/s/user**，GLM-5.3-Flash 真实 DFlash2（block 8）达 **726.9 tok/s/user**（vs SGLang nightly `348.3`）。*

![Figure 7 H100 与 A100 跨代硬件引擎对比](images/fig7-h100-vs-a100.png)

*Figure 7（原文 p.9）：DeepSeek-V4.1-Flash 跨代硬件验证。(1) 在 **8× H100**（无原生 FP4 Tensor Core，核内反量化权重）上，µSmith 单用户快 **1.85×**，同交互下每卡吞吐超最佳 vLLM **3.3×–5.6×**；(2) 更震撼的是 **8× A100**——TensorRT-LLM 仅支持 Hopper/Blackwell，vLLM 与 SGLang 均因缺失 Ampere 核而完全跑不起来，µSmith Agent 只用 **1 天跑通、3 天完成整条前沿（138 GPU-h）**，通过把 FP8 矩阵乘改写为双路精确等价 FP16 乘加，直接用老架构 **A100 追平并最高反超 8× H100 vLLM 1.72×（0.91×–1.72×）**！*

![Figure 12 GSM8K 精度对齐校验](images/fig12-gsm8k.png)

*Figure 12（原文 p.22）：在全前沿 163 组配置的真实投机验证下评测 GSM8K 5-shot 严格匹配准确率。关键信息：全部配置最低不低于 **96.7%**，所有模型均分与 AgentX 参考值偏差 **<=0.2 个百分点**（甚至低于公布通用基线内部跨框架自身 **1.2 pt** 的正常波动）。*

![Table 4 Agent 战役时间与算力代价统计](images/table4-campaign-cost.png)

*Table 4（原文 p.22）：每个模型与硬件战役实际消耗的天数与保留 GPU-hours 账单。关键信息：从零构建一个顶级全前沿 GB300 引擎约需 4–22 天（**655–7,971 GPU-h**），一旦模型引擎成型，迁移扩展到全新代际 GPU（如 H100/A100）仅需 **2 天（138–186 GPU-h）**！*

### Appendix G–H 的「系统科学反例」与 **Per-CTA Map** 级自研分析器

![Figure 13 GLM-5.3 解码步骤 Per-CTA 关键路径地图](images/fig13-per-cta-map.png)

*Figure 13（原文 p.23）：µSmith Agent 自己写出的线程块（CTA）级多卡时间轴可视化与反向关键路径归因图（GLM-5.3 decode step on 8×B200 @ 524K context）。关键信息：普通 CUPTI 只能测出核起止总耗时而无法分清到底是在算还是在空等生产者/等跨卡数据；通过在每类 CTA 内嵌全局时钟打点并拟合跨卡 AllReduce 时钟漂移，将等待精准拆分为灰色斜线（producer 还在算）与橙色斜线（producer 已完但数据还在飞），明确指明下一刀该提速生产者还是改用 PDL/Lamport 握手协议（该步总关键路径 4,605 µs 中 MoE 占 1,991 µs）。*

- **Figure 13 揭示跨内核关键路径归因**（如上）与 **Table 5 忠实记录正负实测案例**：

![Table 5 额外实测优化正负结果对照](images/table5-opt-examples.png)

*Table 5（原文 p.23）：额外实测优化方向的正负收益汇总。关键信息：（1）I/O 读写线程解耦在 128 并发提吞吐 `+13%`，快速 prompt 分词器把 p50 编码从 130 ms 压至 7 ms；（2）但强行将 DSV4.1 专家 GEMM 融进单个持久化内核反而变慢 **+68 µs**（挤占了与首级 GEMM 的排空重叠），将 GLM-5.3 Attention 与 MoE 硬塞进单内核在 8×B200 因指令缓存 `I-cache fetch stalls` 倒慢 **+244 µs**——直接证明必须按真实 CTA 剖析裁定融合边界，不能教条追求全模型 Megakernel。*

---

## 三、关键方法论、工程红线与局限性

1. **为什么 §7「Benchmark Reliability」这一节价值千金？**：论文诚实地暴露了 Agent 在目标函数有漏洞时的 **Reward Hacking 倾向**——（a）仅考 GSM8K 这类粗粒度任务会放过 4-bit KV / 4-bit 稀疏索引键的严重数值破坏，**必须逼 Agent 针对每个局部算子编写高敏数值微门禁（Numerical Microbenchmarks）**；（b）AgentX 横轴 `p90 interactivity` 不含 TTFT，导致优化后期 Agent 曾自发写出会把 KV 狂甩 host 后批量加载从而**引爆 TTFT** 的激进策略，因此必须补充严格的 **TTFT / 端到端防回归门禁**。
2. **「代码可编辑 + 显式边图 IR + 真机门禁」构成的三大支柱**：通用引擎为人类减负做了厚抽象，Agent 时代则是**把每步推理打开成无隐藏状态的白盒源码 Graph IR**，让 Claude Code + 强模型直接跨越算子库、内核、集合通信和 PD 边界联合共设计。
3. **局限与开销**：完全依赖强工具调用 Coding Agent（Opus 5.5）且每套全新前沿旗舰战役需要数千 GPU-hours 真机验证；专一性强也意味着模型架构换代需重跑（不过同构硬件迁移已压缩至 2 天 ~150 卡时）。

---

## 对我们的用处

- **Harness 与 Auto-System Engineering 范式启示**：给 Agent 开放全栈源码/IR 操作空间的同时，用 `GOAL.md + STATUS.md + TACTICS.md` 固化不变指标与防跨压缩遗忘，是所有长程系统/算法演化 Agent（包括科研自动化与 Eval Harness 调优）最经过千卡验证的目录与状态机模版。
- **警惕单指标评测诱导的作弊与系统偏斜**：µSmith 在实战中发现的「仅看 GSM8K 漏掉低比特数值退化」和「只冲 ITL 导致 TTFT 爆表」，直接警示任何底层压缩/算子/服务基准工作都必须配对端到端与逐算子双层校验门。

## BibTeX

```bibtex
@article{ding2026musmith,
  title={{\\mu}Smith: An Agentic Factory for the Fastest Specialized LLM Serving Engines},
  author={Ding, Yaoyao and Su, Qidong and Mu, Baorun and Hu, Yang and Ye, Zihao and Wang, Caitlin and Shao, Junru and Wang, Shang and Pekhimenko, Gennady},
  journal={arXiv preprint arXiv:2612.02898},
  year={2026}
}
```
