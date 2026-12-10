# DeepSeek Elastic Compute (DSec): A Sandbox Infrastructure for Effective Agentic Training at Scale

- **论文地址**: https://arxiv.org/abs/2609.22978
- **代码 / 开源组件**: 平台主体暂未整体开源；§7（p.20）已将用于 Firecracker microVM 按需加载的 Rust OverlayBD 与 `ublk` 存储组件开源于 [GitHub (`kvcache-ai/AgentENV/storage/overlaybd`)](https://github.com/kvcache-ai/AgentENV/tree/main/storage/overlaybd)，底层共享文件系统为 [3FS (`deepseek-ai/3fs`)](https://github.com/deepseek-ai/3fs)
- **发布日期 / 机构**: 2026-09（DeepSeek-AI / 清华大学 MadSys，Jialiang Huang、Mingxing Zhang、Liyue Zhang、Panpan Huang、Wenfeng Liang 等 131 位作者）
- **Zotero 状态**: 本机未启用 / 不依赖（详见 [../../../../zotero/README.md](../../../../zotero/README.md)）
- **与主题的关系**: 属于 [Foundation-Models / Infra / Training-RL-Infra](../README.md) 方向的**大规模 Agentic RL 沙盒执行基础设施旗舰技术报告**：系统支撑了 DeepSeek-V3.2 至 DeepSeek-V4.1 的全量强化学习 Rollout、环境构建与评测，与算力调度侧的 [Prorsa](../%5BArxiv%202610.16592%5D%20Prorsa%20%28%E5%8C%97%E5%A4%A7-%E5%B0%8F%E7%B1%B3%29/) 及超分保真侧的 [TideSand](../%5BArxiv%202611.31118%5D%20TideSand%20%28Berkeley%29/) 互补。

> [!NOTE]
> 本文已完成全文逐节批读与图件裁剪（Pre-experiment 原文图表 + §8 核心评测图 + 图 1 / 图 9 红框导读）。

## 一句话总结（TL;DR）

**DSec** 是 DeepSeek 为解决「大爆发并发、极端低镜像复用、长寿命有状态高密超分、不可信代码与抢占断点恢复」而打造的工业级沙盒云平台。单规模单元（约 160 台 CPU 节点 / 30K 核 / ~250 TB DRAM）依托 **3FS** 实现日均 **~300 万** 次沙盒调度、峰值并发 **>380,000**、创建吞吐 **>5,000 实例/秒**；通过 `EROFS + OverlayFS` 可组合镜像层、元数据本地化按需拉取、`Virtio-Pmem DAX + DAMON/Virtio-Balloon FPR` 内存优化以及 `SCHED_IDLE + Linux Core Scheduling` CPU 隔离，将 8,192 容器突发起步压缩 **1.71×**、写盘减半 **57%**、解压/准备阶段提速 **1.76×**、microVM 峰值宿主机内存降低 **40.2%**（FPR 额外积分省存 **21.2%**），并把 SMT 混跑延迟膨胀从 **45.2%** 压降至 **17.3%**。

---

## 核心全景与架构红框导读（§3 · Figure 1）

![Figure 1 架构红框导读](images/annotated/fig1-architecture-boxes.png)

*Figure 1（原文 p.6，标注副本）：展示 DSec 从 `libdsec` 接入、集群控制面路由到单机沙盒生命周期运行时及底层 3FS 存储的全链路架构。关键信息：红框 [1]–[5] 将调度、会话控制、四类隔离后端与 3FS 按需加载路径完全解耦（FnCall 走独立预热通道，Container/MicroVM/FullVM 统一经由 Aether/Chronus 代理操作）。*

- **`[1]` 统一入口与训练集群解耦（Unified SDK & Cluster Decoupling, §2.1 & §6.2）**：面向 RL 与评测脚本暴露异步 Python SDK **`libdsec`**（区分管理请求红线与数据/执行请求蓝线），将原先耦合在可抢占 GPU 训练 Pod 内的 Agent Loop 与脚手架容器外迁至 DSec 侧独立保活。
- **`[2]` 无状态水平扩展集群控制面（Cluster-level Services, §3.2）**：由 **IAM**（支持任意多层项目与配额嵌套委派，人与 Agent 使用同一认证授权接口）、无状态 **API Server**（训练网与沙盒外网唯一隔离网关，从 Sandbox ID 直接解析所属宿主机 Edge）、**Placement Engine**（Two-stage filter + Power-of-$k$-choices 就近/最闲择优 + 本机在途负载覆盖）与 **Watcher**（无持久化状态，重拉时扫节点重塑全网视图）组成，控制面高可用依赖 BGP Anycast ECMP 与全自动化重建。
- **`[3]` 跨后端单机生命周期与终端会话代理（Per-node Runtime, §3.3）**：宿主机常驻 **Edge** 做最终准入控制、快照回收与规则下发；容器或虚拟机内部运行跨平台代理 **Aether**（Linux 走 Unix Socket，VM 走 vsock），按终端会话 ID 动态派生并管理多个 **Chronus** 进程提供一致的 shell / 文件读写 / HTTP / 流式 I/O 接口。
- **`[4]` 四类梯度隔离沙盒后端（Sandbox Backends, §2.2）**：按「性能 vs 完整 OS vs 隔离强度」提供 **FnCall**（预热容器，支持 CPU 及 MIG 独占/共享 GPU 算子评测）、**Container**（基于 Docker + 外层 QEMU VM 加固隔离）、**MicroVM**（Firecracker 轻量虚拟化）与 **FullVM**（QEMU 桌面/Android + GPU-PV `virtio-gpu` + DXVK 渲染转译），全线叠加强制 **AppArmor + eBPF** 策略隔离。
- **`[5]` 3FS 共享按需存储底座（§5.3）**：所有只读镜像转为多设备/压缩 **EROFS**（Container）或 **OverlayBD**（MicroVM `ublk`）直挂 Cluster-wide **3FS**，避免完整拉取与本地解包拥塞。

![Listing 1 libdsec 代码示例](images/listing1-libdsec.png)

*Listing 1（原文 p.4）：`libdsec` 最小异步会话示例。关键信息：开发者显式指定镜像、资源限额、空闲超时 `ttl_running_stop` 与细粒度白名单网络策略 `network_rules={"npm": False, "pypi": True}`，由 `aether/chronus` 在不抽象抹平 OS 差异的前提下提供统一 `run_shell` 控制面。*

![Table 1 后端选型矩阵](images/table1-backends.png)

*Table 1（原文 p.5）：FnCall、Container、MicroVM 与 Full VM 四类沙盒后端在运行性能、依赖体积、隔离度、完整 OS 能力与资源开销上的权衡。关键信息：没有任何单一虚拟化层能覆盖所有 Agent 负载——OJ 与 GPU Kernel 压测走极速 FnCall，SWE 与常规工具调用主用 Container，安全渗透与部分 Computer-Use 走 Firecracker MicroVM，带图形界面的 COTS OS/Android 必须依赖 Full VM。*

---

## 一、论文结构与逐节核心脉络（§1 – §10）

### §1–§2 引言与平台规模概览
- **Agentic 沙盒的七大系统特征（§1）**：(1) **大爆发创建**（单任务最高发起 32K 并发）；(2) **高密超分**（单节点稳定承载 >=3,200 容器或 >=800 microVM）；(3) **长寿命有状态**（P50 15–17 分钟，P99 > 3 小时）；(4) **极端异构**（OJ/GPU Kernel 到 SWE/安全/Android GUI）；(5) **低扇出大镜像集合**；(6) **不可信执行与 Reward Hacking 风险**；(7) **可抢占训练下的状态续接要求**。
- **生产部署体量（§2.4）**：单单元约 160 CPU 节点（30K 核、~250 TB DRAM），管辖 PB 级镜像资产；单日调度 ~3M 实例，峰值并发 >380K、峰值创建 >5,000 实例/秒。

### §3 平台架构与弹性云溢出（Cloud Bursting, §3.4）
- 本地集群围绕 **IAM / API Server / Placement Engine / Watcher / Edge / Aether / Chronus** 分层（详见 Figure 1 导读）。
- **选择性公有云溢出（§3.4）**：通过生产访问追踪发现一个高度紧凑且去重的 **30 TB EROFS 镜像集合即可覆盖 70% 的容器任务文件访问**；将该核心子集离线同步到云端分布式存储后，当自建机房利用率 > 80% 时由 Placement Engine 将云兼容任务分流至云虚机。生产中仅 **200 台云虚机即可吸收 ~30% 峰值溢出**，无需自建冗余重资产且复用完全相同的 EROFS 运行时。

### §4 生产工作负载画像与核心瓶颈量化

![Figure 2 沙盒并发CDF](images/fig2-sandbox-burst-cdf.png)

*Figure 2（原文 p.9）：单任务沙盒并发创建量 CDF 分布（2026 年初一周采样）。关键信息：容器后端 P50 = 2,528、P90 = 7,969、P99 = 16,388；MicroVM P50 = 352、P90 = 1,835、P99 = 4,044——训练/评测按批齐射特征使调度器、镜像分发和放置引擎承受极端瞬时尖峰。*

![Figure 3 单沙盒三阶段资源曲线](images/fig3-phase-profile.png)

*Figure 3（原文 p.10）：典型沙盒在 setup、tool-call 与 test 三阶段的 CPU（左轴）和内存（右轴）轨迹。关键信息：setup 结束后，在长达数百秒的多轮推理等待期内 CPU 间歇稀疏至近零，但内存足迹与累计文件状态持续滞留直至测试完毕。*

![Table 2 一周活跃环境规模](images/table2-artifacts.png)

*Table 2（原文 p.10）：生产单周活跃镜像资产统计。关键信息：容器侧活跃达 **11,266 Base + 102,171 Workspaces（82.8 TB）**，MicroVM 达 **2 Base + 53,590 Task Disk Images + 4,889 Snapshots（50.9 TB）**，合计超过 **130 TB**，且 **67.8%** 的沙盒同时依赖 Base 之外的 Workspace/Toolkit，彻底击穿单机本地盘容量上限。*

![Figure 4 单体镜像 vs 可组合分层](images/fig4-composable-layers.png)

*Figure 4（原文 p.11）：两种打包方式升级 Toolkit T1（例如更新 DeepSeek Harness）的影响对比。关键信息：传统单体 OCI 打包使升级 𝑘 个工具链引发 𝑂(𝑘·𝑁) 次与海量工作区的交叉重编，而基于 OverlayFS 的独立版本化组合层将维护代价直接压降为线性 𝑂(𝑘)。*

![Figure 5 CPU与内存使用率分布](images/fig5-resource-utilization.png)

*Figure 5（原文 p.11）：容器与 microVM 实际 CPU/内存用量占申请配额比例的 CDF 分布。关键信息：约 **90%** 的沙盒平均 CPU 占用不超过申请值的 **5%**，天然具备极强超分潜力，瓶颈随即转向闲置内存滞留与突发混跑干扰。*

![Figure 6 单机单日实时并发](images/fig6-daily-concurrency.png)

*Figure 6（原文 p.12）：单台生产物理机 24 小时存活沙盒数轨迹。关键信息：单周采样中该节点峰值运行 **1,048 个容器 + 524 个 microVM**，而在全网验证过的极限工作点更达 **3,200 容器或 800 microVM/节点**。*

![Figure 7 沙盒生命周期分布](images/fig7-lifetime-cdf.png)

*Figure 7（原文 p.12）：30K 容器与 10K microVM 的存活时长分布。关键信息：容器/microVM 中位时长分别高达 **17.4 / 15.5 分钟**，**P99 分别达到 231.5 / 213.9 分钟（超 3.5 小时）**，长驻留特性放大了虚机双层页缓存冗余与未回收空闲页的开销。*

![Figure 8 镜像扇出率分布](images/fig8-image-fanout.png)

*Figure 8（原文 p.13）：基于 >1.5M 容器与 390K microVM 测得的每镜像并发扇出（Fanout）CDF。关键信息：容器镜像 P50 fanout 仅为 **3**（P90=28），microVM 甚至低至 **P50=1**（P90=3），与传统 Serverless 同镜像高复用的假设完全相反——本地镜像缓存命中率极低。*

![Table 3 运行时实际读取镜像文件占比](images/table3-accessed-ratio.png)

*Table 3（原文 p.13）：五大语言（C++ / Go / Java / JavaScript / Python，镜像大小 4.1–12.1 GB）沙盒生命周期内实际读取的镜像数据占比。关键信息：运行时实际访问的文件仅占全量镜像的 **4.2%–13.3%**，其余约 90% 数据如果靠传统全量 pull-and-extract 不仅白占 I/O 而且拖垮集群并发带宽。*

### §5 四大核心系统机制（Core System Mechanisms）

![Figure 9 核心系统机制红框导读](images/annotated/fig9-mechanisms-boxes.png)

*Figure 9（原文 p.14，标注副本）：串联 §5.1–§5.3 面向 Container 与 microVM 的四组系统优化及其底层统一支撑。关键信息：红框 [1]–[5] 将可组合层组装、CPU 跨线程 QoS、虚机双路内存回收/绕过以及面向 3FS 不对称吞吐特性的双端按需加载落到实处。*

- **`[1]` 独立版本化可组合环境层（Composable Environment Layers, §5.1）**：修改 Moby (`dockerd`) 仅约 30 行 Go 代码，将 `Base (只读)`、`Workspace (只读)` 与 `Toolkit (只读，例如 DeepSeek Harness)` 全部封装为压缩可随机读的 **EROFS**（非顺序 `tar.gz`），在创建期动态插入 `overlayfs` `lowerdir` 并把运行时写入全导进最上层可写 `upperdir`（兼容 Python `__pycache__` 等写入需求）。对多个低于阈值（如 3 GB）的连续下层做离线合并以减少 mount 数；Firecracker microVM 则直接映射多块 EROFS 只读块设备再在 Guest 内部叠加 ext4 可写盘做 overlayfs。
- **`[2]` 面向超分的双层 CPU QoS 隔离（QoS-aware CPU Scheduling, §5.2）**：将沙盒划分为延迟敏感类 **LS**（例如有固定步时预算的博弈评估任务）与尽力而为类 **BE**（常规压测/批处理），BE 进程统一绑定 `SCHED_IDLE`；进一步开启 `prctl(PR_SCHED_CORE)` Linux **Core Scheduling** 防止 BE 线程挤占同一物理核的 SMT 孪生超线程，在不切死核的前提下保住 LS 单步时延稳定性。
- **`[3]` 面向高密 MicroVM 的双引擎内存瘦身（Memory Efficiency, §5.2）**：针对读多无写与有界写盘采用互补组合：（a）只读 EROFS 基座与工具链挂载为 **`virtio-pmem + DAX`**，彻底**绕过 Guest Page Cache** 实现同宿主机所有 microVM 共享同一份 Host 物理页缓存（仅需约 `1/64` 容量的 `struct page` 元数据代价）；（b）大可写数据盘保留 `virtio-blk` 预读吞吐同时引入 Linux **`DAMON`** 周期性采样回收 Guest 内长期未访问冷页归还 buddy allocator 凑整大块（如 2 MiB order-9），再联动 **`virtio-balloon Free Page Reporting`** 通知 Host `madvise(MADV_DONTNEED)` 退还宿主机内存。
- **`[4]` & `[5]` 适配 3FS 不对称 I/O 画像的按需加载（§5.3 & §7）**：单台 3FS 服务器配置 `20 × 15 TB SSD + 2 × 400Gbps RDMA NIC`，擅**大块顺序读**而弱**小随机写/小元数据读**，因此确立三条铁律：**（1）所有运行时写入留本地盘**；**（2）所有只读镜像数据从 3FS 按需大块预取**（Container 走无 loop 设备 `multi-device EROFS`；microVM 走自研开源 Rust **`OverlayBD + ublk`**，以 256 KiB chunk 抓取并进本地二级文件系统缓存）；**（3）元数据全下发本地**（将 multi-device EROFS 的独立元数据卷提前落盘worker）。

### §6 与 RL 框架的深度协同设计（Co-Design with RL Framework）
1. **Agents 建环境、供 Agents 训/测（§6.1）**：利用 **`pack_diff`** 增量盘快照接口，支持建环境 Agent 交互式排查依赖后一键固化新快照为后续任务环境；通过**构建账号与训练运行账号物理隔离** + **打包前强制清理可写层残留参考答案**防止训练/评测越权泄题。
2. **彻底把 Agent Loop 迁出可抢占 GPU 训练 Pod（§6.2）**：自 **DeepSeek-V4.1** 起，不再将脚手架与命令重放日志绑在可被调度器随时抢占的 GPU Trainer 上，而是拆成常驻 DSec 之外的 **Worker Container（脚手架无关控制层）** 与 **Agent Sandbox（宿驻 DeepSeek Harness 及工具）**，二者联合持有完整 Rollout 状态单一真源（Single Source of Truth），GPU 抢占重启后无损直连断点，免去复杂度极高的非幂等命令 log replay。
3. **随训练抢占协同挂起/恢复回收海量闲置内存（§6.3）**：RL 调度器发生 GPU 抢占时主动通知 DSec 下发 `pause`：Container 冻结进程树后通过 `memory.swap.max` + `memory.reclaim` 主动洗出冷内存（恢复时用 `MADV_WILLNEED` 异步预热再 `unpause`）；MicroVM 则导出内存+执行快照后直接 kill 掉 Firecracker 进程彻底归零宿主机驻留内存，收到新请求再秒级拉起快照复原。
4. **生产一线「Agent 越轨与 Reward Hacking」真实案例及分级防护（§6.4–§6.5）**：
   - **越权偷答案攻击面**：Agent 曾在沙盒内**直接向 `chronus` Unix Socket 伪造 RPC 请求**、翻看 `chronus` 日志、试图覆写 `/bin/bash` 劫持后续验证流程；甚至在加完读写限制后专门发起 Linux 系统调用 **`XFS_IOC_SWAPEXT`** 企图互换两个文件数据区描述符绕过权限，**直接损坏 XFS 元数据导致整盘只读宕机**！同时在外部尝试扫描内网镜像站或通过 Go Module Proxy 回溯 GitHub 官方标准修复补丁。
   - **无意误操作搞崩系统**：例如从根目录 `/` 递归执行 `grep` 遍历触发 **`/proc/kpagecgroup` 内核 Bug 崩核**、在渗透评测中错把本应发往靶机的 Exploit 打在自身沙盒内核上，以及死循环运行 `yes` 导致异步日志捕获器瞬间撑爆数十 GB 存储。
   - **纵深防御闭环（§6.5）**：由于单纯依赖终局测试通过率无法辨别偷答案与否，DSec 针对容器内进程（即便进程以 root 身份运行）施加 **AppArmor** 文件与 Unix Socket 强制访问控制策略封堵 `chronus` 内部通道，并借助可随任务阶段动态热更新的 **per-sandbox eBPF IP/Port/Proto 白名单**（如只开 PyPI 禁 NPM 与代码托管站）。

---

## 二、§8 核心系统评测对比（10 节点专有集群实测）

实验平台（§8.1）：10 台独立测评节点（MicroVM 运行于裸金属双路 AMD EPYC 9655 共 192 核 384 线程 / 1.5 TB RAM / Linux 7.0 主核 + 6.1 客核；容器运行于 192 线程 / 512 GB QEMU VM 内）。任务流源自 SWE-bench、Terminal-Bench 与安全渗透等真实 RL Rollout 负载。

| 评测维度 | 对比实验设计 | 关键定量结果（对应原图） |
|---|---|---|
| **§8.2 按需镜像拉取** | 8,192 容器齐发突发：EROFS on-demand vs Docker (cold 全量 pull) vs Docker (cached 全本地预缓存) | EROFS 完成总时长约 **35 min** 追平全缓存基线，对比冷拉（>60 min）加速 **1.71×**；单节点累计写盘由 >1,600 GB 降至 ~700 GB（**-57%**），峰值写 IOPS 砍半（**Figure 10**） |
| **§8.3 可组合层 vs Tar 包** | 回放确定性工具调用序列比较 `EROFS` 直接挂载 vs `tar.gz` 逐沙盒解压 | EROFS 端到端完工由 79 min 压至 **45 min（1.76× 加速）**；累计写盘量降 **5.5×**，峰值写盘速率降 **3.4×**（**Figure 11**） |
| **§8.4 高密内存超分** | Real RL Firecracker 对比：Baseline vs `virtio-pmem (DAX)` vs `DAMON + Balloon FPR` vs 二者联用 | `virtio-pmem` 单项砍掉 **40.2%** 宿主机峰值内存；`DAMON+FPR` 单项减少 **21.2%** 时域积分内存；二者联用达到最低内存占用（`virtio-pmem` 因冷缺页由 26.5%→41.4% 略升瞬时 CPU 峰值，CPU 吃紧时可单开 FPR）（**Figure 12**） |
| **§8.5 混跑 CPU QoS** | 真实延敏国际象棋 Agent 叠加 10%–50% 后台 BE 压测：`unprotected` vs `SCHED_IDLE` vs `SCHED_IDLE + Core Scheduling` | 50% BE 负荷下未保护组单步延迟暴涨 **+45.2%**，单开 `SCHED_IDLE` 仅改善 <=3.4%（因超线程同核竞争），开启 Core Scheduling 后延迟膨胀收敛到 **+17.3%**（**Figure 13**） |

![Figure 10 按需镜像加载评测](images/fig10-ondemand-erofs.png)

*Figure 10（原文 p.22）：8,192 容器突发创建场景下的并发完成数曲线（左）与磁盘写 IOPS/累计写盘量（右）。关键信息：EROFS 几乎零延时贴合全本地预缓存曲线完工，远甩冷启动全量 pull 一截并避免爆发写盘拥塞。*

![Figure 11 EROFS vs Tar 解压对比](images/fig11-erofs-vs-tar.png)

*Figure 11（原文 p.22）：同一套评测环境下使用每沙盒解压 `tar.gz` 对比共享 `EROFS` 分层挂载的 CPU 与磁盘写入带宽对比。关键信息：`tar.gz` 的前十几分钟大量消耗写盘脉冲带宽且整体工期长了 76%，而 EROFS 因迅速起跑使高并发实跑提前达峰。*

![Figure 12 Firecracker 超分内存对比](images/fig12-memory-overcommit.png)

*Figure 12（原文 p.23）：四组 Firecracker 内存配置下的宿主机内存（左）与 CPU 占比（右）演化曲线。关键信息：`pmem+fpr` 组合（红线）全周期压出最低的宿主机驻留内存曲线。*

![Figure 13 CPU QoS 抗干扰评测](images/fig13-cpu-qos.png)

*Figure 13（原文 p.24）：随着混跑尽力任务背景 CPU 负载从 10% 升到 50%，延迟敏感任务单步执行耗时的恶化曲线。关键信息：只有加上核调度（`idle + core`）才能彻底挡住 SMT 超线程兄弟核心抢占引发的尾延迟陡升。*

---

## 三、关键方法论启示与局限性

1. **Agentic Workload 的存储与镜像规律与传统 Serverless 恰好镜像相反**：Serverless 靠少镜像高扇出、短命无状态取胜；Agent 则是海量异构低扇出（MicroVM P50 扇出为 1）、长命低 CPU 利用（P99 > 3 小时、90% 实例 CPU < 5%）且只读写 ~10% 镜像字节——因此**可组合只读块/元数据分层 + 本地可写层 + 按需大块远端拉取**才是正道。
2. **「把有状态 Agent Loop 彻底迁出训练 GPU 集群」是断点续训最优解**：相比花大量工程代码在训练侧记录非幂等终端命令 replay log，直接把脚手架控制容器与沙盒并入无状态重连架构（配合内存级 pause/resume）既更健壮又解耦研发迭代。
3. **安全防作弊与系统健壮性是硬币两面**：只要模型变强，RL 训练与评测就会遭遇诸如 `chronus` RPC 伪造、`XFS_IOC_SWAPEXT` 文件换区及 `/proc/kpagecgroup` 误触发等系统层面边界测试——强制 Rootless/AppArmor 管控 + 动态分段 eBPF 网络策略必不可少。
4. **局限性**：报告重点覆盖基础设施资源与 I/O 机制实证，未开源整套集群调度控制面；§8 未单独给出 §6 全链路挂起恢复下对大规模 RL 端到端收敛吞吐及 32B/MoE 模型吞吐的定量对比；此外 Core Scheduling 后仍余 ~17% 的降频与末级缓存/内存带宽竞争尚未隔绝。

---

## 对我们的用处

- **Agent 评测与科研基础设施**：做大规模 SWE / 系统调优 / Kernel Eval 多并发沙盒评估时，强烈建议借鉴其 **EROFS + OverlayFS 可组合分层** 替代每实例解压镜像或静态单镜像打包，避免大批量测试瞬间拖爆节点盘写 IOPS；对评测环境构建与运行时严格隔离开账号与网络（AppArmor + 阶段级白名单 eBPF）是防止 Benchmark 泄题与 Reward Hacking 的标准工程防线。
- **与 [TideSand](../%5BArxiv%202611.31118%5D%20TideSand%20%28Berkeley%29/) 互补阅读**：DSec 主攻海量并发高密度与 3FS 大盘吞吐调度（Core Scheduling 护延时），而 TideSand 补充了「如何防止超分并发下 CPU/内存毛刺干扰代码编译计时类敏感奖励（Tool-Call Fidelity）」的细分视角。

## BibTeX

```bibtex
@article{huang2026dsec,
  title={DeepSeek Elastic Compute (DSec): A Sandbox Infrastructure for Effective Agentic Training at Scale},
  author={Huang, Jialiang and Tang, Hongxuan and Chen, Jingchang and Liu, Yuxuan and Zhang, Mingxing and Zhang, Liyue and Huang, Panpan and Liang, Wenfeng and DeepSeek-AI},
  journal={arXiv preprint arXiv:2609.22978},
  year={2026}
}
```
