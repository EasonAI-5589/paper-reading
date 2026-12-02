[← 返回 README](../README.md)

# Appendix

## 📌 预览
附录给出三个关键工程与实验细节：(A) EvolveLab 的统一抽象基类 `BaseMemoryProvider`（Listing 1）、三类标准化数据载体与两个代表实现；(B) 四个基准的数据规模与演化切分口径（**特别留意 GAIA L1 参与了 GAIA 架构演化**）；(C) MemEvolve 演化出的三套代表记忆系统（Lightweight / Riva / Cerebra）的完整执行流程图（Figures 8–10）。

---

## A EvolveLab Implementation

EvolveLab is designed as a modular and extensible codebase to support the systematic study of self-evolving agent memory systems. It provides a unified interface that abstracts the complexities of diverse memory architectures, enabling standardized implementation, evaluation, and meta-evolution.

### A.1 Unified Interface and Abstract Base Class

The cornerstone of EvolveLab is the BaseMemoryProvider abstract base class (ABC), which defines the fundamental protocol for all memory systems. As shown in the code snippet below, the interface enforces two primary operations that map to the modular design space (Encode, Store, Retrieve, Manage):

- Retrieve (`provide_memory`): Handles context-aware memory recall. It accepts a `MemoryRequest` containing the current task query, execution context, and system status, and returns a `MemoryResponse` containing a list of relevant `MemoryItem`s.
- Encode & Store (`take_in_memory`): Orchestrates the ingestion of new experiences. This method processes a `TrajectoryData` object, which encapsulates the complete history of a task execution, extracts structural insights or tools (Encode), and persists them into the underlying storage medium (Store).

While `take_in_memory` primarily integrates the *Encode* and *Store* stages, the *Manage* functionality that is responsible for offline consolidation or selective forgetting is typically implemented as auxiliary methods within the provider classes or invoked during specific lifecycle events.

![Listing 1: The Abstract Base Class of Memory Providers](../images/listing1-base-memory-provider.png)
*Listing 1（原文 p.18–19 完整拼接）：`BaseMemoryProvider(ABC)` 统一抽象基类完整源码。*

> 💡 **Appendix A.1 批读**:
> - 论文概念上把记忆拆成 4 个组件 `(Encode, Store, Retrieve, Manage)`，但代码契约上极简收口为 3 个 `@abstractmethod`：`provide_memory`（Retrieve）、`take_in_memory`（Encode + Store）和 `initialize`（启动加载与建索引）；`Manage` 作为内部钩子按周期或事件在 provider 内部触发。
> - 这种「窄契约 + 内部自由演化」的设计是 MemEvolve 能跨框架（SmolAgent / Flash-Searcher / OWL / CK-Pro）即插即用的工程前提。

### A.2 Standardized Data Carriers

To ensure seamless interoperability across heterogeneous memory designs and agent frameworks, EvolveLab utilizes standardized memory data carriers. These structures act as the "universal language" of the framework:

- `MemoryItem`: The fundamental unit of information, capable of representing raw text, distilled insights, or executable code (APIs). Each item includes metadata such as creation timestamps, confidence scores, and source identifiers.
- `TrajectoryData`: A comprehensive container for task execution history, including the initial query, full interaction traces (state-action pairs), and terminal rewards. It serves as the raw substrate for memory evolution.
- `MemoryRequest/Response`: Standardized envelopes for retrieval queries and results, ensuring that any agent system can interact with any memory provider without architecture-specific modifications.

![Appendix A.2: Standardized Data Carriers](../images/appendix-a2-data-carriers.png)
*Appendix A.2（原文 p.19）：EvolveLab 三类标准化数据载体定义。*

> 💡 **Appendix A.2 批读**:
> - 把原始文本、提炼出的经验洞察、甚至可执行 Python API 全部装进同一个 `MemoryItem` 容器，靠 metadata（时间戳、置信度、来源 ID）做区分，使得文本记忆和工具记忆可以在同一套检索引擎和演化接口里共存（例如 Cerebra 的 text/tool 双路由）。

### A.3 Implementation Examples: ExpeL and SkillWeaver

The versatility of the EvolveLab interface is demonstrated by our implementation of twelve distinct memory systems. Two representative examples are:

- `ExpeLProvider`: Implements a contrastive learning-based memory. Its `take_in_memory` function identifies successful and failed trajectories to distill high-level "insights" into a textual format. These insights are stored in a vector database and retrieved via semantic similarity during `provide_memory` to guide the agent away from previous mistakes.
- `SkillWeaverProvider`: Operates in a tool-centric design space. Its `take_in_memory` logic uses an LLM to synthesize reusable Python functions (skills) from successful trajectories. These skills are stored as executable code-level repositories and are dynamically retrieved and injected into the agent's action space through the unified `MemoryItem` interface.

---

## B Experiment Details

### B.1 Dataset Details

The four datasets used in this study are described and summarized as follows:

- **GAIA** (Mialon et al., 2023) consists of 165 tasks, including 53 Level-1, 86 Level-2, and 26 Level-3 problems. For evaluating MemEvolve on GAIA + SmolAgent and GAIA + Flash-Searcher, the memory systems are evolved using GAIA Level-1 tasks together with 67 TaskCraft queries. Meta-evolution is conducted for three rounds, with 40 trajectories per round.
- **WebWalkerQA** (Wu et al., 2025a) evaluates an agent's ability to handle complex, multi-turn web interactions, comprising 680 real-world queries across four domains and over 1,373 webpages. We sample a subset of 170 queries for evaluation, with the sampling script released in our codebase. All memory systems used for WebWalkerQA are meta-evolved on TaskCraft.
- **xBench-DeepSearch (xBench-DS)** (Chen et al., 2025) contains 100 tasks that assess agentic planning, tool use, and reasoning. Similar to WebWalkerQA, the memory systems used for xBench-DS evaluation are entirely meta-evolved on TaskCraft.
- **TaskCraft** (Shi et al., 2025a) is a synthetic benchmark generated via an autonomous data pipeline. We collect 300 queries as a working subset and use 120 of them for three rounds of meta-evolution, with 40 queries per round. Meta-evolution for SmolAgent and Flash-Searcher is performed independently.

> 💡 **Appendix B.1 批读（关键实验口径核查）**:
> - **WebWalkerQA（170 题子集）与 xBench-DS（100 题）** 属于严格的零重训跨库迁移：记忆架构完全在 TaskCraft 上演化得出，未接触目标库。
> - **GAIA 存在演化/评测边界重叠风险**：GAIA 的架构演化使用了 **GAIA Level-1（53 题）+ 67 道 TaskCraft**，而 Table 2 直接在完整 GAIA 165 题（含 L1）上汇报了成绩。这意味着 GAIA L1 的提分（Flash-Searcher 79.25→83.02；SmolAgent 69.81→83.02）不能等同于严格 unseen test 增益；不过 L2/L3 未参与演化，仍具迁移参考价值。

---

## C Memory System Demonstration

To provide a concrete and intuitive understanding of the memory architectures evolved by MemEvolve, we visualize three representative systems discovered along different evolutionary trajectories, as shown in Figures 8 to 10. These examples highlight how MemEvolve progressively transforms simple, static memory mechanisms into more expressive and adaptive architectures by modifying memory encoding, retrieval, and management strategies. Together, they illustrate the diversity of memory designs that can emerge under the same meta-evolutionary framework.

![Figure 8](../images/ec757a98261513a8ccbac028002ed7b6f6d5ec7bb9256e2e6eb9afa9de0109ee.jpg)
*Figure 8: Illustration of the Lightweight memory system evolved by MemEvolve. The evolutionary starting point is a minimal few-shot trajectory memory, similar to MemoryBank, where each completed trajectory is stored verbatim. For a new task, the agent retrieves the top-k most similar trajectories via vector similarity and directly conditions on them. MemEvolve progressively refines this baseline into a more structured and stage-aware memory system.*

> 💡 **Figure 8 批读（Lightweight）**: 从最简单的「逐字存轨迹 + 向量 top-k 检索」起点出发，演化出面向规划/执行不同阶段的轻量结构化提示体系（对应正文 Figure 7 的真题案例）。

![Figure 9](../images/4f2b57e5962db48dbf4873ff05a5d04da7375c0f107a808ba32ea3494b7ffbc7.jpg)
*Figure 9: Illustration of the Riva memory system evolved by MemEvolve. Its evolutionary initialization follows an AgentKB-style architecture, but without inheriting the large and costly offline knowledge base. Through meta-evolution, Riva develops more agent-centric encoding and retrieval strategies while remaining lightweight and fully online.*

> 💡 **Figure 9 批读（Riva）**:
> - **写入侧（右侧支路）**：首先判断 `Task Successful?`，**失败轨迹直接 `Skip Ingestion` 跳过写入**！成功轨迹经 LLM 提取策略/操作指南、领域标签、探针与格式门控存入 `RivaStore` JSON 数据库，并按需提取工具函数进入 `Tool Registry`。
> - **检索侧（中间支路）**：先用 `DomainClassifier` 提取查询域 → 三路混合检索（Token Jaccard + TF-IDF Cosine + 语义向量 Cosine + 自适应加权）→ 域对齐阈值过滤 → 区分 `Phase = BEGIN`（给策略指南 + 格式门控 + 消歧探针 + 工具语义检索）与执行中阶段（给操作指南 + 清单 + 校验）→ 最后再过一道 `Alignment Threshold Met?` 门控，不达标宁可返回空响应，防止错误记忆污染上下文。

![Figure 10](../images/24bdd613b639c514cf4d470a76b3878bb6f0b5d073ecd61ce6d13a5b02dca17c.jpg)
*Figure 10: Illustration of the Cerebra memory system evolved by MemEvolve. Starting from the same AgentKB-style initialization (without the offline knowledge base), Cerebra further evolves to distill both reusable tools and abstract knowledge from experience, and incorporates working memory maintenance mechanisms to support long-horizon agent evolution.*

> 💡 **Figure 10 批读（Cerebra）**:
> - 在 Riva 基础上继续演化出三项关键升级：① 存储升级为 **图记忆**（`NexusNodes + NexusEdges`，含 Pattern / Playbook / Checklist 与语义相似度边、成功率追踪）；② 检索升级为 **TF-IDF + 语义向量 + 图扩展**，外加 `Text Guidance Needed?` 门控与 LLM 合成，并在 BEGIN 阶段并行触发 `Tool Router Selection`；③ 补齐了周期性 **Manage（`Consolidate Memory`）**：达到任务计数间隔后合并相似节点、剪枝低成功率边、优化边权并重建索引。
> - 同样保留了 `Task Successful? -> No -> Skip Ingestion` 的强防污染门控。
