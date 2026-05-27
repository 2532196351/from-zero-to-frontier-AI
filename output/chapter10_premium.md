# 第 10 章 · RAG、知识增强与智能体系统

> **一句话**：LLM 自己有两个根本短板——**静态知识**（训练截止后世界变了它不知道）和**被动响应**（你不问它就不动）。RAG 解决第一个，Agent 解决第二个。这一章是从"研究 LLM"到"做出能用的 LLM 产品"的关键过渡。

---

## 学习目标

读完本章你应当能：

- **L1** 画出完整的 RAG 标准架构（embed → retrieve → rerank → augment → generate），并指出每一步的工程坑；
- **L2** 在 Faiss / Milvus / Qdrant / Weaviate / Pinecone / pgvector 之间做选型决策；
- **L3** 设计 RAG 评测套件，分别衡量"检索召回、引用准确、幻觉率、端到端答题"；
- **L4** 比较 ReAct / Plan-and-Solve / Reflexion 三种智能体范式，并说出各自的适用场景；
- **L5** 设计多智能体协作的三种拓扑（Hub-spoke / Peer / Hierarchical）；
- **L6** 设计企业级 RAG + Agent 系统，处理权限、审计、幻觉、监控。

## 本章导读

§10 是工业落地最热的一章。本章 5 节按"从 retrieval 到 agent"递进：
- §10.1 RAG 基础（最小可工作架构）
- §10.2 向量数据库与检索工程
- §10.3 RAG 评测与失败归因（关键工程能力）
- §10.4 Agent 三种范式（ReAct / Plan-and-Solve / Reflexion）
- §10.5 多智能体协作 + 企业级部署

## 前置知识 Checklist

- [ ] §6.5 对比学习（embedding 模型的训练目标）；
- [ ] §7 全章 Transformer（生成与 KV cache）；
- [ ] §8 训练对齐（理解 SFT/RLHF 的输出可控性）。

---

## 10.1 RAG 基础：让 LLM 在生成前先"查资料"

![Fig 10.1](figures/png/fig_10_1_rag.png)

**Fig 10.1 ｜** RAG 标准架构：离线索引 + 在线检索 → 生成。

### 主线故事

> **▎定义 10.1.1 — RAG (Retrieval-Augmented Generation, Lewis 2020)**
>
> 在生成前，先从外部知识库**检索**相关文档，把它们**拼到 prompt 里**，再让 LLM 生成。
>
> 区别于 LLM "记忆"答案：RAG 让 LLM **"开卷考试"**，依赖最新、可追溯的外部知识。

#### 为什么需要 RAG？

| LLM 单独 | LLM + RAG |
|---|---|
| 知识截止某日期 | 知识可持续更新 |
| 不能引用来源 | 每个答案带 citation |
| 私有知识 = 必须微调（贵） | 私有知识 = 加入索引（便宜） |
| 长尾事实易幻觉 | 召回到原文 → 显著降低幻觉 |
| 难审计/合规 | 每次回答有 retrieval log |

#### 标准 RAG 架构（Fig 10.1）

**离线（建索引一次）**：
1. **Documents** → 把所有文档收进来
2. **Chunking** → 切成 300-1000 token 的小块
3. **Embedding** → 用 embedding 模型把每个 chunk 变成向量
4. **Vector DB** → 存索引

**在线（每次查询）**：
1. **User Query** → 用户问题
2. **Query Embedding** → 用同一个 embedding 模型 encode
3. **Retrieve Top-K** → 向量近邻搜索（典型 K=5-20）
4. **Rerank** → 用更强的 cross-encoder 重新排序（可选但强烈推荐）
5. **Augment Prompt** → 把 top-K chunk 插入到 prompt
6. **LLM Generate** → 生成回答 + 引用

#### Chunking 是 RAG 第一个工程坑

> **▎误区警告 — Chunk 大小不是越大越好也不是越小越好**
>
> - Chunk 太小（< 200 token）：语义被破坏，检索召回失败
> - Chunk 太大（> 2000 token）：噪声多、context window 浪费、rerank 失效
>
> **典型最佳**：500-1000 token，按段落或语义边界切。当代趋势：**语义切分**（用 LLM 判断段落边界）+ **递归切分**（按 markdown 标题层级）。

> **▎例题 10.1.1 — 一份产品手册怎么切**
>
> 一份 100 页 PDF（约 50k 中文字符）：
> - **粗暴 fixed-size 500-token**：100 个 chunk，但章节标题与正文被切散
> - **按段落 + 标题保留**：约 80 个 chunk，每个都自带"§3.1 配置说明"等上下文
> - **递归切分**：先按章 → 再按节 → 最后按段，保留层级元数据 (path: ch3 > sec3.1)
>
> 第三种召回质量明显胜出。

#### Embedding 模型选择

| 模型 | 维度 | 多语言 | 中文表现 | 备注 |
|---|---|---|---|---|
| OpenAI text-embedding-3-small | 1536 | ✓ | 中 | 易用，付费 |
| BGE-M3 (BAAI 2024) | 1024 | ✓ | **优** | 开源 SOTA，多语言 |
| Qwen3-Embedding (2025) | 1024 | ✓ | **优** | 开源，多语言 |
| Cohere multilingual-v3 | 1024 | ✓ | 优 | 付费 |
| jina-embeddings-v3 | 1024 | ✓ | 良 | 开源 |

> **▎直觉 — Embedding 模型的本质**
>
> Embedding 模型 = §6.5 对比学习训练的"语义压缩器"。把任何文本压成一个 d 维向量，使**语义相似的文本向量也相似**（余弦相似度高）。BGE / Qwen-Embedding 等用海量中英文配对 + 对比学习训练，所以中文召回质量好。

#### Rerank 的重要性

> **▎Deep Dive — 为什么需要 rerank？**
>
> 第一阶段 retrieve 用 **bi-encoder**（query 和 doc 分别 encode 再算 dot product）→ 快但粗糙。
>
> Rerank 用 **cross-encoder**（query 和 doc 拼一起喂 Transformer）→ 慢但精细，能捕捉 query-doc 交互。
>
> 标准做法：retrieve top-100 → rerank to top-5。**Rerank 提升召回准确率 20-40%**。

### 本节要点
- RAG = 检索外部知识 + 拼到 prompt + LLM 生成；
- 解决 LLM 静态知识 + 幻觉 + 引用追溯三大问题；
- Chunking 大小、embedding 模型选择、rerank 是三大工程坑；
- 当代趋势：语义切分 + BGE-M3/Qwen-Embedding + cross-encoder rerank。

---

## 10.2 向量数据库与检索工程

![Fig 10.2](figures/png/fig_10_2_vectordb.png)

**Fig 10.2 ｜** (a) 主流向量数据库延迟 vs 规模；(b) 选型决策矩阵。

### 主线故事

#### 向量数据库做什么

> **▎定义 10.2.1 — 向量数据库的核心 API**
>
> ```python
> db.upsert(id, vector, metadata)        # 写入
> db.query(query_vec, k=10, filter=...)  # 近邻查询
> db.delete(id)                           # 删除
> ```
>
> 关键技术：**ANN (Approximate Nearest Neighbor)** —— 用 HNSW、IVF、ScaNN 等算法把 O(N) 暴力查询降到 O(log N)。

#### 主流选型

| 场景 | 推荐 | 理由 |
|---|---|---|
| 个人项目 / Demo | **Chroma / Faiss** | pip 安装，无运维 |
| 已有 PostgreSQL | **pgvector** | 复用现有 DB |
| 中规模生产 (< 1B 向量) | **Qdrant / Milvus** | 开源 + 性能均衡 |
| 超大规模 (> 1B) | **Milvus / Pinecone** | 分布式 + 自动扩展 |
| Hybrid BM25 + 向量 | **Elasticsearch / OpenSearch** | 全文 + 向量统一 |
| Serverless | **Pinecone / Turbopuffer** | 按量付费 |

#### Hybrid Search：BM25 + 向量的双剑合璧

> **▎直觉 — 为什么需要 Hybrid？**
>
> - 向量擅长**语义匹配**（"心脏病" 匹配 "心血管疾病"）
> - BM25 擅长**关键词精确匹配**（"产品型号 XR-2049" 必须精确）
>
> Hybrid = 两种召回各拿一部分 → RRF (Reciprocal Rank Fusion) 合并。**对企业知识库特别有用**（型号、代码、错误编号等强精确匹配场景）。

#### 增量更新与多租户

> **▎Deep Dive — 工业级向量库的"非功能"要求**
>
> 1. **增量更新**：文档变了，要能局部重 embed + 更新索引，不能每次全量重建（10TB 数据全量重建要 1 天）
> 2. **多租户隔离**：B2B SaaS 场景，公司 A 的索引不能被公司 B 查询到
> 3. **TTL 过期**：临时文档自动到期
> 4. **加密存储**：embedding 也是敏感数据（可反推近似原文 → embedding inversion attack）
> 5. **备份与灾难恢复**：和传统 DB 一样要做

### 本节要点
- ANN 算法（HNSW/IVF）让 N 百万向量秒级搜索；
- 选型先问规模 + 延迟 + 是否需要 hybrid + 已有栈；
- Hybrid Search (BM25 + 向量) 对企业场景显著优于纯向量；
- 工业级要求：增量更新 + 多租户 + 加密。

---

## 10.3 RAG 评测：检索质量 > 生成质量

![Fig 10.3](figures/png/fig_10_3_rag_eval.png)

**Fig 10.3 ｜** (a) RAG 评测雷达：Naive vs Production；(b) 失败案例归因：80% 在检索阶段。

### 主线故事

#### 评测维度

> **▎定义 10.3.1 — RAG 评测六大维度**
>
> 1. **Recall@K**：top-K 中是否包含 ground truth 文档
> 2. **Precision**：top-K 中相关文档比例
> 3. **Faithfulness（引用准确）**：生成内容能否在 retrieved chunks 中找到支持
> 4. **Hallucination Rate**：生成内容中 unsupported claim 比例（越低越好）
> 5. **Answer Relevance**：回答与问题相关性
> 6. **End-to-End Accuracy**：人类评判的对错

#### 失败归因：80% 问题在检索

Fig 10.3(b) 显示真实生产 RAG 的失败案例分布：
- 22% 检索召回失败（没找到）
- 18% 检索排序差（找到但排后被截断）
- 16% 引用错误（用了无关 chunk 生成）
- 12% Chunk 太小（语义破坏）
- 10% Chunk 太大（噪声多）
- 12% Embedding 不匹配（多语言/领域不适配）
- 10% Prompt 格式问题

**80% 的问题在检索阶段**，调 prompt 收益小，调 chunking + embedding + rerank 收益大。

#### 评测工具

| 工具 | 特点 |
|---|---|
| **RAGAS** | 开源，全自动用 LLM 评 4 个维度 |
| **TruLens** | 开源，可视化 trace |
| **DeepEval** | 开源，单元测试风格 |
| **LangSmith** | LangChain 出品，付费 |
| **Phoenix (Arize)** | 开源，注重观测 |

> **▎例题 10.3.1 — 用 RAGAS 评一个 RAG**
>
> ```python
> from ragas import evaluate
> from ragas.metrics import faithfulness, answer_relevancy, context_precision
>
> result = evaluate(
>     dataset,  # (question, answer, contexts, ground_truth)
>     metrics=[faithfulness, answer_relevancy, context_precision]
> )
> # 输出每个维度 0-1 分数
> ```
>
> **重点**：评测**不依赖人类标注**——用 LLM 自动判断"answer 中每句话是否能从 contexts 推出"。

> **▎误区警告 — 只看"生成质量"会被骗**
>
> LLM 即使没检索到正确文档，也能生成**听起来对**的回答。所以**必须分开评测检索和生成**。
>
> 建议：每条评测样本同时报 Recall@5、Faithfulness、End-to-end Accuracy 三个数。

### 本节要点
- RAG 评测六大维度，不能用单一指标；
- 失败 80% 在检索阶段，调 retrieval > 调 prompt；
- RAGAS / TruLens 等工具支持自动化评测；
- 必须分开评测检索质量 + 生成质量，否则被 LLM "听起来对"骗到。

---

## 10.4 智能体三种范式：ReAct / Plan-and-Solve / Reflexion

![Fig 10.4](figures/png/fig_10_4_agent_loop.png)

**Fig 10.4 ｜** 三种 agent 范式：(a) ReAct 交错思考与行动；(b) Plan-and-Solve 先规划再执行；(c) Reflexion 失败-反思-重试。

### 主线故事

> **▎定义 10.4.1 — Agent (LLM-based)**
>
> 一个 **agent** = LLM (大脑) + 工具集 (手脚) + 一个让 LLM 决定"何时用什么工具"的 **控制循环**。

#### 范式 1: ReAct (Yao 2022)

最简单也最常用。LLM 交错输出 **Thought / Action / Observation**：

```
Thought: 我需要先查询用户的当前余额
Action: get_balance(user_id="u123")
Observation: 余额 ¥523.45

Thought: 用户问的是能不能买这个 ¥1000 的商品，余额不够
Action: send_message(text="您的余额不足，建议先充值...")
Observation: 消息已发送

Thought: 任务完成
```

适合**工具密集型、中等链长（3-10 步）**任务。LangChain / LlamaIndex 默认范式。

#### 范式 2: Plan-and-Solve (Wang 2023)

**先一次性规划完所有步骤，再依次执行**。优势：减少累积错误，适合任务结构清晰的场景。

```
Plan:
  1. 调用 API X 获取数据
  2. 过滤 status=active 的记录
  3. 用模型 Y 做预测
  4. 生成 PDF 报告

Step 1: ... (执行)
Step 2: ... (执行)
...
```

#### 范式 3: Reflexion (Shinn 2023)

**做完一次后让模型自评、反思、重试**。适合可自动验证的任务（数学、代码）：

```
Attempt 1: 写代码 → 跑 unit test → 失败
Reflect: "我忘了考虑空列表情况"
Attempt 2: 修正 → 重跑 → 成功
```

#### 三种范式对比

| | ReAct | Plan-and-Solve | Reflexion |
|---|---|---|---|
| **复杂度** | 低 | 中 | 高 |
| **延迟** | 短 | 中 | 长 |
| **适合任务** | 工具密集短链 | 已知任务结构 | 试错型 (代码/数学) |
| **失败模式** | 累积错误 | 计划失误 | 反思无限循环 |

> **▎直觉 — 怎么选**
>
> - 用户问"今天上海天气怎么样" → ReAct (1 步)
> - 用户问"做一个市场调研报告" → Plan-and-Solve (10 步固定)
> - 用户问"修复这个 bug" → Reflexion (改→测→反思→改)

#### Tool Use 的 API 规范

当代 LLM (GPT-4 / Claude / Gemini) 都支持 **function calling**：

```python
tools = [{
    "name": "get_weather",
    "description": "Get current weather for a city",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"]
    }
}]
# LLM 自动决定何时调用，返回结构化 JSON
```

**MCP (Model Context Protocol, Anthropic 2024)** 是 tools 的开放标准——让 tool servers 与 LLM clients 解耦。

> **▎Deep Dive — Anthropic 的 "Building Effective Agents" 五条法则**
>
> 1. **从最简单的开始**：ReAct 能用就别上 multi-agent
> 2. **明确工具的 description**：工具描述质量 = agent 表现的上限
> 3. **保留 escape hatch**：让 agent 知道"放弃，让人介入"
> 4. **设置 max steps**：防止无限循环烧钱
> 5. **观测 + 重放**：每次 trace 必须可重放调试

> **▎误区警告 — Agent 不是越复杂越好**
>
> 学术界喜欢炫复杂 multi-agent，但产业最佳实践（Anthropic, OpenAI）反复强调："**80% 任务用单 agent + 好工具就够**"。复杂 multi-agent 加调试难度 10×，benefit 边际。

### 本节要点
- ReAct = 思考与行动交错，最常用；
- Plan-and-Solve = 先规划再执行，适合结构清晰；
- Reflexion = 失败-反思-重试，适合可验证任务；
- Function calling 是当代 LLM 标配，MCP 是工具开放标准；
- 工业最佳实践：能简单就简单，能单 agent 就别 multi-agent。

---

## 10.5 多智能体协作 + 企业部署

![Fig 10.5](figures/png/fig_10_5_multiagent.png)

**Fig 10.5 ｜** 多智能体三种拓扑：Hub-spoke / Peer / Hierarchical。

### 主线故事

#### 多智能体拓扑

当任务确实超出单 agent 能力时（如"研究一个领域并写论文"），可以让多个 agent 协作：

| 拓扑 | 适合 | 风险 |
|---|---|---|
| **Hub-and-Spoke** | 任务可分解，由 orchestrator 派活 | orchestrator 单点失败 |
| **Peer-to-Peer** | 创意 / 辩论 / 多视角 | 容易陷入循环讨论 |
| **Hierarchical** | 大型项目分层管理 | 沟通成本指数增长 |

> **▎例题 10.5.1 — Anthropic Claude Code 的拓扑**
>
> Claude Code 用 **Hub-and-Spoke**：
> - Orchestrator: 主 Claude session（理解用户意图、统筹）
> - Spoke agents: subagent (用 Task tool 启动)，专责 explore / plan / general-purpose 等
> - 每个 spoke 完成后返回主 session
>
> 这种结构既能并行（多 spoke 同时跑），又有清晰的责任链。

#### 企业级 RAG + Agent 部署

![Fig 10.6](figures/png/fig_10_6_enterprise.png)

**Fig 10.6 ｜** 企业部署 6 层架构：数据源 / ETL+ACL / Embedding+VDB / Retrieval / LLM Gateway / Observability.

> **▎误区警告 — 企业级 RAG ≠ "Demo 放大"**
>
> Demo 是单文件、单用户、无监控。企业级要解决：
> 1. **数据接入**：异构数据源 (Confluence / SharePoint / Notion / Slack / DB / Files)，每种需要 connector
> 2. **权限**：每个 chunk 标注 owner/role/sensitivity；检索按用户权限过滤（Row-Level Security）
> 3. **审计**：每次查询留痕（GDPR / SOC2 合规要求）
> 4. **幻觉检测**：自动校验"生成内容是否在 retrieved chunks 中"
> 5. **成本控制**：LLM Gateway 限速 + 模型路由 (便宜模型干简单事)
> 6. **DLP 防泄漏**：敏感词过滤、PII 脱敏

> **▎Deep Dive — 权限注入的两种做法**
>
> 1. **Filter at retrieval**：query 时附带 user.permissions，VDB 在搜索时过滤掉用户无权限的 chunk
> 2. **Filter at chunking**：索引时按权限分桶建多个 collection，按用户路由
>
> 方法 1 更灵活但慢；方法 2 更快但权限变更要重建。**主流采用 1**。

#### 多 agent 系统的工程坑

| 坑 | 缓解 |
|---|---|
| Agent 间死循环讨论 | 设置 max-turn 上限 |
| Token 成本爆炸 | 每个 agent 单独限制 budget |
| 调试不可重现 | 全程结构化 logging + trace replay |
| 工具调用失败的级联 | 每个工具调用加 retry + fallback |
| 单 agent 错误污染下游 | 关键路径加 verifier agent |

### 本节要点
- 三种拓扑：Hub-spoke (orchestrator)、Peer (讨论)、Hierarchical (分层)；
- 企业部署 6 层：数据源 / ETL+ACL / Embedding / Retrieval / LLM Gateway / Observability；
- 权限、审计、幻觉、DLP 是企业核心非功能需求；
- 多 agent 工程坑：死循环、成本、调试、级联失败。

---

## 本章小结

读完本章你应该带走的 7 件事：

1. **RAG = 让 LLM 开卷考试**，解决静态知识 + 幻觉 + 引用追溯；
2. **Chunking / Embedding / Rerank** 是 RAG 三大工程坑，调它们 > 调 prompt；
3. **80% RAG 失败在检索**，必须分开评测检索 + 生成质量；
4. **Agent = LLM + 工具 + 控制循环**；ReAct / Plan-and-Solve / Reflexion 三大范式；
5. **Function calling + MCP** 是当代 LLM 工具调用标准；
6. **多智能体不是越复杂越好**，能单 agent 就别 multi-agent；
7. **企业 RAG 部署 80% 工作量在权限、审计、监控**，不是模型本身。

---

## 关键术语

| 中文 | English |
|---|---|
| 检索增强生成 | RAG |
| Chunking | Chunking |
| Embedding 模型 | Embedding Model |
| 向量数据库 | Vector Database |
| ANN 近邻搜索 | Approximate Nearest Neighbor |
| HNSW / IVF | HNSW / IVF |
| BM25 | BM25 |
| Hybrid Search | Hybrid Search |
| Cross-encoder / Rerank | Cross-encoder / Rerank |
| RAGAS | RAGAS |
| Faithfulness | Faithfulness |
| Hallucination Rate | 幻觉率 |
| Agent | 智能体 |
| ReAct | ReAct |
| Plan-and-Solve | Plan-and-Solve |
| Reflexion | Reflexion |
| Function Calling | 函数调用 |
| MCP | Model Context Protocol |
| Multi-Agent | 多智能体 |
| Hub-and-Spoke | 中心辐射 |
| ACL / RLS | 访问控制 / 行级安全 |
| LLM Gateway | LLM 网关 |
| DLP | 数据防泄漏 |

---

## 延伸阅读

- Lewis et al. (2020). *Retrieval-Augmented Generation*. NeurIPS. —— RAG 原始
- Yao et al. (2023). *ReAct*. ICLR.
- Wang et al. (2023). *Plan-and-Solve Prompting*. ACL.
- Shinn et al. (2023). *Reflexion*. NeurIPS.
- **Anthropic Engineering Blog** *Building Effective Agents* (2024) —— 必读
- **Anthropic** *Model Context Protocol* (2024) —— MCP 协议
- Karpukhin et al. (2020). *Dense Passage Retrieval*.
- Es et al. (2024). *RAGAS: Automated Evaluation of RAG*.
- Wang et al. (2024). *A Survey on LLM-based Multi-Agent Systems*.

---

> **下一章预告 (§11 多模态)**：本章把 LLM 接到了**外部知识库**和**外部工具**。下一章把 LLM 接到**外部感官**——视觉、听觉、3D。多模态大模型是 LLM 真正"理解世界"的关键扩展。
