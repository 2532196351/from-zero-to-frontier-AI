# 第 9 章 · 前沿大模型架构与效率技术

> **一句话**：当模型参数量达到万亿、上下文长度达到百万 token 时，**朴素 Transformer 几乎无法可扩展**。本章覆盖 2023+ 解决这些瓶颈的所有前沿技术：MoE 稀疏激活、MLA KV 压缩、Mamba 线性时间、BitNet 低比特、FlashAttention IO 优化。**这是本书最容易过时的一章**——80% 的内容是 2023 年后的工作。

---

## 学习目标

- **L1** 解释 MoE 中 top-k 路由 + load balancing loss 的作用；
- **L2** 推导 MLA (Multi-head Latent Attention) 的 KV 压缩原理；
- **L3** 比较 Mamba / RWKV / xLSTM 三种线性时间序列模型；
- **L4** 在 INT8 / INT4 / BitNet b1.58 三种精度下估算模型内存与速度；
- **L5** 设计一个 100k+ token 上下文长度的工程方案（FlashAttention + 分块 + 缓存复用）。

## 本章导读

§9 是 §7 Transformer 的"后传"——告诉你**怎么把这个架构推到极限**。5 节：

- §9.1 MoE 稀疏激活（容量 vs 计算解耦）
- §9.2 MLA KV cache 压缩（DeepSeek 的关键创新）
- §9.3 Mamba 状态空间模型（线性时间挑战 Transformer）
- §9.4 BitNet 量化（INT2 / 1.58-bit 的工程突破）
- §9.5 长上下文工程（系统级综合）
- §9.6 FlashAttention（systems contribution）

## 前置知识 Checklist

- [ ] §7 全章 Transformer（attention, KV cache, scaling）；
- [ ] §3.5 数值稳定性 + 混合精度；
- [ ] §8.4 LoRA（与 PEFT 思想相通）。

---

## 9.1 MoE：让"参数"与"计算"解耦

![Fig 9.1](figures/png/fig_9_1_moe.png)

**Fig 9.1 ｜** MoE: 8 个 experts 中 top-2 激活，计算量是 dense 模型的 1/4 但容量保持。

### 主线故事

> **▎定义 9.1.1 — Mixture of Experts (MoE)**
>
> 把 Transformer 的 FFN 层换成 N 个并行的 "expert FFN"。每个 token 通过一个 **gate** 选择 top-k 个 expert，只激活这些专家，其余 0 贡献。

#### 为什么 MoE 工作？

> **▎直觉 — 医院分诊**
>
> 每个病人（token）应该被分到合适的专科医生（expert）：内科病人不需要外科医生看。MoE 的 gate 学会"分诊"，**让计算资源只花在相关的 expert 上**。
>
> 同样总参数（8 个 expert = 8× FFN 参数），但每个 token 只走 2 个 → **算力相当于 2/8 = 0.25× dense 模型**。

#### Gate 设计

最简单：$\text{gate}(x) = \text{softmax}(W_g x)$，再取 top-k。

> **▎误区警告 — Load Balancing 是核心问题**
>
> 如果 gate 总把所有 token 路由到同一个 expert → 其他 expert 闲置，模型退化为单 expert。必须加 **auxiliary loss** 鼓励 expert 负载均衡：
>
> $$L_{aux} = \alpha \cdot N \cdot \sum_i f_i \cdot P_i$$
>
> 其中 f~i~ 是 expert i 的实际负载比例，P~i~ 是 gate 给 i 的平均概率。

#### 当代 MoE 模型

| 模型 | 总参数 | 激活参数 | E 数 | top-k |
|---|---|---|---|---|
| Switch Transformer (2021) | 1.6 T | 7B | 2048 | 1 |
| Mixtral 8×7B (2023) | 47B | 13B | 8 | 2 |
| **DeepSeek-V3 (2024)** | **671B** | **37B** | **256 + 1 shared** | **8** |
| Llama-4 Scout / Maverick (2025) | 109B / 400B | 17B | 16 / 128 | 1 |

> **▎例题 9.1.1 — 算 DeepSeek-V3 的实际成本**
>
> DeepSeek-V3: 671B 总参数, 37B 激活（每 token）。
> - 推理 FLOP = 2 × 37B × n~tokens~ ≈ dense 37B 模型水平
> - 显存 (FP16) = 671B × 2 ≈ 1.34 TB → 必须用张量并行分布到多 GPU
> - 实际效果 ≈ dense 70B+ 模型，但推理算力只有 1/2
>
> **这就是 MoE 的核心价值：解耦容量 vs 算力**。

### 本节要点
- MoE 把 FFN 换成 N 个 expert + gate，top-k 稀疏激活；
- 总参数 ≫ 激活参数 → 容量大但算力小；
- Load balancing loss 是 MoE 训练的关键；
- DeepSeek-V3 / Mixtral 是当代代表。

---

## 9.2 MLA：把 KV cache 压成低秩 latent

![Fig 9.2](figures/png/fig_9_2_mla.png)

**Fig 9.2 ｜** MHA: KV cache = n × h × d~k~；MLA: 共享低秩 latent → 节省 93% 内存。

### 主线故事

#### KV cache 是推理的命门

LLM 推理时 KV cache 内存正比于：
$$\text{KV mem} = 2 \cdot \text{layers} \cdot \text{heads} \cdot n \cdot d_k \cdot \text{precision}$$

70B Llama-3 在 n=8192, batch=1, BF16 下 ≈ 50 GB。**比模型权重还大**。

#### MLA 的低秩想法

> **▎公式 9.2.1 — MLA Compression**
>
> 不直接缓存所有 head 的 K, V。每层维护一个低秩"latent" $c \in \mathbb{R}^{n \times d_c}$，其中 $d_c \ll d_{model}$：
>
> $$c = x W_{DKV} \in \mathbb{R}^{n \times d_c}$$
>
> 推理时按 head 重建：
> $$K_i = c W_{UK}^{(i)}, \quad V_i = c W_{UV}^{(i)}$$

只缓存 c（小），推理时临时重建 $K_i, V_i$。

#### 实际节省

| 模型 | KV cache 算法 | 8k 上下文 KV 内存 |
|---|---|---|
| Llama-3-70B | MHA | ~50 GB |
| Llama-2-70B | GQA (8:1) | ~6.4 GB |
| **DeepSeek-V2** | **MLA** | **~3.6 GB** |
| **DeepSeek-V3** | **MLA + MoE** | **~4 GB** |

> **▎Deep Dive — MQA / GQA / MLA 的关系**
>
> - **MHA**: 每 head 独立 K, V
> - **MQA (Multi-Query)**: 所有 head 共享 1 个 K, V → 内存最省，质量损失大
> - **GQA (Grouped-Query)**: 把 head 分组，每组共享 K, V → 中庸 (Llama-2 用)
> - **MLA**: 不共享，而是 **低秩投影到 latent** → 既省内存又保留 head 独立性

> **▎误区警告 — MLA 不是免费午餐**
>
> MLA 推理时要"按 head 临时重建 K, V"，比直接读 cache 慢一点（计算开销）。但**内存节省远超计算代价**，整体推理 throughput 显著提升。

### 本节要点
- KV cache 在长上下文 LLM 是核心瓶颈；
- MLA = 共享低秩 latent + 按 head 重建 → 节省 90%+ 内存；
- DeepSeek-V2/V3 用 MLA 是其推理便宜的关键技术之一。

---

## 9.3 Mamba：线性时间 RNN 的复兴

![Fig 9.3](figures/png/fig_9_3_mamba.png)

**Fig 9.3 ｜** Mamba: input-dependent SSM + O(n) 复杂度。

### 主线故事

> **▎定义 9.3.1 — State Space Model (SSM)**
>
> 连续时间形式：
> $$h'(t) = A h(t) + B x(t), \quad y(t) = C h(t)$$
>
> 离散化后：
> $$h_t = \bar{A} h_{t-1} + \bar{B} x_t, \quad y_t = C h_t$$
>
> 看起来就是个 RNN——但用合适的 A, B, C 参数化可以达到 Transformer 级别的能力。

#### Mamba 的关键创新：Selective SSM

> **▎公式 9.3.1 — Mamba 的"selective"**
>
> 让 A (通过 Δ), B, C 都依赖输入 x：
> $$\Delta_t = \text{softplus}(W_\Delta x_t), \quad B_t = W_B x_t, \quad C_t = W_C x_t$$
>
> 这让 SSM 能**选择性记忆/遗忘**——遇到重要 token 大胆更新，否则保留旧状态。
>
> 这弥补了传统线性 RNN 的关键缺陷（无法处理"重要性差异"）。

#### Mamba vs Transformer

| 维度 | Transformer | Mamba |
|---|---|---|
| 复杂度 | O(n²) | **O(n)** |
| 推理 | O(n) per token (用 KV cache) | O(1) per token |
| 长程依赖 | 强 (full attention) | 中（受 SSM 容量限制） |
| 训练稳定性 | 高 | 中 |
| 工程成熟度 | 极高 | 中 |

> **▎Deep Dive — Mamba 在哪些场景胜过 Transformer**
>
> 2024 年实证：
> - **超长序列** (> 100k tokens)：Mamba 显著快
> - **DNA / 基因组**：Mamba 表现强于 Transformer
> - **简短语言任务**：Transformer 仍胜
>
> 趋势：**Hybrid 架构 (Jamba, Zamba)** —— Mamba 块 + Attention 块交替，兼具两者优势。

#### RWKV / xLSTM 是 Mamba 的近亲

| 方法 | 思路 |
|---|---|
| **RWKV** (Peng 2023) | 用线性 attention 重新参数化 RNN |
| **xLSTM** (Beck 2024) | LSTM 现代化（移除遗忘门饱和） |
| **Mamba** (Gu & Dao 2024) | Selective SSM |
| **Jamba** (AI21 2024) | Mamba + Attention 混合 |

### 本节要点
- Mamba = selective SSM，O(n) 复杂度，对超长序列友好；
- 现实中很难完全替代 Transformer，混合架构是当代趋势；
- RWKV / xLSTM 是相关的线性时间复兴尝试。

---

## 9.4 BitNet：极致量化与硬件协同

![Fig 9.4](figures/png/fig_9_4_bitnet.png)

**Fig 9.4 ｜** BitNet b1.58 三值权重 + 推理速度 30×。

### 主线故事

#### 量化精度演进

| 精度 | bits | 70B 内存 | 推理速度 |
|---|---|---|---|
| FP32 | 32 | 280 GB | 1× |
| FP16 / BF16 | 16 | 140 GB | 2× |
| INT8 | 8 | 70 GB | 4× |
| INT4 (GPTQ / AWQ) | 4 | 35 GB | 8× |
| **BitNet b1.58** | **1.58** | **11 GB** | **30×** |

#### BitNet b1.58 的设计

> **▎定义 9.4.1 — BitNet b1.58 (Wang 2024)**
>
> 权重只取三个值：$\{-1, 0, +1\}$。每个权重需要 $\log_2(3) \approx 1.58$ bits 存储。
>
> 推理时矩阵乘 $W \cdot x$ 退化为加法（W=+1）/ 减法（W=-1）/ 跳过（W=0）→ 无需乘法！

> **▎直觉 — 为什么三值能 work？**
>
> 传统量化把高精度模型"压"到低精度，损失精度。BitNet 反过来：**从头开始用三值训练**，整个 forward / backward / optimizer 都适配三值。结果：能匹敌 FP16 训练的质量。
>
> "From the ground up"是关键——量化感知训练 (QAT) vs 训后量化 (PTQ) 是两条不同路。

#### 硬件协同

> **▎Deep Dive — 为什么 BitNet 让 AI 芯片设计者兴奋**
>
> 现代 GPU (A100/H100) 的设计假设是"高精度浮点乘加"。BitNet 让"加法主导"成为可能：
> - 加法器面积比乘法器小 ~10×
> - 功耗降 5-10×
> - 可设计专用低比特加速器 (类似 Tenstorrent, Groq)
>
> **对 Kobe 这样的微电子 / AI 芯片方向同学**：BitNet 可能开启"量化原生"芯片设计的新方向。

> **▎误区警告 — BitNet 还在早期**
>
> BitNet 2024 论文只展示了 700B 以下的训练。**1T+ 级别的稳定性、long-context 能力、复杂推理任务的鲁棒性都未完全验证**。当前 (2025) 产业级模型仍以 FP8 / FP16 + 低比特 inference 为主。

### 本节要点
- BitNet b1.58 把权重压到 ~1.58 bits（三值），矩阵乘退化为加法；
- 内存节省 ~25×，推理速度 30×；
- 对 AI 芯片设计有深远影响；
- 当前还在早期，未广泛产业部署。

---

## 9.5 长上下文工程：系统级综合

![Fig 9.5](figures/png/fig_9_5_long_context.png)

**Fig 9.5 ｜** 长上下文 5 层技术栈：位置编码 / Attention 算子 / KV 缓存 / 训练 / 推理服务。

### 主线故事

GPT-4 128k → Claude 200k → Gemini 1M → Magic 100M 上下文。每一次飞跃都是 5 层技术协同的结果：

#### 5 层技术栈

1. **位置编码**：RoPE + YaRN/NTK-aware scaling
2. **Attention 算子**：FlashAttention 1/2/3, Sliding Window (Mistral), Linear Attention
3. **KV 缓存**：MLA (DeepSeek), MQA / GQA, PagedAttention (vLLM)
4. **训练策略**：long-doc 数据 + curriculum (短到长) + Context Parallelism
5. **推理服务**：PagedAttention + Continuous Batching + RAG offload

#### 一个工程级 100k+ 上下文方案

> **▎例题 9.5.1 — 把 Llama-3-70B 扩展到 128k**
>
> 1. **位置编码**：把 RoPE 的 base 从 10000 调到 500000（YaRN scaling）
> 2. **训练**：在 32k → 64k → 128k 长文档上 continued pretraining
> 3. **Attention**：FlashAttention-3 必备
> 4. **KV cache**：从 GQA → MLA 节省 80% 内存
> 5. **推理服务**：vLLM PagedAttention + KV cache offloading 到 CPU 内存
>
> 工程预算：约 2 周 + 1024 H100 训练时间。

#### 长上下文 ≠ 长上下文理解

> **▎误区警告 — Lost in the Middle (Liu 2024)**
>
> 即使模型"支持 1M 上下文"，实际能利用的有效信息**集中在开头和结尾**，中段位置回忆率显著低。
>
> 实践建议：
> - 关键 prompt 放在**开头 + 结尾**
> - RAG 而非 long-context 是更可靠的"扩展记忆"方式
> - 评测时用 Needle-in-a-Haystack / RULER 而非仅看 perplexity

### 本节要点
- 长上下文是 5 层技术栈的系统工程；
- 位置编码 / FlashAttention / KV 压缩 / 训练 curriculum / 服务化 缺一不可；
- "支持 1M" ≠ "能用 1M"，Lost in the Middle 是普遍问题。

---

## 9.6 FlashAttention：systems 改变 LLM 训练

![Fig 9.6](figures/png/fig_9_6_flashattention.png)

**Fig 9.6 ｜** GPU 内存层级 + FlashAttention IO-aware tiling。

### 主线故事

#### GPU 内存层级

| 层级 | 大小 | 速度 |
|---|---|---|
| HBM (高带宽内存) | 80 GB | 2 TB/s |
| L2 Cache | 40 MB | 5 TB/s |
| L1 / SRAM | 192 KB | 19 TB/s |
| Registers | 256 KB total | 50+ TB/s |

**速度差 200×**。传统 attention 反复读写 HBM → bottleneck。

#### FlashAttention 的核心 idea

> **▎算法 9.6.1 — FlashAttention (Dao 2022)**
>
> 1. 把 Q, K, V 切成小块 (典型 64×64 块)
> 2. **每次只把一个 Q-tile + K-tile + V-tile 加载到 SRAM**
> 3. 在 SRAM 内完成 softmax + matmul（融合 op）
> 4. 用"online softmax"算法 (Milakov 2018) 增量累加结果
> 5. 不需要把 n×n 注意力矩阵物化到 HBM

#### Online Softmax

> **▎Deep Dive — Online Softmax 是技术核心**
>
> 标准 softmax 需要看到所有 logits 再算 max + sum。FlashAttention 增量算：
>
> 看到新 block 时：
> 1. 更新 running max: $m_{\text{new}} = \max(m_{\text{old}}, \text{block max})$
> 2. rescale running sum 与累加: $\ell_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} \cdot \ell_{\text{old}} + \sum e^{z - m_{\text{new}}}$
> 3. 输出累加: $O_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} \cdot O_{\text{old}} + (\cdots) V_{\text{block}}$
>
> 数学保证：增量结果 ≡ 一次性算的结果。

#### 结果

| 指标 | 标准 Attention | FlashAttention |
|---|---|---|
| 内存 | O(n^2^) | **O(n)** |
| 速度 | 1× | **2-4×** |
| 最长支持序列 | ~8k | **100k+** |

#### FlashAttention 的演进

- **FA1** (2022): 核心算法
- **FA2** (2023): 更好的 workload partition + parallelism
- **FA3** (2024): Hopper 架构 (H100) 专用优化，再 2× 提升

> **▎直觉 — 为什么 FlashAttention 是"systems contribution"**
>
> 它不是新算法（数学上等价于标准 attention），而是**重新设计了内存访问模式**。这种"软硬件协同设计"是当代 AI systems 研究的典范——你必须既懂 attention 数学，又懂 GPU 内存层级。

### 本节要点
- GPU 内存层级速度差 200×，IO 是瓶颈；
- FlashAttention 用 tiling + online softmax 把 attention 物化避免；
- 内存 O(n^2^) → O(n)，速度 2-4×；
- FA1/2/3 + FA-Hopper 是当代训练标配。

---

## 本章小结

1. **MoE** 解耦"参数容量"与"推理算力"，DeepSeek-V3 是当代代表；
2. **MLA** 把 KV cache 压成低秩 latent，节省 90% 内存；
3. **Mamba** 复兴线性时间 RNN，O(n) 复杂度挑战 Transformer；
4. **BitNet b1.58** 用三值权重换 30× 速度，影响 AI 芯片设计；
5. **长上下文** = 5 层技术栈协同（位置编码 / Attention / KV / 训练 / 服务）；
6. **FlashAttention** = systems contribution，是当代 LLM 训练命脉。

---

## 关键术语

| 中文 | English |
|---|---|
| 混合专家 / 路由 | MoE / Top-k Routing |
| Load Balancing Loss | 负载均衡损失 |
| Multi-head Latent Attention | MLA |
| Multi-Query / Grouped-Query | MQA / GQA |
| 状态空间模型 | State Space Model (SSM) |
| Mamba / Selective SSM | (同名) |
| RWKV / xLSTM | (同名) |
| 量化 (PTQ / QAT) | Post-Training / Quantization-Aware Training |
| GPTQ / AWQ | (同名) |
| BitNet b1.58 | BitNet 1.58-bit |
| FlashAttention | (同名) |
| Online Softmax | 在线 softmax |
| PagedAttention (vLLM) | (同名) |
| Sliding Window Attention | Mistral 滑动窗口 |
| Ring Attention | 跨 GPU 注意力 |
| YaRN / NTK-aware scaling | RoPE 长度扩展 |
| Lost in the Middle | 中段衰减 |

---

## 延伸阅读

- Shazeer et al. (2017). *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*
- Fedus et al. (2022). *Switch Transformer*
- DeepSeek-V2/V3 Technical Reports (2024)
- Gu & Dao (2024). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*
- Dao et al. (2022/2023/2024). *FlashAttention 1/2/3*
- Wang et al. (2024). *BitNet b1.58*
- Liu et al. (2024). *Lost in the Middle*. TACL
- Kwon et al. (2023). *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM)

---

> **下一章预告 (§10 RAG/Agent)**：把 LLM 接到外部知识库与工具——你已经学过了。下一章 §11 是接外部感官（视觉、听觉、3D）的多模态。
