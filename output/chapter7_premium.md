# 第 7 章 · Transformer 与大语言模型基础

> **一句话**：如果你只想从本书学一章，就是这一章 —— 它讲明白了 2017 年之后所有"GPT-X、Claude-Y、Gemini-Z"的发动机舱长什么样、为什么这样长、以及它的局限在哪里。

---

## 学习目标

读完本章你应当能：

- **L1** 推导 scaled dot-product attention 的所有矩阵形状变换，并在草稿纸上手算一个 3 token 的例子；
- **L2** 区分 Encoder-only / Decoder-only / Encoder-Decoder 三种范式各自适合的任务，并解释当代 LLM 为什么几乎都选 Decoder-only；
- **L3** 实现一个最小可工作的 Transformer encoder block（PyTorch ≤ 50 行）；
- **L4** 比较 Sinusoidal / RoPE / ALiBi / NoPE 四种位置编码的优劣，并解释长上下文外推为什么是工程难题；
- **L5** 用 Kaplan 与 Chinchilla 的 Scaling Laws 估算"给定算力预算，最优的模型大小 vs. 数据量"；
- **L6** 看到"涌现能力"的报道时，立刻反问是否是评测指标 artifact（Schaeffer 2023）。

## 本章导读

Transformer 不是 AI 历史上**最聪明**的设计——它是**最适合并行计算**的设计。这一点决定了后续所有事情：能被并行的架构能被 scaling，能被 scaling 的架构能从经验工艺变成工程预测，能被工程预测的架构能撬动百亿美元投资，撬动百亿投资的架构最终主宰生态。

本章按"**从一个 token 到一个完整模型**"的顺序展开：
- §7.1 token 怎么进来（Tokenization + Embedding）；
- §7.2 token 怎么相互作用（Attention 矩阵流水线 + 三种架构变体）；
- §7.3 token 怎么知道自己的位置（位置编码） + 怎么处理超长上下文；
- §7.4 把模型放大要按什么比例（Scaling Laws）；
- §7.5 放大后的"涌现"到底是真相变还是 artifact。

每一节的主线**只要求高中数学**；研究生级深度推导都下沉到 ▎Deep Dive box。

## 前置知识 Checklist

- [ ] §2.1 向量、矩阵、张量；
- [ ] §2.5 信息论（熵、KL、交叉熵）；
- [ ] §5 全章 神经网络基础（MLP / 反向传播 / 残差连接 / LayerNorm）；
- [ ] §6.3 注意力机制的史前架构（attention as alignment）—— 若没看，本章 §7.2 会给一段补；
- [ ] 能读简单的 PyTorch 代码（不要求会写新的）。

---

## 7.1 Tokenization 与 Embedding：让文字变成数字

![Fig 7.1](figures/png/fig_7_1_tokenization.png)

**Fig 7.1 ｜** 字符级 / 词级 / 子词 BPE 三种 tokenization 粒度的对比。BPE 是现代 LLM 标准。

### 主线故事

模型不认字，只认数字。要让 GPT 理解"人工智能改变世界"这 8 个汉字，必须先把它们变成数字序列——这一步叫 **tokenization (分词)**。然后每个 token 再被映射成一个高维向量——这一步叫 **embedding (嵌入)**。

> **▎定义 7.1.1 — Token / Tokenizer / Vocabulary**
>
> - **Token**：模型处理的最小语言单位。可以是一个字符、一个词、或一段子词。
> - **Tokenizer**：把字符串切成 token 序列的算法。
> - **Vocabulary (词表)**：tokenizer 认识的所有 token 集合，每个 token 对应一个唯一整数 ID。典型 LLM 词表大小 32k–256k。
>
> 例：输入 `"Tokenization is fundamental"` → BPE tokenizer 输出 → `["Token", "ization", "▁is", "▁fund", "amental"]` → ID 序列 `[8347, 1635, 318, 8002, 6062]`。

#### 三种粒度的取舍

Fig 7.1 展示了三种主要的切分粒度。它们的核心矛盾是 **词表大小 vs 序列长度 vs 语义密度** 的三角权衡：

| 粒度 | 词表 | 序列长度 | 优点 | 缺点 |
|---|---|---|---|---|
| **字符级** | 极小 (~100) | 极长 | 无 OOV，多语言公平 | 单 token 几乎无语义 |
| **词级** | 极大 (~10⁶) | 短 | 语义密度高 | 词表爆炸 / OOV / 形态丰富语言惨 |
| **子词 (BPE)** | 中等 (~10⁵) | 中等 | 平衡 | 切分边界对模型行为有影响 |

> **▎直觉 — 为什么子词赢了**
>
> 想象你要发明一个新单词 "antidisestablishmentarianism"（反对取消国教运动）。
> - 字符级：模型见过 26 个字母，但要从 28 个字符里"组装"出这个词的意义，太碎；
> - 词级：词表里没这个词，OOV，模型完全无法处理；
> - 子词：切成 `anti + dis + establish + ment + arian + ism`，每个子词都见过且各自有语义，模型组合出整体意义。

#### BPE：从字符出发的贪心合并

**BPE (Byte-Pair Encoding)** 是子词算法的代表，原本是 1994 年提出的文本压缩算法，2016 年被 Sennrich 等人引入 NLP。算法极简：

> **▎例题 7.1.1 — BPE 训练 5 步走一遍**
>
> 输入语料只有 4 个词：`low (5 次)`, `lower (2 次)`, `newest (6 次)`, `widest (3 次)`。
>
> **Step 0** 初始化：把每个词拆成字符 + 词尾标记 `</w>`。词表 = {l, o, w, e, r, n, s, t, i, d, </w>}.
>
> **Step 1** 统计相邻字符对频率：(e, s) 出现 6+3=9 次，最高。合并为新 token `es`。
>
> **Step 2** 重新统计：(es, t) 出现 9 次，最高。合并为 `est`。
>
> **Step 3** (l, o) 出现 7 次，合并为 `lo`。
>
> **Step 4** (lo, w) 出现 7 次，合并为 `low`。
>
> **Step 5** (n, e) 出现 6 次，合并为 `ne`。
>
> 继续直到达到目标词表大小。**关键观察**：高频词（low）被合并为单 token，低频词（widest）保留多子词形式。新词如 "lowest" 会被切成 `low + est`——**完全无需在词表里见过**。

#### Embedding：从 ID 到稠密向量

每个 token ID 被映射到一个 d 维稠密向量（典型 d = 768、4096、8192）。这一步通过一个**查找表**实现：

```python
# PyTorch 一行代码
embedding_layer = nn.Embedding(vocab_size, d_model)
token_ids = torch.tensor([8347, 1635, 318, 8002, 6062])  # 5 tokens
embeddings = embedding_layer(token_ids)  # shape: [5, d_model]
```

> **▎定义 7.1.2 — Embedding 矩阵 E**
>
> E 是一个形状为 `[vocab_size × d_model]` 的可学习参数矩阵。第 i 行 `E[i, :]` 是第 i 个 token 的 d~model~ 维向量表示。模型训练时，这个矩阵和其他参数一起被梯度下降优化。

embedding 的"几何"含义：相似含义的 token 会在 d~model~ 空间里靠近。Word2Vec (2013) 第一次系统展示这一点——`king - man + woman ≈ queen`。LLM 时代的 embedding 远比 Word2Vec 复杂，但本质相同。

> **▎Deep Dive — Embedding 矩阵在大模型里有多大？**
>
> 假设 vocab_size = 128k，d~model~ = 4096：
> embedding 参数量 = 128,000 × 4,096 = **5.24 亿参数**
>
> 对于 7B 模型，**embedding 层占 ~7.5% 总参数**。Llama / Qwen 等模型把输入 embedding 和输出投影 `W_unembed` 做 **weight tying** (共享同一矩阵)，节省一半。

#### Tokenization 对多语言、代码、数学的影响

**多语言不公平**：如果训练语料英语为主，BPE 会把英语合并到很长的子词，而把中文、阿拉伯语等切到单字符。结果是同样含义的内容，中文要消耗更多 token——这叫 **"token tax"**。OpenAI tokenizer 处理 `"人工智能"` 需要 8 个 token，处理 `"AI"` 只需要 1 个。

**代码 token 化敏感**：`==` 在 Python 是相等比较，但 BPE 可能切成 `=` + `=`，破坏语法理解。所以代码 LLM（如 CodeLlama、DeepSeek-Coder）会**扩展词表**，把常见运算符、关键字作为单 token。

**数学 LaTeX 灾难**：`\frac{a}{b}` 被 BPE 切碎，模型几乎无法记住完整的数学结构。这是 LLM 推理数学题时容易"算错"的根因之一——不是模型笨，是输入碎了。

> **▎误区警告 — 不要混淆"模型上下文长度"和"token 数量"**
>
> "GPT-4 支持 128k 上下文" 指的是 **token 数**，不是字符数。
> - 128k token 英文 ≈ 96k 单词 ≈ 200 页书；
> - 128k token 中文 ≈ 64k 汉字 ≈ 50 页书；
> - 128k token Python 代码 ≈ 30 万行（注释多时）。
>
> 同样的"上下文窗口大小"，不同语言/格式的实际容量天差地别。

### 本节要点
- **Tokenization = 字符串 → 整数序列**；现代 LLM 用 BPE / SentencePiece；
- **Embedding = 整数 → 稠密向量**；矩阵 E 是可学习参数，在大模型里占比可观；
- 词表大小 / 序列长度 / 语义密度 是无法同时优化的三角；
- 多语言、代码、数学的能力深受 tokenization 选择影响。

---

## 7.2 Attention 与三种架构：让 token 学会"相互对话"

![Fig 7.2](figures/png/fig_7_2_attention.png)

**Fig 7.2 ｜** Scaled Dot-Product Attention 矩阵流水线。这是 Transformer 唯一**真正新**的部分，所有其他组件都是借用既有技术。

### 主线故事

把 token 变成向量后，下一步问题是：**第 5 个 token 应该关注（attend to）前面哪些 token？** 不同任务下答案不同：
- 翻译：法语句子的"它"对应英文哪个名词？
- 摘要：哪些原文句子对总结最重要？
- 编程：括号闭合时该匹配哪个开括号？

Transformer 的核心创新是：**让模型自己学这个"该关注谁"**，而不是手工设计规则。机制叫 **scaled dot-product attention**。

#### 公式背后的直觉

> **▎定理 7.2.1 — Scaled Dot-Product Attention**
>
> 给定 n 个 token，每个 token 通过线性变换得到 query、key、value 三个向量（维度均为 d~k~）：
>
> $$ \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\dfrac{QK^{T}}{\sqrt{d_k}} + M\right) V $$
>
> 其中 Q ∈ ℝⁿˣᵈᵏ, K ∈ ℝⁿˣᵈᵏ, V ∈ ℝⁿˣᵈᵛ, M 是掩码矩阵（可选）。

来一步步拆这个公式：

> **▎直觉 — 班级讨论的比喻**
>
> 把 n 个 token 想象成 n 个学生，每人手里有三张卡片：
> - **Query 卡 Q~i~**：写着"我想了解什么"；
> - **Key 卡 K~i~**：写着"我能提供什么"；
> - **Value 卡 V~i~**：写着"如果你要我的信息，这就是内容"。
>
> 第 i 个学生想发言时，会把自己的 Q~i~ 和**所有人**的 K~j~ 比一比相似度（点积），相似度高的人贡献多。然后按相似度加权所有人的 V~j~ 求和——这就是 i 的输出。
>
> 这个机制让每个 token 同时考虑所有其他 token 的信息——**全连接的"虚拟图"**。

> **▎例题 7.2.1 — 手算一个 3 token 的 attention**
>
> 设 n = 3, d~k~ = 2，
> $$ Q = K = V = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{pmatrix} $$
>
> Step 1 算 QK^T^：
> $$ QK^T = \begin{pmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 2 \end{pmatrix} $$
>
> Step 2 除 $\sqrt{d_k} = \sqrt{2} \approx 1.414$：
> $$ \frac{QK^T}{\sqrt{2}} \approx \begin{pmatrix} 0.71 & 0 & 0.71 \\ 0 & 0.71 & 0.71 \\ 0.71 & 0.71 & 1.41 \end{pmatrix} $$
>
> Step 3 行 softmax：每行减去最大值再 exp / 归一化。第 1 行得到 ≈ (0.42, 0.21, 0.37)。
>
> Step 4 乘 V：第 1 个 token 输出 = 0.42·(1,0) + 0.21·(0,1) + 0.37·(1,1) = (0.79, 0.58)。
>
> **观察**：第 1 个 token 主要关注自己（0.42）和第 3 个（0.37，因为第 3 个 K 与第 1 个 Q 内积最大）。

#### 为什么要除以 √d~k~？

> **▎Deep Dive — 缩放的统计学理由**
>
> 假设 Q、K 的元素是独立的零均值单位方差随机变量，则 QK^T^ 的元素均值 0，**方差 = d~k~**。当 d~k~ 很大（如 64、128）时，QK^T^ 元素的量级会很大，进入 softmax 后梯度几乎全部集中在最大值处（梯度消失）。
>
> 除以 $\sqrt{d_k}$ 后方差归一化为 1，softmax 分布平稳，梯度健康。这是 Vaswani 2017 论文的关键调参 —— 看似小动作，实际是训练稳定性的命脉。

#### Multi-Head：多角度并行

单个 attention 只学一种"该关注谁"的模式。**Multi-Head Attention (MHA)** 把 d~model~ 拆成 h 份，每份独立做 attention，最后拼回。

![Fig 7.3](figures/png/fig_7_3_multihead.png)

**Fig 7.3 ｜** Multi-Head Attention：在不同子空间并行学不同模式。h 通常取 8 / 16 / 32 / 64。

> **▎定理 7.2.2 — Multi-Head Attention**
>
> $$ \mathrm{MHA}(Q, K, V) = \mathrm{Concat}(\mathrm{head}_1, \cdots, \mathrm{head}_h) W^O $$
>
> 其中 $\mathrm{head}_i = \mathrm{Attention}(QW_i^Q, KW_i^K, VW_i^V)$，每个 head 维度 $d_k = d_{model}/h$。

> **▎直觉**：单头 attention = 班级"自由讨论"，所有人讨论一个话题。多头 = 把班级分成 h 个小组，每组讨论一个话题（句法 / 共指 / 主题 / 数值），最后汇总。**总计算量不变，但表达力更丰富**。

#### 三种 Transformer 范式

![Fig 7.4](figures/png/fig_7_4_transformer_arch.png)

**Fig 7.4 ｜** 原始 Transformer 的 Encoder + Decoder。三种当代变体是这张图的子集。

Vaswani 2017 原始论文设计的是 **Encoder-Decoder** 架构（机器翻译用）。后来出现三种变体：

| 范式 | 代表 | 适合任务 | 结构特点 |
|---|---|---|---|
| **Encoder-only** | BERT, RoBERTa, DeBERTa | 文本分类、句子嵌入、NER | 双向 attention，无掩码 |
| **Decoder-only** | GPT, Claude, LLaMA, Qwen | 文本生成、对话、推理 | 因果掩码（只看左边） |
| **Encoder-Decoder** | T5, BART, FLAN-T5 | 翻译、摘要、问答 | 编码源端 → 跨注意力解码 |

> **▎历史 7.2.1 — 为什么 Decoder-only 赢了？**
>
> 2018 GPT-1 发表时，业界主流是 BERT 的 encoder-only。到 2022 ChatGPT 出来，decoder-only 一统天下。原因有三：
> 1. **生成统一**：分类、问答、推理、写代码，全部可以表述为"续写"。一个 decoder-only 模型能干完所有事；
> 2. **训练简单**：因果掩码让训练和推理用同一套机制；
> 3. **Scaling 干净**：参数往上加效果稳定上升，没有 BERT 那种"双向掩码训练"的复杂目标。

> **▎误区警告 — "Transformer = LLM"**
>
> Transformer **是一种架构**，LLM **是一类使用 Transformer 的模型**。视觉 Transformer (ViT) 不是 LLM；蛋白结构 Transformer (AlphaFold) 不是 LLM。本章讲 Transformer 的通用机制；§7.4 讨论它在大语言模型上的特殊 scaling 行为。

#### KV Cache：推理速度的命门

Decoder-only 模型推理时一个 token 一个 token 地生成。如果每生成一个 token 都重算整个序列的 attention，复杂度是 O(n²)。**KV Cache** 把已计算的 K 和 V 矩阵缓存起来，每步只计算新 token 的 Q、K、V，把复杂度降到 O(n)。

> **▎Deep Dive — KV Cache 的内存代价**
>
> 对每个 batch、每个 head、每个层、每个 token，要缓存一个 d~k~ 维 K 向量和一个 d~v~ 维 V 向量。
>
> 假设 batch=1, n=2048, layers=32, heads=32, d~k~=128, FP16：
>
> KV cache 内存 = 2 × n × layers × heads × d~k~ × 2 bytes
> = 2 × 2048 × 32 × 32 × 128 × 2 ≈ **1.07 GB**
>
> 这就是为什么"GPT-4 服务 100 万用户"需要的不是更多算力，而是**更多显存**——每个并发用户都占一份 KV cache。MLA、MQA、GQA 等技术（§9）专门解决这个问题。

### 本节要点
- Attention 是 Transformer 唯一真正新的部分，公式只有 1 行；
- Multi-Head = 在多个子空间并行学不同的注意力模式；
- 三种架构变体：Encoder-only 适合理解、Decoder-only 适合生成（当代主流）、Encoder-Decoder 适合条件生成；
- KV Cache 是推理优化的命门，催生了 MLA / MQA / GQA 等大模型架构创新。

---

## 7.3 位置编码与长上下文：让模型知道"谁在哪"

![Fig 7.5](figures/png/fig_7_5_position_encoding.png)

**Fig 7.5 ｜** 四种位置编码方案的注意力衰减曲线（左）和长度外推能力（右）。RoPE 是当前主流。

### 主线故事

Attention 有一个**反直觉的特性**：它对 token 顺序完全无感。"我打你"和"你打我"在 attention 看来是同一组 token，相互关注模式相同——这显然不对。

> **▎定义 7.3.1 — Permutation Equivariance（置换等变）**
>
> 一个函数 f 是置换等变的，当且仅当 f(P·X) = P·f(X) 对任意置换矩阵 P 成立。
> 纯 attention 是置换等变的——所以必须额外注入位置信息。

#### 四种位置编码方案

> **▎方案 7.3.1 — Sinusoidal (Vaswani 2017)**
> 用正余弦函数为每个位置 pos 和每个维度 i 生成一个固定值：
> $$ \mathrm{PE}(\text{pos}, 2i) = \sin(\text{pos}/10000^{2i/d}) $$
> $$ \mathrm{PE}(\text{pos}, 2i+1) = \cos(\text{pos}/10000^{2i/d}) $$
> 加到 input embedding 上。**优点**：无参数。**缺点**：只编码绝对位置，长度外推不稳定。

> **▎方案 7.3.2 — RoPE (Rotary Position Embedding, Su 2021)**
> 不加位置向量，而是把 Q 和 K 的每对维度做 2D 旋转，旋转角度与位置成正比：
> $$ R_\theta = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}, \quad \theta_i = \text{pos}/10000^{2i/d} $$
> **优点**：内积自然变成相对位置的函数；外推性好；已成 LLaMA / Qwen / DeepSeek 标准。

> **▎方案 7.3.3 — ALiBi (Press 2022)**
> 不显式编码位置，直接在 attention logits 上加线性距离偏置：
> $$ \mathrm{attn}_{i,j} = q_i \cdot k_j - m \cdot |i - j| $$
> 其中 m 是 head-specific 斜率。**优点**：长度外推**极强**（16× 训练长度仍工作）。

> **▎方案 7.3.4 — NoPE (Kazemnejad 2023)**
> 干脆不加位置编码！让模型自己从因果掩码中**推断**位置。**优点**：理论最干净。**缺点**：训练慢；只在 decoder-only 中可行。

#### 长上下文的工程现实

把模型从 4k 上下文扩到 128k、1M、10M 是一个**系统工程**问题，不是单一技术：

| 维度 | 技术 |
|---|---|
| **位置编码** | RoPE + YaRN/NTK-aware scaling |
| **Attention 内存** | FlashAttention (Dao 2022) IO-aware tiling |
| **KV Cache 内存** | MLA (DeepSeek), MQA, GQA |
| **训练数据** | Long-doc 数据集 + curriculum (短到长) |
| **推理服务** | PagedAttention (vLLM), Ring Attention |
| **评测** | Needle-in-Haystack, RULER benchmark |

> **▎Deep Dive — FlashAttention 为什么这么重要？**
>
> 标准 attention 需要把 $n \times n$ 的 softmax 矩阵物化到 HBM (GPU 高带宽内存)。n=8192 时，FP16 下这是 128 MB——一次 attention 操作。
>
> FlashAttention 的核心 idea：**别物化整个矩阵**。把 Q、K、V 分块加载到 SRAM，逐块算 softmax 和加权和，最后融合。
>
> 结果：内存 O(n²) → O(n)，速度 2-4× 提升，并支持更长序列。是大模型时代最重要的 systems contribution 之一。

> **▎误区警告 — 长上下文 ≠ 长上下文理解**
>
> 即使模型"支持 1M 上下文"，**实际能利用的有效信息**可能小得多。Liu et al. 2024 *Lost in the Middle* 显示：模型对中间 50% 位置的信息回忆率显著低于开头和结尾。设计应用时（如 RAG）必须把关键信息放在 prompt 开头或结尾。

### 本节要点
- Attention 本身没有位置感，必须额外注入；
- 主流四种方案：Sinusoidal / RoPE / ALiBi / NoPE，权衡表达力 vs 外推；
- 长上下文是系统工程：位置编码 + 内存优化 + KV 压缩 + 推理服务全栈协同；
- 即使支持长上下文，**中段衰减**仍是普遍问题。

---

## 7.4 Scaling Laws：从经验工艺到工程预测

![Fig 7.6](figures/png/fig_7_6_scaling_laws.png)

**Fig 7.6 ｜** Scaling Laws：损失随算力的幂律下降（左）+ Kaplan vs Chinchilla 的最优配比（右）。

### 主线故事

2020 年之前，"训练大模型"是一门**经验工艺**：堆参数、调超参、看看效果。Kaplan et al. 2020 *Scaling Laws for Neural Language Models* 这篇论文改变了一切——它发现 LLM 的损失是**算力、参数量、数据量的幂律函数**，可以提前**预测**。

> **▎定理 7.4.1 — Kaplan Scaling Laws (2020)**
>
> 在足够大模型 + 足够多数据 + 充分训练的极限下：
> $$ L(C) = (C/C_0)^{-\alpha_C}, \quad \alpha_C \approx 0.05 $$
>
> 其中 L 是 cross-entropy loss，C 是训练算力 (FLOPs)。**意思是**：算力每 ×10，loss 下降一个固定比例。

这意味着：**给定预算 C，最优的"模型参数 N"和"数据量 D"配比是确定的，不是经验选择**。

#### Kaplan vs Chinchilla：两次范式更替

| | Kaplan (2020) | Chinchilla (2022) |
|---|---|---|
| 最优 D / N | ~1.7 (数据 ≈ 参数) | ~20 (数据 = 20× 参数) |
| 言论 | "把参数往上加最重要" | "数据被严重低估了" |
| 代表模型 | GPT-3 (175B / 300B tokens) | Chinchilla (70B / 1.4T tokens) |

Chinchilla 论文（Hoffmann 2022）重新设计实验，发现 Kaplan 配比把太多算力花在"加参数"，应该花更多在"加数据"。**70B 训 1.4T tokens 的 Chinchilla 性能 ≥ 175B 训 300B tokens 的 GPT-3**——参数小 60%，效果反而更好。

后续 Llama-2、Llama-3 把这个推到极致：**Llama-3 70B 训了 15T tokens**（D/N ≈ 215，远超 Chinchilla 的 20）。"data is all you need" 重新成为口号。

> **▎例题 7.4.1 — 用 Chinchilla 估算你的训练预算**
>
> 你有 1024 张 H100 训练 1 个月（30 天）。算力预算约为：
> 1024 × 0.989 PFLOP/s × 30 × 24 × 3600 × 0.4 (utilization) ≈ **1.05 × 10²⁴ FLOPs**.
>
> Chinchilla 最优解 (近似)：N × D ≈ C / 6, 且 D/N ≈ 20.
>
> 解得：N ≈ √(C / 120) ≈ √(8.7×10²¹) ≈ **9.3 × 10¹⁰ 参数 ≈ 93B**, D ≈ 20N ≈ **1.86T tokens**.
>
> **结论**：1024 张 H100 一个月，最优是训一个 93B 模型、1.86T tokens。
>
> 如果你硬要训 700B 模型（N 大 7.5×），同样算力下数据量只够 200B tokens，模型严重欠训。

#### Scaling Laws 的隐藏假设

> **▎Deep Dive — Scaling Laws 不是物理定律**
>
> 它们基于以下假设：
> 1. **数据是可无限获取的高质量 token**——但互联网高质量数据约 ~10T 量级，已经是天花板（Villalobos et al. 2024）；
> 2. **算法不变**——MoE、推理模型、新激活函数会改变曲线；
> 3. **目标不变**——预测下一个 token 的 loss；如果改用"准确率"、"通过 benchmark"，曲线大不同；
> 4. **架构不变**——Mamba、RWKV 有自己的 scaling laws。
>
> 把 Kaplan/Chinchilla 当"圣经"是危险的——它们是**当前架构 + 当前数据**下的**经验拟合**。

> **▎误区警告 — "Scaling 已死"**
>
> 2024-2025 年频繁出现"scaling 已死"论调，理由是 GPT-5/4.5 等下一代模型推迟、效果不及预期。但仔细看实际数据：**loss 仍在按 scaling laws 下降**；下降的是**下游任务性能的边际收益**。这不是 scaling 失效，而是**评测指标饱和**。详见 §7.5。

### 本节要点
- Scaling Laws：loss 是算力的幂律函数，可以提前预测；
- Kaplan vs Chinchilla 配比差距巨大；当代 Llama-3 远超 Chinchilla 比例；
- Scaling Laws 不是物理定律，受数据上限、架构、目标函数限制；
- "Scaling 已死"多数情况是评测饱和而非 scaling 失效。

---

## 7.5 涌现能力的真相：是相变，还是指标 artifact？

![Fig 7.7](figures/png/fig_7_7_emergence.png)

**Fig 7.7 ｜** 同一模型族在两种指标下讲不同故事。"涌现"很大程度上是指标非线性造成的（Schaeffer 2023）。

### 主线故事

Wei et al. 2022 *Emergent Abilities of Large Language Models* 报告了一个惊人的现象：某些任务（如多位数算术、CoT 推理）在模型规模小时性能接近 0，在规模超过某个阈值后**突然出现**。论文用"涌现"描述这种相变。

一年后 Schaeffer et al. 2023 *Are Emergent Abilities of Large Language Models a Mirage?* (NeurIPS Outstanding Paper) 反驳：**这种"涌现"主要是评测指标的非线性 artifact**。

> **▎直觉 — 一个简化的例子**
>
> 任务："给一个 5 位数加法，输出正确答案"。
> - 用 **Exact Match** (全对才得 1，否则 0) 评分：模型小→几乎全错(0)→突然全对(1)，看似突现；
> - 用 **token-level accuracy** (每位数字对一个加分) 评分：模型小→0.2→0.4→0.6→0.8→0.95，平滑上升。
>
> **同一份模型能力，离散指标看到悬崖，连续指标看到斜坡**。

#### 涌现 ≠ 不存在

Schaeffer 没说涌现是假的，而是说**"在某规模突然出现"这个具体描述大多是指标 artifact**。模型能力确实在变好，但变好的过程是连续的。

> **▎Deep Dive — 涌现的三种成因辨析**
>
> 1. **指标 artifact** (Schaeffer 主论点)：非线性评分函数把连续能力放大为离散跳变；
> 2. **能力相变** (真实存在但少)：某些子能力（如 ICL）确实在算力跨越某临界点后出现，原因机制学界仍有争议（一种假设：induction heads 需要足够多层 / 足够多 token 才能形成）；
> 3. **任务定义模糊**：很多"涌现"benchmark 题目人工设计，模型在某规模"刚好"开始能解题，并非物理意义的相变。

#### 评测的现代误区

| 误区 | 反思 |
|---|---|
| MMLU 准确率 87% → "GPT-5 很强" | MMLU 题目已被多轮泄漏到训练数据 |
| HumanEval 通过率 90% → "AI 会写代码" | HumanEval 题目少且已泄漏；真实工程能力差距大 |
| Chatbot Arena 排名第一 → "最好的模型" | 人类偏好与任务正确性常常不一致（sycophancy） |
| 模型能解决奥数 → "能推理" | 奥数题目模式化重，泛化到新颖问题能力差 |

> **▎误区警告 — 不要用单一指标判断模型**
>
> 评测一个模型应该用**多维评测套件**：
> - 知识 (MMLU, GPQA)；
> - 推理 (BBH, MATH)；
> - 代码 (HumanEval, LiveCodeBench)；
> - 长上下文 (Needle-in-Haystack, RULER)；
> - 鲁棒性 (对抗 prompt, distribution shift)；
> - 校准 (Brier score, ECE)；
> - 安全 (有害内容拒绝率)；
> - 用户偏好 (Chatbot Arena, MT-Bench)。
>
> 单一指标都能被 game。**多维度交叉验证 + 动态评测**（题目持续更新）才是出路。

#### LLM 的根本局限

即使排除"涌现"争议，当代 LLM 仍有几个**架构性局限**：

1. **幻觉**（Kalai & Vempala 2023 证明：calibrated LLM 必然在长尾事实上 hallucinate）；
2. **算术与精确计算**（concrete arithmetic 仍 < 完美）；
3. **长程规划**（多步操作的累积错误率高）；
4. **新颖性**（强烈依赖训练分布，OOD 性能差）；
5. **自我意识 / 元认知**（模型不知道自己"不知道"什么）。

§15 会详细讨论评测体系如何应对这些局限。

### 本节要点
- "涌现能力"在很大程度上是评测指标 artifact，但能力的连续改善是真实的；
- 单一指标不可信；多维交叉验证 + 动态评测是出路；
- LLM 的根本局限（幻觉、精确计算、长程规划、新颖性）需要架构层面突破，不只是 scaling。

---

## 本章小结

回看一遍你应该带走的 5 件事：

1. **Tokenization 决定模型看到什么粒度的信息**。子词 BPE 是当前标准，但对多语言、代码、数学有隐性偏置。
2. **Attention 是 Transformer 唯一真正新的部分**。公式只有 1 行，但它的**并行性**决定了所有后续故事。
3. **三种架构变体**：BERT 类 encoder-only 适合理解；GPT 类 decoder-only 适合生成（当代主流）；T5 类 encoder-decoder 适合条件生成。
4. **位置编码 + 长上下文是系统工程**，RoPE + FlashAttention + KV cache 优化是当代标配。
5. **Scaling Laws 给出"按预算配比"的工程预测**，Chinchilla 比例（D ≈ 20N）颠覆了 Kaplan 的"加参数为主"。当代 Llama-3 推到 D ≈ 215N。
6. **"涌现"很大程度上是评测指标 artifact**——能力在变好，但变好的过程是连续的。

---

## 关键术语

| 中文 | English | 章节 |
|---|---|---|
| 分词 | Tokenization | §7.1 |
| 字节对编码 | Byte-Pair Encoding (BPE) | §7.1 |
| 嵌入 | Embedding | §7.1 |
| Token 税 | Token Tax | §7.1 |
| 自注意力 | Self-Attention | §7.2 |
| 缩放点积注意力 | Scaled Dot-Product Attention | §7.2 |
| 多头注意力 | Multi-Head Attention (MHA) | §7.2 |
| 因果掩码 | Causal Mask | §7.2 |
| 编码器 / 解码器 | Encoder / Decoder | §7.2 |
| 交叉注意力 | Cross-Attention | §7.2 |
| KV 缓存 | KV Cache | §7.2 |
| 多查询注意力 | Multi-Query Attention (MQA) | §7.2, §9 |
| 分组查询注意力 | Grouped-Query Attention (GQA) | §7.2, §9 |
| 位置编码 | Positional Encoding | §7.3 |
| 旋转位置编码 | RoPE | §7.3 |
| ALiBi | Attention with Linear Biases | §7.3 |
| FlashAttention | FlashAttention | §7.3 |
| 长上下文 | Long Context | §7.3 |
| Scaling Laws | Scaling Laws | §7.4 |
| Chinchilla 比例 | Chinchilla Optimal | §7.4 |
| 涌现能力 | Emergent Abilities | §7.5 |
| 上下文学习 | In-Context Learning (ICL) | §7.5 |
| 思维链 | Chain-of-Thought (CoT) | §7.5 |
| 幻觉 | Hallucination | §7.5, §15.3 |

---


## 延伸阅读

### 必读
- Vaswani et al. (2017). *Attention Is All You Need.* NeurIPS. —— 原始论文，必读
- Jay Alammar. *The Illustrated Transformer* (blog, 2018) —— 最佳科普
- Karpathy. *Let's build GPT: from scratch, in code, spelled out* (YouTube, 2023) —— 2 小时跟着写一遍最有效

### 深入论文
- Su et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding.* —— RoPE 原始
- Hoffmann et al. (2022). *Training Compute-Optimal Large Language Models* (Chinchilla). NeurIPS.
- Schaeffer et al. (2023). *Are Emergent Abilities of Large Language Models a Mirage?* NeurIPS Outstanding.
- Dao et al. (2022). *FlashAttention.* NeurIPS.
- Liu et al. (2024). *Lost in the Middle.* TACL.

### 工业实战
- Anthropic Engineering Blog: *Effective context engineering for AI agents* (2025)
- LLaMA / Qwen / DeepSeek 各版本的 Technical Report —— 真实工业 scaling 经验

### 当代教材章节
- Goodfellow et al. *Deep Learning* §10 章 (序列建模背景)
- Murphy *Probabilistic Machine Learning Vol 2* (2023) §16 章

---

> **下一章预告 (§8 大模型训练、微调与对齐)**：现在你知道 Transformer 怎么工作了。下一步：**怎么从"预测下一个 token"训练出一个"能听人话的助手"**？答案是 SFT → RLHF → DPO 链条 + LoRA 高效微调。这一章是工业最热门的内容。
