# 第 6 章 · 深度学习经典架构

> **一句话**：本章是"架构博物馆"——CNN、RNN、LSTM、GNN、对比学习。**Transformer 一统天下后这些没有过时**，反而成了它的关键补充：CNN 在视觉边缘部署仍占主流，GNN 在分子/社交网络无可替代，对比学习是 CLIP 的母版。

---

## 学习目标

读完本章你应当能：

- **L1** 推导 2D 卷积运算 + 参数数量 + 感受野计算，说出为什么 CNN 适合视觉；
- **L2** 写出 LSTM 三个门的方程，并解释为什么它能缓解梯度消失；
- **L3** 描述 Bahdanau 2014 attention 是怎么解决 seq2seq 信息瓶颈的，为后续 Transformer 铺路；
- **L4** 比较 GCN / GraphSAGE / GAT 三种 GNN 消息传递方式；
- **L5** 解释 SimCLR / MoCo / CLIP 对比学习的核心损失 (InfoNCE)；
- **L6** 在表格 / 图像 / 序列 / 图结构上分别选合适架构并说明理由。

## 本章导读

本章 5 节按数据形态分：图像 (§6.1 CNN)、序列 (§6.2 RNN/LSTM)、注意力前史 (§6.3)、图结构 (§6.4 GNN)、无监督预训练 (§6.5 对比学习)。前 3 节是历史脉络（CNN 1989 → RNN 1986 → LSTM 1997 → Attention 2014 → Transformer 2017），后 2 节是当代仍活跃的领域。

## 前置知识 Checklist

- [ ] §5 全章 NN 基础；
- [ ] §2.1 张量与矩阵；
- [ ] §3 优化（理解 Adam）。

---

## 6.1 卷积神经网络 (CNN)：视觉的归纳偏置

![Fig 6.1](figures/png/fig_6_1_cnn.png)

**Fig 6.1 ｜** (a) 2D 卷积 = 滑动窗口 + element-wise 乘加；(b) 感受野随层数指数增长。

### 主线故事

> **▎定义 6.1.1 — 2D 卷积**
>
> 输入 $X \in \mathbb{R}^{H \times W \times C_{\text{in}}}$，kernel $K \in \mathbb{R}^{k \times k \times C_{\text{in}} \times C_{\text{out}}}$：
> $$Y_{i,j,o} = \sum_{u=0}^{k-1}\sum_{v=0}^{k-1}\sum_{c=0}^{C_{\text{in}}-1} K_{u,v,c,o} \cdot X_{i+u, j+v, c}$$

#### CNN 的三个核心归纳偏置

1. **局部性 (Locality)**：每个输出只看输入的一个小窗口（k×k = 9 个像素，不是全部）
2. **权重共享 (Weight Sharing)**：同一个 kernel 在整个图像滑动 → 参数量大幅减少
3. **平移不变性 (Translation Invariance)**：猫在图像左上还是右下，CNN 都能识别

> **▎直觉 — 为什么 CNN 适合视觉？**
>
> 想象你要识别一张图里的猫：**猫的特征（边缘、纹理、眼睛）和位置无关**。CNN 的权重共享正好捕捉这种"模式可平移"的本质。
>
> 反过来，**对文本**：词的位置至关重要（"我打你" ≠ "你打我"），CNN 的归纳偏置不适合，所以文本用 RNN/Transformer。

#### 参数与 FLOP

> **▎例题 6.1.1 — 算 CNN 一层的参数量**
>
> 输入 224×224×3 (RGB)，kernel 3×3，输出 64 channel：
> - 参数：$3 \times 3 \times 3 \times 64 + 64 = 1792$（+1792 bias）
> - 同等的 fully-connected 层：$224 \times 224 \times 3 \times 64 = 9.6M$
> - **CNN 节省 5000+ 倍参数**

#### 感受野递增

每层 conv (kernel=3) 把感受野扩大 2。N 层后感受野 = 2N+1。**深网络 → 大感受野 → 看到全图**。

#### 经典 CNN 架构演进

| 年份 | 模型 | 创新 |
|---|---|---|
| 1989 | LeNet (LeCun) | CNN 起源，手写数字识别 |
| 2012 | AlexNet | GPU + ReLU + Dropout，ImageNet 革命 |
| 2014 | VGG | 用 3×3 小 kernel 堆深 |
| 2015 | ResNet | 残差连接，破 1000 层 |
| 2017 | DenseNet | 密集连接 |
| 2017 | MobileNet | Depthwise separable，移动端 |
| 2019 | EfficientNet | NAS + compound scaling |
| 2020 | ViT | Transformer 入侵视觉 |

> **▎误区警告 — "ViT 替代了 CNN"**
>
> 部分对。在大数据 + 大模型下 ViT 已超越 CNN，但：
> - **移动端 / 边缘设备**：CNN 仍是首选（参数少、能耗低）
> - **小数据集**：CNN 的归纳偏置仍有优势
> - **生产部署**：CNN 的工具链（TensorRT, ONNX）成熟度更高
>
> 2024 年实践：**云端用 ViT，端侧用 CNN** 是常见组合。

### 本节要点
- CNN 三大归纳偏置：局部性 + 权重共享 + 平移不变性；
- 大幅节省参数 vs 全连接；
- 深度 → 感受野递增；
- ResNet 残差连接是 100+ 层训练的关键；
- ViT 在大数据下超越 CNN，但 CNN 在边缘仍主流。

---

## 6.2 RNN / LSTM：序列建模的史前史

![Fig 6.2](figures/png/fig_6_2_lstm.png)

**Fig 6.2 ｜** LSTM 三门 + Cell State Highway。Cell state 一条"高速公路"让梯度跨多步传播。

### 主线故事

#### 朴素 RNN

> **▎定义 6.2.1 — RNN (Elman 1990)**
>
> $$h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b)$$
>
> 同一组权重在每时间步重用，循环处理序列。

#### RNN 的致命问题：梯度消失/爆炸

反向传播跨 T 步 → 梯度涉及 $W_{hh}^T$ → 若 $\|W_{hh}\| < 1$ 则消失，$\|W_{hh}\| > 1$ 则爆炸。**RNN 难以学习长程依赖**。

#### LSTM 的发明 (Hochreiter & Schmidhuber 1997)

引入 **cell state** C~t~ 作为"信息高速公路"，通过三个门控制信息流：

| 门 | 公式 | 作用 |
|---|---|---|
| **遗忘门** f~t~ | $\sigma(W_f \cdot [h_{t-1}, x_t])$ | 决定 C~t-1~ 留多少 |
| **输入门** i~t~ | $\sigma(W_i \cdot [h_{t-1}, x_t])$ | 决定新信息加多少 |
| **输出门** o~t~ | $\sigma(W_o \cdot [h_{t-1}, x_t])$ | 决定 C~t~ 输出多少 |

更新规则：
$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t, \quad h_t = o_t \odot \tanh(C_t)$$

> **▎直觉 — Cell state 是"信息高速公路"**
>
> 朴素 RNN 的 hidden state 每步都要被 tanh 重新计算 → 梯度被反复压缩 → 消失。
>
> LSTM 的 C~t~ 通过 **加法** (而非乘法) 更新 → 梯度可以无衰减地反传 100+ 步。这就是 LSTM 能学长程依赖的本质。

#### GRU：简化版 LSTM

> **▎定义 6.2.2 — GRU (Cho 2014)**
>
> 合并遗忘门和输入门为单个 update gate，去掉 cell state：
> $$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$
>
> 参数比 LSTM 少 25%，性能接近，**当时是首选**。

#### 为什么被 Transformer 取代

| 问题 | RNN/LSTM | Transformer |
|---|---|---|
| 长程依赖 | LSTM 缓解但仍受限（>1000 步衰减） | attention 全连接，无衰减 |
| 并行性 | 必须按时间步顺序 → 不能 GPU 并行 | 全序列并行 |
| 训练速度 | 慢 | 快 100× |

> **▎Deep Dive — Mamba 让 RNN 复活**
>
> 2024 年 Mamba (Gu & Dao) 提出 **Selective State Space Model**：
> - 用"线性 RNN" 做计算（O(n) 复杂度 vs Transformer O(n²)）
> - 通过 "selective" 机制让 RNN 能选择性记忆（解决长程依赖）
> - 在百万 token 长序列上比 Transformer 快
>
> 趋势：**未来可能是 Transformer + Mamba 混合架构**（Jamba, Zamba）。RNN 的"幽灵"以新形式回归。

### 本节要点
- RNN 顺序处理序列，但梯度消失/爆炸限制长程依赖；
- LSTM 用 cell state + 三门解决，是 2014-2017 的主流；
- Transformer 全并行 + 全连接 attention 在 2017 后取代 LSTM；
- Mamba (2024) 让线性 RNN 复活，未来可能 Transformer + Mamba 混合。

---

## 6.3 注意力的史前史：从对齐到 Transformer

![Fig 6.3](figures/png/fig_6_3_attention_prehist.png)

**Fig 6.3 ｜** (a) 朴素 Seq2Seq 信息瓶颈；(b) Bahdanau 2014 attention 让 decoder 每步动态对齐 encoder。

### 主线故事

#### 2014 之前：Seq2Seq 的瓶颈

Sutskever 2014 用 LSTM encoder 把整个源句压成一个固定大小的 context vector，decoder 从这个 vector 解码。**问题**：长句子信息全压在一个 vector 里 → 翻译质量随长度暴跌。

#### Bahdanau 2014：让 decoder 动态选择

每生成一个目标词 y~t~ 时，让 decoder 根据当前 hidden state 与所有 encoder hidden states 算**对齐权重** $\alpha_{t,s}$，然后加权求和：

$$\alpha_{t,s} = \frac{\exp(\text{score}(h_t^{\text{dec}}, h_s^{\text{enc}}))}{\sum_{s'} \exp(\text{score}(h_t^{\text{dec}}, h_{s'}^{\text{enc}}))}$$

$$c_t = \sum_s \alpha_{t,s} h_s^{\text{enc}}$$

这就是**attention 机制的原型**。它解决了：
1. **信息瓶颈**：不再压成一个 vector
2. **对齐可视化**：α 矩阵直观显示翻译对应

#### Luong 2015：简化与 dot-product attention

Luong 把 score 函数简化为 dot product：$\text{score}(h_t, h_s) = h_t^T W h_s$ —— **更接近今天 Transformer 的 scaled dot-product attention**。

#### 2017 Transformer：完全抛弃 RNN

Vaswani 等人发现：**既然 attention 这么好用，干脆不要 RNN 了**。直接堆 attention + FFN → Transformer 诞生 → 改变一切（见 §7）。

> **▎历史 6.3.1 — Attention is All You Need 论文标题的来源**
>
> 2017 Google Brain 团队最初想叫论文 "Transformer Networks"。Vaswani 觉得不够 punchy，改成 "Attention is All You Need" —— 致敬披头士的 "All You Need is Love"。这个标题成为 AI 历史上**最广为引用的论文标题之一**。

### 本节要点
- 朴素 Seq2Seq 信息瓶颈 → 长句翻译崩溃；
- Bahdanau 2014 attention 让 decoder 动态对齐 encoder；
- Luong 2015 简化为 dot product，接近今天的 attention；
- 2017 Transformer 完全抛弃 RNN，全部用 attention。

---

## 6.4 GNN：图结构数据的标准方法

![Fig 6.4](figures/png/fig_6_4_gnn.png)

**Fig 6.4 ｜** GCN / GraphSAGE / GAT 三种消息传递方式，差别在权重 α 怎么算。

### 主线故事

#### 为什么需要 GNN？

社交网络、分子、知识图谱、推荐系统——这些数据的**结构不是规则网格**，CNN/RNN 都不适用。GNN 专门处理"节点 + 边"的图结构。

#### 统一形式：消息传递

> **▎定义 6.4.1 — GNN 消息传递 (Gilmer 2017)**
>
> 节点 v 的下一层表示由邻居 N(v) 的当前表示聚合：
> $$h_v^{(l+1)} = \sigma\!\left(\sum_{u \in N(v)} \alpha_{v,u} \cdot W^{(l)} h_u^{(l)}\right)$$
>
> 差别只在 $\alpha_{v,u}$ 怎么算。

#### 三种主流 variant

| GNN | $\alpha_{v,u}$ 怎么算 | 特点 |
|---|---|---|
| **GCN** (Kipf 2017) | $1/\sqrt{d_v d_u}$（谱归一化） | 数学优美，快 |
| **GraphSAGE** (Hamilton 2017) | $1/\|N(v)\|$（mean）或 Pool/LSTM | 可处理大图，邻居采样 |
| **GAT** (Veličković 2018) | learned attention | 表达力强，可解释 |

> **▎直觉 — 三种 GNN 的区别**
>
> 把节点 v 想象成一个学生在做小组作业：
> - **GCN**：所有同学的意见按"学位倒数"加权（高学位的同学声音被稀释）；
> - **GraphSAGE**：所有同学的意见平均（民主投票）；
> - **GAT**：每次和不同同学算"兴趣相似度"，相似的同学声音更大。

#### 当代应用

| 应用 | GNN 角色 |
|---|---|
| **AlphaFold 2** | 蛋白质氨基酸残基图 |
| **Google Maps ETA** | 路网图，预测到达时间 |
| **推荐系统** (Pinterest, Alibaba) | 用户-物品二部图 |
| **分子性质预测** | 分子图 → 化学性质 |
| **欺诈检测** | 交易关系图 |

> **▎Deep Dive — Graph Transformer**
>
> 2023+ 趋势：把 Transformer 应用到图上（Graphormer, GPS Transformer）。**核心 idea**：注意力自然处理任意图结构 + position encoding 用图距离 (shortest path)。结果：在分子任务上超越传统 GNN。

### 本节要点
- GNN = 图上的消息传递；
- GCN / GraphSAGE / GAT 差别在邻居权重算法；
- 分子、社交网络、推荐系统是核心应用；
- Graph Transformer 是 2023+ 新趋势。

---

## 6.5 对比学习：自监督的革命

![Fig 6.5](figures/png/fig_6_5_contrastive.png)

**Fig 6.5 ｜** 拉近正样本、推远 N 个负样本。SimCLR / MoCo / CLIP 都是这个范式。

### 主线故事

#### 监督 vs 自监督

- **监督学习**：需要 (x, y) 标注对 → 标注昂贵 → 数据规模受限
- **自监督学习**：**让数据自己定义标签** → 无限放大数据

#### 对比学习的核心思想

给定 anchor → 找一个 positive（"应该一样"的 sample）+ N 个 negatives（"应该不一样"的 samples）。训练目标：**让 anchor 在 embedding 空间中靠近 positive、远离 negatives**。

#### InfoNCE 损失

> **▎公式 6.5.1 — InfoNCE Loss (van den Oord 2018)**
>
> $$L = -\log \frac{\exp(\text{sim}(q, k^+) / \tau)}{\sum_{i=0}^{N} \exp(\text{sim}(q, k_i) / \tau)}$$
>
> 其中 τ 是 temperature。**本质上是 N+1 类 softmax 分类**：正样本是 "正确的类"。

#### 三种主流框架

| | SimCLR | MoCo | CLIP |
|---|---|---|---|
| **正样本来源** | 同图的两次 data augmentation | 同图的两次 augmentation + key encoder | 图文对 |
| **负样本来源** | batch 内其他样本 | 动量队列 (queue) | batch 内其他文本 |
| **架构** | 双塔，共享权重 | 双塔，query encoder + momentum key encoder | 图像 encoder + 文本 encoder |
| **关键 trick** | 大 batch (8k+) | 队列 + 动量更新 | 海量图文对 (400M) |

> **▎直觉 — CLIP 是怎么"理解世界"的**
>
> CLIP 看了 4 亿张"图 + 配图文本"，目标只有一个：让"配对图文" embedding 相似，让"不配对图文" embedding 远离。
>
> 训完后**零样本分类**：要分类一张新图，把"a photo of a {label}"分别为每个 label 算文本 embedding，和图像 embedding 比相似度 → 最高相似度的 label 就是预测。**完全不需要重新训练**。

#### 对比学习在当代

- **CLIP / SigLIP** → 视觉-语言对齐 → Stable Diffusion 的文本理解器
- **DINOv2** (Meta 2023) → 自监督视觉，超越 ImageNet 监督
- **BERT 的 NSP / SimCSE** → 文本 embedding
- **CodeContrast** → 代码语义检索

> **▎Deep Dive — 对比学习的理论：InfoMax**
>
> 数学上，InfoNCE 是 mutual information $I(q; k^+)$ 的下界。**最大化 InfoNCE = 最大化互信息** = 让 q 包含 $k^+$ 的所有可预测信息。
>
> 这给对比学习提供了信息论解释 (Poole 2019, Tian 2020)：它学的是"两个视图共享的因果信号"，过滤掉视图特有的噪声。

### 本节要点
- 对比学习把"标注"换成"配对" → 数据规模无限扩展；
- InfoNCE = N+1 类 softmax，是统一框架；
- CLIP 用 4 亿图文对实现零样本分类；
- 当代多模态（Stable Diffusion）的视觉 encoder 几乎都基于 CLIP。

---

## 本章小结

- **CNN**：局部性 + 权重共享 + 平移不变性，视觉的归纳偏置；
- **RNN/LSTM**：序列建模史前史，被 Transformer 取代但 Mamba 让它回归；
- **Attention 起源** (Bahdanau 2014) 解决 Seq2Seq 瓶颈，铺路 Transformer；
- **GNN**：消息传递 = 邻居加权聚合，应用于分子、社交、推荐；
- **对比学习** (InfoNCE) = 自监督革命，CLIP 是当代多模态根基。

---

## 关键术语

| 中文 | English |
|---|---|
| 卷积神经网络 | CNN |
| 卷积核 / 池化 / 感受野 | Kernel / Pooling / Receptive Field |
| ResNet / 残差连接 | ResNet / Residual Connection |
| 循环神经网络 | RNN |
| LSTM / GRU | Long Short-Term Memory / Gated Recurrent Unit |
| Seq2Seq | Sequence-to-Sequence |
| 注意力 / 对齐 | Attention / Alignment |
| 图神经网络 | GNN |
| GCN / GraphSAGE / GAT | (同名) |
| 消息传递 | Message Passing |
| 对比学习 | Contrastive Learning |
| SimCLR / MoCo / CLIP | (同名) |
| InfoNCE | InfoNCE Loss |
| 自监督学习 | Self-Supervised Learning |
| Mamba / SSM | State Space Model |

---

## 延伸阅读

- Karpathy. *The Unreasonable Effectiveness of RNNs* (2015 blog)
- He et al. (2016). *Deep Residual Learning* (ResNet)
- Hochreiter & Schmidhuber (1997). *Long Short-Term Memory*
- Bahdanau et al. (2014). *Neural Machine Translation by Jointly Learning to Align and Translate*
- Kipf & Welling (2017). *Semi-Supervised Classification with Graph Convolutional Networks*
- Veličković et al. (2018). *Graph Attention Networks*
- Hamilton, *Graph Representation Learning* (open PDF)
- Chen et al. (2020). *SimCLR*
- He et al. (2020). *MoCo*
- Radford et al. (2021). *CLIP*
- Gu & Dao (2024). *Mamba*

---

> **下一章预告 (§7 Transformer)**：你已经知道 attention 怎么来的。下一章告诉你 Transformer 是怎么把 attention 变成 2017 后所有 LLM 的核心架构。
